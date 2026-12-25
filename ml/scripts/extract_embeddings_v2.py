"""Phase 1: Offline Colab T4 embedding extraction for DermaFair AI v2.
Extracts 6144-d float16 embeddings from google/derm-foundation (448x448)
and image embeddings from DermLIP (with BiomedCLIP fallback via open_clip).
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _load_derm_foundation():
    import tensorflow as tf
    from huggingface_hub import snapshot_download

    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception as exc:
        print(f"TF visible device note: {exc}", flush=True)

    model_dir = snapshot_download("google/derm-foundation", revision="main")  # nosec B615
    with tf.device("/CPU:0"):
        model = tf.saved_model.load(model_dir)
    return tf, model, model.signatures["serving_default"]


def extract_derm_foundation(records: list[dict], out_path: Path, batch_size: int = 16, loaded=None) -> Path:
    """Extract 6144-d float16 embeddings from google/derm-foundation."""
    tf, _model, infer = loaded if loaded is not None else _load_derm_foundation()

    embs = []
    for i in range(0, len(records), batch_size):
        batch = records[i : i + batch_size]
        serialized = []
        for r in batch:
            with Image.open(r["image_path"]) as im:
                im_rgb = im.convert("RGB").resize((448, 448), Image.Resampling.BILINEAR)
                buf = io.BytesIO()
                im_rgb.save(buf, format="PNG")
                ex = tf.train.Example(
                    features=tf.train.Features(
                        feature={"image/encoded": tf.train.Feature(bytes_list=tf.train.BytesList(value=[buf.getvalue()]))}
                    )
                )
                serialized.append(ex.SerializeToString())
        with tf.device("/CPU:0"):
            out = infer(inputs=tf.constant(serialized))
        vec = out["embedding"].numpy().astype(np.float16)
        embs.append(vec)
        if (i // batch_size) % 20 == 0:
            print(f"[derm-foundation] {min(i + batch_size, len(records))}/{len(records)}", flush=True)

    arr = np.concatenate(embs, axis=0) if embs else np.zeros((0, 6144), dtype=np.float16)
    np.save(out_path, arr)
    return out_path


def _load_vl_model():
    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_candidates = [
        "hf-hub:redless/DermLIP_ViT-B-16",
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
    ]
    model = preprocess = used_name = None
    for cand in model_candidates:
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(cand)
            used_name = cand
            break
        except Exception as exc:
            print(f"Skipping {cand}: {exc}", flush=True)
            continue
    if model is None or preprocess is None:
        raise RuntimeError("Neither DermLIP nor BiomedCLIP could be loaded from Hugging Face Hub.")
    print(f"Using vision-language backbone: {used_name} on {device}", flush=True)
    return model.to(device).eval(), preprocess, device


def extract_dermlip_or_biomedclip(records: list[dict], out_path: Path, batch_size: int = 64, loaded=None) -> Path:
    """Extract L2-normalized DermLIP embeddings (falling back to BiomedCLIP if unavailable)."""
    model, preprocess, device = loaded if loaded is not None else _load_vl_model()

    embs = []
    with torch.no_grad():
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]
            imgs = torch.stack([preprocess(Image.open(r["image_path"]).convert("RGB")) for r in batch]).to(device)
            feat = model.encode_image(imgs)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            embs.append(feat.cpu().numpy().astype(np.float16))
            if (i // batch_size) % 5 == 0:
                print(f"[vl] {min(i + batch_size, len(records))}/{len(records)}", flush=True)

    arr = np.concatenate(embs, axis=0) if embs else np.zeros((0, 512), dtype=np.float16)
    np.save(out_path, arr)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="ml/artifacts/splits_v2.json")
    parser.add_argument("--out-dir", default="ml/artifacts/embeddings")
    parser.add_argument("--only-splits", nargs="+", default=["id_train", "id_val", "id_test", "rare_fewshot", "near_ood"])
    parser.add_argument("--skip-derm-foundation", action="store_true")
    parser.add_argument("--skip-dermlip", action="store_true")
    args = parser.parse_args()

    splits_data = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_loaded = None if args.skip_derm_foundation else _load_derm_foundation()
    vl_loaded = None if args.skip_dermlip else _load_vl_model()
    for split_name in args.only_splits:
        records = splits_data["splits"].get(split_name, [])
        if not records:
            continue
        print(f"=== Extracting {split_name} (n={len(records)}) ===", flush=True)
        if not args.skip_derm_foundation:
            extract_derm_foundation(records, out_dir / f"{split_name}_derm_foundation.npy", loaded=df_loaded)
        if not args.skip_dermlip:
            extract_dermlip_or_biomedclip(records, out_dir / f"{split_name}_dermlip.npy", loaded=vl_loaded)
        Path(out_dir / f"{split_name}_meta.json").write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
