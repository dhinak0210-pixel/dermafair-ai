"""Stage 1: Zero-shot skin vs. non-skin gate using DermLIP / BiomedCLIP cosine similarity."""

import numpy as np
import torch

SKIN_PROMPTS = [
    "a close-up clinical photograph of human skin with a rash, bump, plaque, or lesion",
    "a dermatoscopic or smartphone photograph of a human skin condition",
]

NON_SKIN_PROMPTS = [
    "an everyday object",
    "an animal",
    "a landscape or building",
    "food",
    "a drawing or cartoon",
    "printed text or screenshot",
    "random noise",
]


def score_skin_gate_from_embeddings(
    img_emb: np.ndarray,
    skin_text_embs: np.ndarray,
    non_skin_text_embs: np.ndarray,
    margin_threshold: float = 0.0,
) -> dict:
    """Compare L2-normalized image embedding against skin vs. non-skin prompt centroids."""
    v = np.asarray(img_emb, dtype=np.float32).reshape(-1)
    v = v / (float(np.linalg.norm(v)) + 1e-8)

    s_norm = skin_text_embs / (np.linalg.norm(skin_text_embs, axis=1, keepdims=True) + 1e-8)
    n_norm = non_skin_text_embs / (np.linalg.norm(non_skin_text_embs, axis=1, keepdims=True) + 1e-8)

    skin_sim = float(np.max(s_norm @ v))
    non_skin_sim = float(np.max(n_norm @ v))
    margin = skin_sim - non_skin_sim
    is_skin = margin > margin_threshold
    return {
        "is_skin": is_skin,
        "is_unknown": not is_skin,
        "reason": None if is_skin else "non_skin_input",
        "skin_similarity": round(skin_sim, 4),
        "non_skin_similarity": round(non_skin_sim, 4),
        "margin": round(margin, 4),
    }


def load_dermlip_gate():
    """Load DermLIP (or BiomedCLIP fallback) and precompute text prompt embeddings."""
    import open_clip

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for cand in (
        "hf-hub:redless/DermLIP_PanDerm-base-w-PubMed-256",
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
    ):
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(cand)
            tokenizer = open_clip.get_tokenizer(cand)
            model = model.to(device).eval()
            with torch.no_grad():
                s_tok = tokenizer(SKIN_PROMPTS).to(device)
                n_tok = tokenizer(NON_SKIN_PROMPTS).to(device)
                s_emb = model.encode_text(s_tok)
                n_emb = model.encode_text(n_tok)
                s_emb = (s_emb / s_emb.norm(dim=-1, keepdim=True)).cpu().numpy()
                n_emb = (n_emb / n_emb.norm(dim=-1, keepdim=True)).cpu().numpy()
            return model, preprocess, s_emb, n_emb, device
        except Exception as exc:
            _ = exc
            continue
    raise RuntimeError("Unable to load DermLIP or BiomedCLIP for Stage 1 skin gate.")
