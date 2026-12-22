---
name: computer-vision
description: Best practices for computer vision pipelines, image preprocessing, augmentation, backbone selection, and spatial evaluation.
---

# Computer Vision

- Standardize image resolution, color space (RGB vs. BGR), and normalization statistics to match the pretrained backbone.
- Use label-preserving augmentations (avoid color jitter when color/skin tone is a studied variable).
- Track per-class and per-subgroup performance, not just aggregate top-1 accuracy.
- Verify bounding box / segmentation mask alignment after any geometric transform.
