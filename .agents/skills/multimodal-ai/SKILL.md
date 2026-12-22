---
name: multimodal-ai
description: Design and evaluation patterns for multimodal AI systems combining vision, text, and tabular clinical metadata.
---

# Multimodal AI

- Clearly define fusion strategy (early, intermediate/cross-attention, or late fusion) and justify based on modality alignment.
- Handle missing modalities gracefully (modality dropout during training, masking at inference).
- Evaluate unimodal baselines alongside the multimodal model to verify each modality contributes genuine signal.
- Watch for shortcut learning where the model relies solely on metadata/text rather than visual features.
