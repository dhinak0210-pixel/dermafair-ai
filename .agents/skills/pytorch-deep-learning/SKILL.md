---
name: pytorch-deep-learning
description: PyTorch deep learning best practices for reproducible training, mixed precision, DataLoader efficiency, and checkpointing.
---

# PyTorch Deep Learning

- Set deterministic seeds (`torch.manual_seed`, `numpy`, `random`) and log all hyperparameters.
- Use `torch.amp.autocast` and `GradScaler` for mixed-precision training when on CUDA.
- Separate model definition, dataset/dataloader, training loop, and evaluation into modular files.
- Always call `model.eval()` and `with torch.no_grad():` during validation and inference.
