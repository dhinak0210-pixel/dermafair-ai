# Colab MCP Troubleshooting Guide

1. **Broken `uv` / `uvx` symlinks:** Previously `~/.local/bin/uvx` pointed to a missing `/home/dhina/.hermes/tools/...` directory. Fixed by installing `uv 0.14.0` directly to `/home/dhina/.local/bin/uvx`.
2. **PATH issues in GUI hosts:** `mcp_config.json` uses the absolute path `/home/dhina/.local/bin/uvx` so Antigravity can spawn `colab-mcp` even if `~/.local/bin` is not in the GUI `PATH`.
3. **Host not showing `colab-mcp` tools:** Restart/reload Antigravity so it reads `~/.gemini/antigravity/mcp_config.json` and completes the browser Google Colab OAuth connection.
4. **Alternative if `notifications/tools/list_changed` is unsupported:** Use the VS Code/Antigravity Colab extension directly with `notebooks/colab_training.ipynb` and `dermafair-colab-bundle.zip` (already verified with Tesla T4 GPU).
