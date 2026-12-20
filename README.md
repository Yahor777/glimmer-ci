# glimmer-ci

Public CPU compute for quantization experiments on Muse Glimmer 1.5 30B.
No model weights are stored here: each job downloads only the tensors it needs from the public
GGUF on Hugging Face with HTTP range requests (`tools/gha/fetch_tensors.py`).
Results are pushed by each job to its own `gha-results/<config>` branch.
