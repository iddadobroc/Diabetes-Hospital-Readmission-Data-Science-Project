# Llama-Nemotron-4B-readmission

**Built with Llama.** LoRA weights that fine-tune
`nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1` to rank diabetic discharges by the risk of
readmission within 30 days, with their calibrator and capacity cut-offs. Written by
[02_nemotron_finetuning.ipynb](../02_nemotron_finetuning.ipynb).

An experiment, not a medical device: it ranks worse than the XGBoost model of the app
(validation PR-AUC 0.178 against 0.226, decision log D-036). Neither the GitHub
pipeline nor the app uses it.

| File | Content |
|---|---|
| `adapters.safetensors`, `adapter_config.json` | The LoRA weights (29 MB) |
| `calibration.json` | Score to risk steps, and the tier cut-offs (on the score) |
| `Notice`, `LICENSE-*` | The licence terms of the base model |

## Use

Apple Silicon only (MLX). The base model is not stored here: it is downloaded once from
NVIDIA's repository. From the project root:

```bash
pip install -r requirements.txt -r requirements-llm.txt
python scripts/fetch_data.py
python -m mlx_lm convert --hf-path nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1 -q \
    --mlx-path models/nemotron/base-4bit
```

```python
import json
import sys

import mlx.core as mx
import numpy as np
from mlx_lm import load
from scipy.special import expit

sys.path.insert(0, "src")
import llm
from data_prep import add_mapping_descriptions, load_mappings, load_raw
from features import clean

folder = "LA_Models/Llama-Nemotron-4B-readmission"
model, tokenizer = load("models/nemotron/base-4bit", adapter_path=folder)
model.set_dtype(mx.float32)
steps = json.load(open(f"{folder}/calibration.json"))


def predict(row):
    """Calibrated risk of one cleaned discharge, and whether it is in the High tier."""
    messages = [{"role": "user", "content": llm.discharge_to_text(row)}]
    ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=False
    )
    logits = model(mx.array([ids]))[0, -1]
    score = expit((logits[9642] - logits[2822]).item())  # tokens "Yes" and "No"
    risk = np.interp(score, steps["score"], steps["risk"])
    return risk, score >= steps["cutoffs"]["High"]


table = clean(add_mapping_descriptions(load_raw(), load_mappings()))
print(predict(table.iloc[0]))
```

## Licence

Derived from an NVIDIA model built on Meta Llama 3.1. Use is subject to the
[NVIDIA Open Model License](LICENSE-NVIDIA-Open-Model.pdf), the
[Llama 3.1 Community License](LICENSE-Llama-3.1.txt) and Meta's
[Acceptable Use Policy](https://developer.meta.com/ai/llama3_1/use-policy).
