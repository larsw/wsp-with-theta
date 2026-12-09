# wsp-gliner: programming GLiNER2.5 in Theta's weight space

A proof of concept that adapts a [GLiNER2.5](https://fastino.ai/blog/gliner2-5-span-free-information-extraction)
extractor to a scenario by optimising the latents of [Theta](https://weightspacelabs.ai/theta/), the
weight autoencoder of Weight Space Labs, instead of the extractor's weights. It also measures how
well Theta represents GLiNER2.5 at all, and compares latent adaptation with Adam on the same weights,
LoRA and full fine-tuning on one few-shot scenario.

The whitepaper in [`docs/whitepaper/`](docs/whitepaper/) explains the method, the experiments and the
findings; `scripts/build-whitepaper.sh` builds the PDF.

<!-- RESULTS -->

## How it works

A *scope* of extractor tensors (for example the boundary head) is cut into Theta tokens and encoded
once into latents `Z0`. Training then updates latents `Z`, and the extractor uses the *anchored*
weights

    w(Z) = w0 + Dec(Z) - Dec(Z0)

which equal the pretrained weights at `Z = Z0`, whatever Theta's reconstruction error. Gradients flow
from the extractor's loss through Theta's frozen decoder into `Z`. Three pieces make this usable in a
training loop (`src/wsp_gliner/latent.py`):

- a precomputed GPU gather index from Theta's token layout to every weight of every tensor, which
  replaces `theta`'s CPU detokeniser;
- manual checkpointing: decode without a graph, get `dL/dw` from the extractor, scatter it to token
  layout, then re-decode chunk by chunk with a graph, so memory is bounded by one chunk;
- restricting the scope to *loss-active* tensors, because the decoder couples every tensor in a
  2,048-token window and would otherwise move tensors the loss never sees.

## Quick start

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e .
.venv/bin/python scripts/fetch_data.py         # CrossNER AI domain -> data/crossner_ai/

# Zero-shot, then latent adaptation of the boundary head on 25 examples
.venv/bin/python scripts/finetune.py --method zeroshot --out runs/mine
.venv/bin/python scripts/finetune.py --method latent --scope head --lr 3e-3 --n-train 25 --out runs/mine
```

Needs a CUDA GPU (12 GB is enough). Models are fetched from the Hugging Face Hub on first use.
`--method` is one of `zeroshot`, `weights`, `latent`, `lora`, `full`; `--scope` (for `weights` and
`latent`) is `head`, `head+top1` or `head+top2`; `--theta-precision tf32` speeds up large latent
scopes at some cost in accuracy (see the whitepaper, Section 3.6).

All experiments of the whitepaper, resumable, with logs in `runs/logs/`:

```bash
scripts/experiments.sh
scripts/build-whitepaper.sh
```

## Scenarios

A scenario is a YAML file ([`scenarios/crossner-ai.yaml`](scenarios/crossner-ai.yaml)) with a
description, a map from dataset tags to the entity types used in the GLiNER2.5 schema, and a data
source. To bring your own data, use `kind: jsonl` and put `train.jsonl`, `validation.jsonl` and
`test.jsonl` in the source directory, one record per line:

```json
{"text": "Yann LeCun proposed convolutional neural networks.", "entities": [{"start": 0, "end": 10, "label": "researcher"}, {"start": 20, "end": 50, "label": "algorithm"}]}
```

## Layout

| Path | Contents |
|---|---|
| `src/wsp_gliner/scenario.py` | Scenario files and data loading (CrossNER Parquet, JSONL) |
| `src/wsp_gliner/latent.py` | Theta latent space of a tensor scope: anchored weights, GPU detokeniser, chunked backward, refinement |
| `src/wsp_gliner/training.py` | One training loop for every method, with `gliner2`'s boundary-head schedules |
| `src/wsp_gliner/evaluation.py` | Entity-level micro and macro F1 on exact character spans |
| `src/wsp_gliner/theta_io.py` | Loads Theta backbones and shares the LAPE store between them |
| `scripts/finetune.py` | One run, or a grid of runs, of any method |
| `scripts/reconstruct.py` | Reconstruction, refinement and embedding study |
| `scripts/precision.py` | Decoder speed and update error in FP32, TF32 and bfloat16 |
| `scripts/run_main.py`, `scripts/experiments.sh` | The main grid and the full experiment chain |
| `scripts/aggregate.py` | Tables, numbers and plot data for the whitepaper |
| `results/` | Aggregated results (`summary.json`, tables, curves, reconstruction records) |
| `runs/sweep/`, `runs/main/` | One JSON record per run (latents and logs are not versioned) |
