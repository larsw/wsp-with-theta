# wsp-gliner: programming GLiNER2.5 in Theta's weight space

A proof of concept that adapts a [GLiNER2.5](https://fastino.ai/blog/gliner2-5-span-free-information-extraction)
extractor to a scenario by optimising the latents of [Theta](https://weightspacelabs.ai/theta/), the
weight autoencoder of Weight Space Labs, instead of the extractor's weights. It also measures how
well Theta represents GLiNER2.5 at all, and compares latent adaptation with Adam on the same weights,
LoRA and full fine-tuning on one few-shot scenario.

The whitepaper in [`docs/whitepaper/`](docs/whitepaper/) explains the method, the experiments and the
findings; `scripts/build-whitepaper.sh` builds the PDF.

## Status

Work in progress. The whitepaper is a preliminary draft. Of the experiment stages (see
[Running the experiments](#running-the-experiments)), `sweep` and `precision` are finished; the
others are pending. In the sweep (100 training sentences, one seed), adapting the boundary head
through Theta latents reached 53.3 test micro-F1, about the same as training the head's weights
directly (53.7), at about 17 times the time per run. LoRA reached 69.6 and zero-shot scores 49.3.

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

## Setup

### Requirements

- **Linux with an NVIDIA GPU.** All results so far come from a laptop with a 12 GB RTX 3500 Ada
  GPU running in power-saving mode. Training runs peak at under 5 GB of GPU memory; theta-3B is
  loaded in bfloat16 so that it fits in 12 GB (`load_theta` in `src/wsp_gliner/theta_io.py`).
- **Python 3.10 or newer** (tested with 3.12) and [uv](https://docs.astral.sh/uv/). Plain `pip`
  works too, but the scripts expect the virtual environment in `.venv/`.
- **About 21 GB of disk** for downloads from the Hugging Face Hub: theta-200M 2.5 GB, theta-1B
  3.6 GB, theta-3B 13 GB, and the GLiNER2.5 base and small checkpoints about 1 GB together.
  theta-1B and theta-3B are only needed for the reconstruction stages.
- **No Hugging Face account.** All models and datasets used are public and ungated. Theta's
  bundled LAPE store already has every GLiNER2.5 tensor name, so Qwen3-Embedding-8B is not needed.
- **TeX Live** with `latexmk`, `pdflatex` and `biber` to build the whitepaper, or Docker instead.

Tested with PyTorch 2.15 (CUDA 13.2), Transformers 5.27, PEFT 0.22, Diffusers 0.43,
`gliner2` 2.2.0 and `wsl-theta` 1.0.2.

### Installation

```bash
git clone https://github.com/larsw/wsp-with-theta.git
cd wsp-with-theta
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"   # must print True
.venv/bin/python scripts/fetch_data.py                                  # CrossNER AI -> data/crossner_ai/
```

If the default PyTorch wheel does not match the machine's NVIDIA driver, install a matching
build from the [PyTorch index](https://pytorch.org/get-started/locally/) into `.venv` first.
Models are downloaded on first use.

### Where things are stored

| Path | Contents | In git |
|---|---|---|
| `~/.cache/huggingface/` (or `$HF_HOME`) | Theta and GLiNER2.5 checkpoints, Theta's embedding table | no |
| `data/crossner_ai/` | The scenario's data, from `scripts/fetch_data.py` | no |
| `runs/theta/` | Pipeline folders that link theta-1B and theta-3B to theta-200M's shared LAPE store | no |
| `runs/sweep/`, `runs/main/` | One JSON record per run | yes |
| `runs/smoke/`, `runs/test_recon/` | Records behind the preliminary draft: a 50-step comparison and a first reconstruction run | yes |
| `runs/**/*.latents.pt` | Adapted latents of latent runs | no |
| `runs/logs/` | Logs of `scripts/experiments.sh` | no |
| `results/` | Aggregated tables, numbers, plot data and reconstruction records | yes |

## Running the experiments

`scripts/experiments.sh` runs every experiment of the whitepaper, one stage after the other:

| Stage | What it runs | Status |
|---|---|---|
| `sweep` | Learning-rate sweep of every method (100 training sentences, seed 0) | done |
| `precision` | Decoder speed and update error in FP32, TF32 and bfloat16 | done |
| `recon200` | Reconstruction, refinement and embedding study with theta-200M | pending |
| `main-cheap` | Zero-shot, weights (head, head+top1), LoRA and full fine-tuning; 25 and 100 sentences, 3 seeds | pending |
| `main-latent` | Latents of the boundary head, same grid | pending |
| `recon1b` | Reconstruction study with theta-1B | pending |
| `latent-top1` | Latents of the head and the top encoder layer, TF32, 100 sentences, 1 seed | pending |
| `recon3b` | Reconstruction study with theta-3B | pending |

```bash
nohup scripts/experiments.sh > /dev/null 2>&1 &
tail -f runs/logs/experiments.log            # one line per stage; details in runs/logs/<stage>.log
STAGES="recon200 main-cheap" scripts/experiments.sh   # only some stages
```

The script can be stopped and started again: finished runs and stages are skipped. Run one
experiment at a time; two processes sharing the GPU slowed each other down about 20 times. For
reference, on the laptop above a weight-space run took 1 to 4 minutes and a latent run of the
boundary head 17 to 20 minutes.

The main grid uses the learning rate with the best validation score in `runs/sweep/`. The plan
was sized for that laptop: `latent-top1` uses TF32 and one seed. On a faster GPU, more seeds
(`--top1-seeds 0 1 2` for `scripts/run_main.py --stage latent-top1`) and FP32 decoding (set in
`scripts/run_main.py`) make the comparison stronger.

## Building the whitepaper

```bash
scripts/build-whitepaper.sh                   # -> docs/whitepaper/build/whitepaper.pdf
WHITEPAPER_DOCKER=1 scripts/build-whitepaper.sh   # without a local TeX installation
```

The script first runs `scripts/aggregate.py`, which turns the run records into the tables,
numbers and plot data in `results/`, so the PDF always reflects the finished runs.

## Usage

```bash
# Zero-shot, then latent adaptation of the boundary head on 25 examples
.venv/bin/python scripts/finetune.py --method zeroshot --out runs/mine
.venv/bin/python scripts/finetune.py --method latent --scope head --lr 1e-2 --n-train 25 --out runs/mine
```

`--method` is one of `zeroshot`, `weights`, `latent`, `lora`, `full`; `--scope` (for `weights` and
`latent`) is `head`, `head+top1` or `head+top2`; `--theta-precision tf32` speeds up large latent
scopes at some cost in accuracy (see the whitepaper, Section 3.6). `--grid` takes a JSON list of
settings to run several configurations in one process.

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
