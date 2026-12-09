"""Loading Theta pipelines without downloading the shared LAPE store more than once.

The three released checkpoints ship the same 1.7 GB LAPE store (``preprocessing/``). For
theta-1B and theta-3B only ``model/`` is downloaded; a local pipeline directory links it
with the store of theta-200M after checking that the LAPE configurations are identical.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from theta import WeightSpacePipeline

REFERENCE = "weightspacelabs/theta-200M"


def load_theta(theta_id: str, cache: str | Path = "runs/theta", bf16: bool | None = None) -> WeightSpacePipeline:
    """Load a released Theta pipeline on CUDA, frozen. theta-3B is loaded in bf16 by default
    (13 GB in fp32 does not fit a 12 GB GPU)."""
    if bf16 is None:
        bf16 = theta_id.endswith("3B")
    if theta_id == REFERENCE:
        path = Path(snapshot_download(REFERENCE))
    else:
        reference = Path(snapshot_download(REFERENCE))
        own = Path(snapshot_download(theta_id, allow_patterns=["model/*", "preprocessing/lape_config.json"]))
        mine = json.loads((own / "preprocessing/lape_config.json").read_text())
        theirs = json.loads((reference / "preprocessing/lape_config.json").read_text())
        if mine != theirs:
            raise ValueError(f"{theta_id} has a different LAPE configuration than {REFERENCE}")
        path = Path(cache) / theta_id.split("/")[-1]
        path.mkdir(parents=True, exist_ok=True)
        for name, target in (("model", own / "model"), ("preprocessing", reference / "preprocessing")):
            link = path / name
            if not link.exists():
                link.symlink_to(target.resolve(), target_is_directory=True)
    kwargs = {"dtype": torch.bfloat16, "use_amp": True} if bf16 else {}
    pipeline = WeightSpacePipeline.from_pretrained(str(path), **kwargs).to("cuda")
    pipeline.model.requires_grad_(False)
    return pipeline
