#!/usr/bin/env python
"""Download the AI domain of CrossNER (Parquet conversion on the Hugging Face Hub) to data/crossner_ai/."""

from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

out = Path(__file__).resolve().parent.parent / "data" / "crossner_ai"
out.mkdir(parents=True, exist_ok=True)
for split in ("train", "validation", "test"):
    path = hf_hub_download("DFKI-SLT/cross_ner", f"ai/{split}/0000.parquet", repo_type="dataset",
                           revision="refs/convert/parquet")
    frame = pd.read_parquet(path)
    frame.to_parquet(out / f"{split}.parquet")
    print(f"{split}: {len(frame)} sentences -> {out / f'{split}.parquet'}")
