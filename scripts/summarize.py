#!/usr/bin/env python
"""Print a one-line summary of every run JSON in the given directories."""

import json
import sys
from pathlib import Path

for directory in sys.argv[1:] or ["runs/sweep"]:
    for f in sorted(Path(directory).glob("*.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        bv = r.get("best_val", {}).get("micro_f1", 0.0)
        t = r["test_at_best"]
        print(f"{f.stem[:64]:64s} best@{r['best_step']:3d} val {bv:5.2f} test {t['micro_f1']:5.2f}/{t['macro_f1']:5.2f}"
              f" final {r['test_final']['micro_f1']:5.2f} {r['seconds']:6.0f}s {r.get('peak_gpu_gb', 0):4.1f}GB"
              f" trainable {r['trainable']:,}")
