#!/usr/bin/env python
"""Run the main grid with the learning rates the sweep selected on the validation split.

For every method the sweep (runs/sweep) was run with n=100 and seed 0; the setting with the
best validation micro-F1 is used for all training-set sizes and seeds here. The weight-space
run on the head+top1 scope has no sweep of its own and gets a two-point one first.

    python scripts/run_main.py --stage cheap      # zero-shot, weights, LoRA, full
    python scripts/run_main.py --stage latent     # latent runs (slow)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def best(method: str, scope: str | None = None, directory: str = "runs/sweep") -> dict:
    runs = []
    for f in (ROOT / directory).glob("*.json"):
        r = json.loads(f.read_text())
        c = r["config"]
        if c["method"] == method and (scope is None or c["scope"] == scope):
            runs.append(r)
    if not runs:
        raise SystemExit(f"no sweep runs for {method} {scope}")
    r = max(runs, key=lambda r: r["best_val"]["micro_f1"])
    c = r["config"]
    keep = {"lr": c["lr"]}
    if method == "full":
        keep |= {"encoder_lr": c["encoder_lr"], "tag": c["tag"]}
    print(f"  {method}/{scope}: lr {c['lr']:g} (val {r['best_val']['micro_f1']:.2f})", file=sys.stderr)
    return keep


def finetune(grid: list[dict], out: str) -> None:
    cmd = [sys.executable, str(ROOT / "scripts/finetune.py"), "--skip-existing", "--out", out, "--grid", json.dumps(grid)]
    print(f">>> {len(grid)} runs -> {out}", flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cheap", "latent", "latent-top1"], required=True)
    ap.add_argument("--sizes", type=int, nargs="+", default=[25, 100])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--top1-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--top1-steps", type=int, default=300)
    a = ap.parse_args()
    out = "runs/main"
    grid: list[dict] = []
    if a.stage == "cheap":
        finetune([{"method": "weights", "scope": "head+top1", "lr": lr, "n_train": 100, "seed": 0}
                  for lr in (1e-4, 5e-4)], "runs/sweep")
        grid.append({"method": "zeroshot"})
        for method, scope in (("weights", "head"), ("weights", "head+top1"), ("lora", None), ("full", None)):
            hp = best(method, scope)
            for n in a.sizes:
                for s in a.seeds:
                    grid.append({"method": method, **({"scope": scope} if scope else {}), **hp,
                                 "n_train": n, "seed": s})
    elif a.stage == "latent":
        hp = best("latent", "head")
        grid = [{"method": "latent", "scope": "head", **hp, "n_train": n, "seed": s}
                for n in a.sizes for s in a.seeds]
    else:
        hp = best("latent", "head")
        grid = [{"method": "latent", "scope": "head+top1", **hp, "n_train": 100, "seed": s,
                 "theta_precision": "tf32", "steps": a.top1_steps} for s in a.top1_seeds]
    finetune(grid, out)


if __name__ == "__main__":
    main()
