#!/usr/bin/env python
"""Adapt a GLiNER2.5 extractor to a scenario with one method and record the run.

    python scripts/finetune.py --scenario scenarios/crossner-ai.yaml --method latent --scope head \
        --lr 3e-3 --n-train 100 --seed 0 --out results/runs

Several runs can share one process (and one loaded Theta) with --grid: a JSON list of
override dicts, e.g. --grid '[{"method": "weights", "lr": 5e-4}, {"method": "latent", "lr": 3e-3}]'.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

from wsp_gliner.scenario import Scenario
from wsp_gliner.training import RunConfig, run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="scenarios/crossner-ai.yaml")
    ap.add_argument("--method", default="latent", choices=["zeroshot", "weights", "latent", "lora", "full"])
    ap.add_argument("--scope", default="head")
    ap.add_argument("--model", default="fastino/gliner2.5-base-v1")
    ap.add_argument("--theta", default="weightspacelabs/theta-200M")
    ap.add_argument("--n-train", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--theta-precision", default="fp32", choices=["fp32", "tf32", "bf16"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--grid", default=None, help="JSON list of RunConfig overrides")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--out", default="results/runs")
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    scenario = Scenario.load(a.scenario)
    base = RunConfig(method=a.method, scope=a.scope, model_id=a.model, theta_id=a.theta, n_train=a.n_train,
                     seed=a.seed, steps=a.steps, batch_size=a.batch_size, lr=a.lr, eval_every=a.eval_every,
                     theta_precision=a.theta_precision, tag=a.tag)
    configs = [replace(base, **o) for o in json.loads(a.grid)] if a.grid else [base]
    val, test = scenario.split("validation"), scenario.split("test")

    pipelines = {}
    for cfg in configs:
        out = Path(a.out)
        if a.skip_existing and (out / f"{cfg.run_id}.json").exists():
            print(f"== {cfg.run_id} (exists, skipped)")
            continue
        print(f"== {cfg.run_id}", flush=True)
        pipeline = None
        if cfg.method == "latent":
            if cfg.theta_id not in pipelines:
                from wsp_gliner.theta_io import load_theta

                pipelines.clear()
                torch.cuda.empty_cache()
                pipelines[cfg.theta_id] = load_theta(cfg.theta_id)
            pipeline = pipelines[cfg.theta_id]
        train = scenario.few_shot(cfg.n_train, seed=cfg.seed)
        run(cfg, train, val, test, scenario.labels, out_dir=out, pipeline=pipeline,
            log=lambda s: print(s, flush=True))
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
