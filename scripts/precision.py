#!/usr/bin/env python
"""Speed and accuracy of Theta's decoder in FP32, TF32 and bfloat16 for latent adaptation.

For each scope, the anchored weights w0 + dec(z0 + dz) - dec(z0) are computed in every
precision for one fixed latent perturbation dz, and compared with FP32. Also timed: one
decode of all windows (step 1 of the latent step) and one chunked backward (step 4).

    python scripts/precision.py --out results/precision.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from gliner2 import AutoExtractor
from wsp_gliner.latent import ThetaLatentSpace
from wsp_gliner.theta_io import load_theta
from wsp_gliner.training import SCOPES


def timed(fn, repeats: int = 3) -> float:
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / repeats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fastino/gliner2.5-base-v1")
    ap.add_argument("--theta", default="weightspacelabs/theta-200M")
    ap.add_argument("--scopes", nargs="+", default=["head", "head+top1"])
    ap.add_argument("--sigma", type=float, default=0.01, help="std of the latent perturbation")
    ap.add_argument("--out", default="results/precision.json")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoExtractor.from_pretrained(a.model, map_location="cuda")
    pipe = load_theta(a.theta)
    rows = []
    for scope in a.scopes:
        sel = {n: p for n, p in model.named_parameters() if SCOPES[scope](n)}
        ref = None
        for precision in ("fp32", "tf32", "bf16"):
            space = ThetaLatentSpace(pipe, sel, precision=precision, chunk_windows=8)
            g = torch.Generator(device="cuda").manual_seed(0)
            dz = torch.randn(space.z0.shape, generator=g, device="cuda") * a.sigma
            delta = {n: v - space.w0[n] for n, v in space.weights(space.z0 + dz).items()}
            z = space.z0.clone().requires_grad_()
            grads = {n: torch.randn(w.shape, generator=g, device="cuda") * 1e-3 for n, w in space.w0.items()}
            fwd = timed(lambda: space.decode(space.z0))
            bwd = timed(lambda: space.backward(z, grads))
            norm_w0 = sum((w ** 2).sum() for w in space.w0.values()).sqrt().item()
            norm_d = sum((d ** 2).sum() for d in delta.values()).sqrt().item()
            if precision == "fp32":
                ref = delta
                err = 0.0
            else:
                err = (sum(((delta[n] - ref[n]) ** 2).sum() for n in delta).sqrt().item()
                       / sum((ref[n] ** 2).sum() for n in delta).sqrt().item())
            row = {"scope": scope, "precision": precision, "windows": space.stats.windows,
                   "weights": space.stats.weights, "decode_s": fwd, "backward_s": bwd,
                   "step_overhead_s": fwd + bwd, "update_rel_to_w0": norm_d / norm_w0,
                   "update_err_vs_fp32": err, "reconstruction_rel_err": space.stats.reconstruction_rel_err}
            rows.append(row)
            print(json.dumps(row), flush=True)
            del space, z
            torch.cuda.empty_cache()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"theta": a.theta, "model": a.model, "sigma": a.sigma,
                                       "gpu": torch.cuda.get_device_name(), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
