#!/usr/bin/env python
"""How well does Theta represent GLiNER2.5? Reconstruction, refinement and embedding lookup.

For every (Theta backbone, GLiNER2.5 checkpoint) pair:

1. Encode the whole extractor with Theta's pipeline and decode it again.
2. Relative squared error per component (embeddings, each encoder layer, each head).
3. Scenario F1 with one component at a time replaced by its reconstruction, and with all.
4. Latent refinement (Theta's 10 Adam steps on the latents, no data) of the boundary head
   and of the top encoder layer, then F1 again.
5. Mean-pooled model embedding and its nearest neighbours among the 50,000 models of
   Theta's training population (weightspacelabs/theta-embeddings).

    python scripts/reconstruct.py --theta weightspacelabs/theta-200M --out results/reconstruction
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

from gliner2 import AutoExtractor
from wsp_gliner.evaluation import evaluate
from wsp_gliner.latent import ThetaLatentSpace
from wsp_gliner.scenario import Scenario
from wsp_gliner.theta_io import load_theta


def group_of(name: str) -> str:
    if name.startswith("encoder.embeddings") or "rel_embeddings" in name:
        return "embeddings"
    m = re.search(r"encoder\.encoder\.layer\.(\d+)\.", name)
    if m:
        return f"layer.{int(m.group(1)):02d}"
    if name.startswith("encoder."):
        return "encoder.final_norm"
    return name.split(".")[0]


def rel_err(a: dict, b: dict, names) -> float:
    num = sum(((a[n].float() - b[n].float()) ** 2).sum().item() for n in names)
    den = sum((b[n].float() ** 2).sum().item() for n in names)
    return num / max(den, 1e-30)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", default="weightspacelabs/theta-200M")
    ap.add_argument("--models", nargs="+", default=["fastino/gliner2.5-base-v1", "fastino/gliner2.5-small-v1"])
    ap.add_argument("--scenario", default="scenarios/crossner-ai.yaml")
    ap.add_argument("--refine-steps", type=int, default=10)
    ap.add_argument("--out", default="results/reconstruction")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    scenario = Scenario.load(a.scenario)
    test = scenario.split("test")
    pipe = load_theta(a.theta)
    backbone = a.theta.split("/")[-1]
    bf16 = next(pipe.model.parameters()).dtype == torch.bfloat16
    table = pq.read_table(hf_hub_download("weightspacelabs/theta-embeddings", f"{backbone}/population.parquet",
                                          repo_type="dataset"))
    population = table.column("latent").combine_chunks().values.to_numpy().reshape(len(table), -1)
    model_type = np.array([t or "unknown" for t in table.column("model_type").to_pylist()])
    domain = table.column("domain").to_numpy()

    for model_id in a.models:
        tag = f"{backbone}__{model_id.split('/')[-1]}"
        print(f"== {tag}", flush=True)
        model = AutoExtractor.from_pretrained(model_id, map_location="cuda")
        params = dict(model.named_parameters())
        w0 = {n: p.detach().clone() for n, p in params.items()}
        result = {"theta": a.theta, "model": model_id, "weights": sum(p.numel() for p in w0.values())}

        def score(replacement: dict | None) -> dict:
            with torch.no_grad():
                for n, p in params.items():
                    p.copy_(replacement[n] if replacement and n in replacement else w0[n])
            s = evaluate(model, test, scenario.labels)
            return {"micro_f1": s.micro_f1, "macro_f1": s.macro_f1}

        t = time.time()
        encoded = pipe.encode(model, batch_size=8)
        decoded = pipe.decode(encoded, batch_size=8)
        result["encode_decode_seconds"] = time.time() - t
        recon = {n: v.to("cuda") for n, v in decoded.state_dict.items()}
        result["windows"] = len(encoded.latents)

        groups: dict[str, list[str]] = {}
        for n in w0:
            groups.setdefault(group_of(n), []).append(n)
        result["groups"] = {
            g: {"weights": sum(w0[n].numel() for n in names), "rel_err": rel_err(recon, w0, names)}
            for g, names in sorted(groups.items())
        }
        result["rel_err_all"] = rel_err(recon, w0, list(w0))
        print(f"  encode+decode {result['encode_decode_seconds']:.0f}s, {result['windows']} windows, "
              f"rel err {result['rel_err_all']:.4f}", flush=True)

        f1 = {"original": score(None), "all": score(recon)}
        encoder = [n for n in w0 if n.startswith("encoder.")]
        f1["encoder"] = score({n: recon[n] for n in encoder})
        f1["embeddings"] = score({n: recon[n] for n in groups["embeddings"]})
        f1["boundary_head"] = score({n: recon[n] for n in groups["boundary_head"]})
        for g in sorted(k for k in groups if k.startswith("layer.")):
            f1[g] = score({n: recon[n] for n in groups[g]})
        result["f1_replaced"] = f1
        print("  F1 " + " ".join(f"{k}={v['micro_f1']:.1f}" for k, v in f1.items()), flush=True)

        # Latent refinement on two scopes, each encoded on its own (as in training).
        top = max(k for k in groups if k.startswith("layer."))
        refined = {}
        for scope, names in (("boundary_head", groups["boundary_head"]), (top, groups[top])):
            space = ThetaLatentSpace(pipe, {n: w0[n] for n in names}, precision="bf16" if bf16 else "fp32",
                                     chunk_windows=4)
            before = rel_err(space.reconstruct(space.z0), w0, names)
            z, trace = space.refine(a.refine_steps)
            after_w = space.reconstruct(z)
            refined[scope] = {
                "windows": space.stats.windows,
                "rel_err_scope_encoding": before,
                "rel_err_refined": rel_err(after_w, w0, names),
                "trace": trace,
                "f1_scope_encoding": score(space.reconstruct(space.z0)),
                "f1_refined": score(after_w),
            }
            print(f"  refine {scope}: err {before:.4f} -> {refined[scope]['rel_err_refined']:.4f}, "
                  f"F1 {refined[scope]['f1_scope_encoding']['micro_f1']:.1f} -> "
                  f"{refined[scope]['f1_refined']['micro_f1']:.1f}", flush=True)
            del space
            torch.cuda.empty_cache()
        result["refinement"] = refined

        # Embedding: mean of the latents of all real (non-padding) tokens, as in embed.ipynb.
        windows = pipe.prepare_state(encoded.state_dict)
        valid = [w.mask.any(dim=-1) for w in windows]
        emb = torch.cat([z[k.to(z.device)].float().cpu() for z, k in zip(encoded.latents, valid)]).mean(0)
        x = torch.nn.functional.normalize(torch.tensor(population, dtype=torch.float32), dim=1)
        sims = x @ torch.nn.functional.normalize(emb, dim=0)
        top_k = sims.topk(10)
        result["embedding"] = emb.tolist()
        result["neighbours"] = [
            {"model_idx": int(i), "cosine": float(s), "model_type": str(model_type[i]), "domain": str(domain[i])}
            for s, i in zip(top_k.values.tolist(), top_k.indices.tolist())
        ]
        print("  nearest: " + ", ".join(f"{n['model_type']}({n['cosine']:.4f})" for n in result["neighbours"][:5]),
              flush=True)
        (out / f"{tag}.json").write_text(json.dumps(result, indent=1))
        del model, encoded, decoded, recon
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
