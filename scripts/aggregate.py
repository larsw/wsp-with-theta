#!/usr/bin/env python
"""Turn run records into the tables, numbers and plot data that the whitepaper includes.

Reads   runs/sweep/*.json, runs/main/*.json, results/reconstruction/*.json, results/precision.json
Writes  results/numbers.tex          (\\newcommand macros used in the text)
        results/tables/*.tex         (booktabs tables)
        results/curves/*.csv         (pgfplots data)
        results/summary.json         (everything above in one machine-readable file)

Missing inputs produce placeholder tables, so the paper always builds.
"""

from __future__ import annotations

import collections
import glob
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
TABLES = RES / "tables"
CURVES = RES / "curves"

METHOD_LABEL = {
    ("zeroshot", ""): "Zero-shot",
    ("weights", "head"): "Weights, boundary head",
    ("latent", "head"): "Theta latents, boundary head",
    ("weights", "head+top1"): "Weights, head + top layer",
    ("latent", "head+top1"): "Theta latents, head + top layer",
    ("lora", ""): "LoRA ($r=8$), encoder + heads",
    ("full", ""): "Full fine-tuning",
}
ORDER = list(METHOD_LABEL)
numbers: dict[str, str] = {}
summary: dict = {}


DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def macro(name: str, value) -> None:
    """Define \\name in numbers.tex; TeX command names cannot contain digits or symbols."""
    name = "".join(DIGITS[int(c)] if c.isdigit() else c for c in name if c.isalnum())
    numbers[name] = value if isinstance(value, str) else f"{value}"


def load(pattern: str) -> list[dict]:
    return [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(ROOT / pattern)))]


def key(run: dict) -> tuple[str, str]:
    c = run["config"]
    scope = c["scope"] if c["method"] in ("weights", "latent") else ""
    return c["method"], scope


def fmt(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}"


def pm(values: list[float], d: int = 1) -> str:
    if not values:
        return "--"
    if len(values) == 1:
        return fmt(values[0], d)
    return f"{statistics.mean(values):.{d}f}\\,$\\pm$\\,{statistics.stdev(values):.{d}f}"


def write(name: str, text: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text(text)


def placeholder(name: str, caption: str, label: str) -> None:
    write(name, f"\\begin{{table}}[htbp]\\centering\\caption{{{caption}}}\\label{{{label}}}\n"
                f"\\small (results not yet available)\\end{{table}}\n")


# ------------------------------------------------------------------ components
def components() -> None:
    from safetensors import safe_open

    def groups(model: str) -> dict[str, int]:
        files = glob.glob(str(Path.home() / f".cache/huggingface/hub/models--fastino--{model}/snapshots/*/model.safetensors"))
        if not files:
            return {}
        out = collections.Counter()
        with safe_open(files[0], "pt") as f:
            for k in f.keys():
                n = math.prod(f.get_slice(k).get_shape())
                if k.startswith("encoder.embeddings") or "rel_embeddings" in k or k.startswith("encoder.encoder.LayerNorm"):
                    out["Embeddings (token, relative position, norms)"] += n
                elif k.startswith("encoder."):
                    out["Encoder layers"] += n
                else:
                    out[{"boundary_head": "Boundary head (entities, spans)", "classifier": "Classification head",
                         "relation_scorer": "Relation scorer", "record_decoder": "Record decoder"}[k.split(".")[0]]] += n
        return out

    base, small = groups("gliner2.5-base-v1"), groups("gliner2.5-small-v1")
    if not base:
        placeholder("components.tex", "Components of GLiNER2.5.", "tab:components")
        return
    tb, ts = sum(base.values()), sum(small.values())
    rows = []
    for g in ["Embeddings (token, relative position, norms)", "Encoder layers", "Boundary head (entities, spans)",
              "Classification head", "Relation scorer", "Record decoder"]:
        rows.append(f"{g} & \\num{{{base[g]}}} & {100 * base[g] / tb:.1f}\\% & \\num{{{small.get(g, 0)}}} \\\\")
    rows.append(f"\\midrule\nTotal & \\num{{{tb}}} & 100\\% & \\num{{{ts}}} \\\\")
    write("components.tex", "\\begin{table}[htbp]\n\\centering\n"
          "\\caption{Weights of the GLiNER2.5 extraction checkpoints by component, counted from the released "
          "\\code{model.safetensors}. Both encoders have 12 layers; the base layers are 768 wide, the small ones 384.}\n"
          "\\label{tab:components}\n\\small\n\\begin{tabular}{@{}lrrr@{}}\n\\toprule\n"
          "Component & \\code{base-v1} & share & \\code{small-v1} \\\\\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    macro("BaseWeights", f"\\num{{{tb}}}")
    macro("BoundaryHeadWeights", f"\\num{{{base['Boundary head (entities, spans)']}}}")


# ------------------------------------------------------------------ precision
def precision() -> None:
    p = RES / "precision.json"
    if not p.exists():
        prelim = RES / "preliminary.json"
        if not prelim.exists():
            placeholder("precision.tex", "Decoder precision.", "tab:precision")
            return
        pre = json.loads(prelim.read_text())["precision_head_top2"]
        d = {"sigma": pre["sigma"], "preliminary": True,
             "rows": [dict(r, scope=pre["scope"], windows=pre["windows"], update_rel_to_w0=pre["update_rel_to_w0"],
                           step_overhead_s=r["decode_s"] + r["backward_s"]) for r in pre["rows"]]}
    else:
        d = json.loads(p.read_text())
    rows = []
    for r in d["rows"]:
        scope = {"head": "boundary head", "head+top1": "head + top layer", "head+top2": "head + top 2 layers"}[r["scope"]]
        rows.append(f"{scope} & {r['windows']} & {r['precision'].upper().replace('BF16', 'bfloat16')} & "
                    f"{r['decode_s']:.2f} & {r['backward_s']:.2f} & "
                    f"{'--' if r['precision'] == 'fp32' else fmt(100 * r['update_err_vs_fp32'], 1) + '\\%'} \\\\")
        summary.setdefault("precision", []).append(r)
        name = "Prec" + {"head": "Head", "head+top1": "HeadTop", "head+top2": "HeadTopTwo"}[r["scope"]]
        short = {"fp32": "FP", "tf32": "TF", "bf16": "BF"}[r["precision"]]
        macro(f"{name}Windows", r["windows"])
        macro(f"{name}{short}Step", fmt(r["step_overhead_s"], 1))
        if r["precision"] != "fp32":
            macro(f"{name}{short}Err", fmt(100 * r["update_err_vs_fp32"], 1))
    moves = [100 * r["update_rel_to_w0"] for r in d["rows"] if r["precision"] == "fp32"]
    macro("PrecMoveMin", fmt(min(moves), 1))
    macro("PrecMoveMax", fmt(max(moves), 1))
    write("precision.tex", "\\begin{table}[htbp]\n\\centering\n"
          f"\\caption{{Theta-200M decoder cost per latent step and error of the anchored update for "
          f"\\code{{gliner2.5-base-v1}}. Decode: step~1 of Section~\\ref{{sec:backprop}}; backward: step~4. "
          f"Error: relative distance of $w_S(\\Z_0+\\delta)-w^0_S$ from its FP32 value for a random "
          f"$\\delta$ with standard deviation {d['sigma']}, which moves the weights by "
          f"{fmt(min(moves), 1)} to {fmt(max(moves), 1)}\\%. Times on the laptop GPU of Section~\\ref{{sec:hardware}}."
          f"{' Preliminary: one interactive measurement.' if d.get('preliminary') else ''}}}\n"
          "\\label{tab:precision}\n\\small\n\\begin{tabular}{@{}lrlrrr@{}}\n\\toprule\n"
          "Scope & Windows & Precision & Decode (s) & Backward (s) & Update error \\\\\n\\midrule\n" +
          "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


# ------------------------------------------------------------------ sweep
def sweep() -> None:
    runs = load("runs/sweep/*.json")
    if not runs:
        placeholder("sweep.tex", "Learning-rate sweep.", "tab:sweep")
        return
    rows, best = [], {}
    for k in ORDER:
        group = sorted((r for r in runs if key(r) == k), key=lambda r: (r["config"]["lr"], r["config"].get("encoder_lr", 0)))
        for r in group:
            c = r["config"]
            lr = f"{c['lr']:g}" + (f" / enc {c['encoder_lr']:g}" if c["method"] == "full" else "")
            if c["method"] == "zeroshot":
                lr = "--"
            v = r["best_val"]["micro_f1"]
            if k not in best or v > best[k]["best_val"]["micro_f1"]:
                best[k] = r
            rows.append((k, lr, v, r["test_at_best"]["micro_f1"], r["best_step"]))
    lines = []
    last = None
    for k, lr, v, t, s in rows:
        label = METHOD_LABEL[k] if k != last else ""
        mark = "\\textbf{" if best[k]["best_val"]["micro_f1"] == v else "{"
        lines.append(f"{label} & {lr} & {mark}{fmt(v)}}} & {fmt(t)} & {s} \\\\")
        last = k
    write("sweep.tex", "\\begin{table}[htbp]\n\\centering\n"
          "\\caption{Learning-rate selection on the validation split ($n=100$, seed 0, 300 steps). "
          "Bold: the setting used in the main experiments.}\n\\label{tab:sweep}\n\\small\n"
          "\\begin{tabular}{@{}llrrr@{}}\n\\toprule\nMethod & Learning rate & Val.\\ micro-F1 & Test micro-F1 & Best step \\\\\n"
          "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    summary["sweep_best_lr"] = {"/".join(k): best[k]["config"]["lr"] for k in best}
    zero = [r for r in runs if r["config"]["method"] == "zeroshot"]
    if zero:  # deterministic; main_table() repeats this if the main grid has its own run
        macro("ZeroVal", fmt(zero[0]["best_val"]["micro_f1"]))
        macro("ZeroMicro", fmt(zero[0]["test_at_best"]["micro_f1"]))
        macro("ZeroMacro", fmt(zero[0]["test_at_best"]["macro_f1"]))
    for k, r in best.items():
        c = r["config"]
        name = "".join(p.capitalize() for p in (k[0] + " " + k[1].replace("+", " ")).split())
        name = name.replace("1", "One").replace("2", "Two")
        macro(f"Lr{name}", f"\\num{{{c['lr']:g}}}")
        macro(f"Sweep{name}Val", fmt(r["best_val"]["micro_f1"]))
        macro(f"Sweep{name}Test", fmt(r["test_at_best"]["micro_f1"]))
        macro(f"Sweep{name}TestMacro", fmt(r["test_at_best"]["macro_f1"]))
        macro(f"Sweep{name}Minutes", fmt(r["seconds"] / 60))
        if c["method"] == "full":
            macro("LrFullEncoder", f"\\num{{{c['encoder_lr']:g}}}")


# ------------------------------------------------------------------ main experiment
def main_table() -> None:
    runs = load("runs/main/*.json")
    if not runs:
        placeholder("main.tex", "Main results.", "tab:main")
        return
    by = collections.defaultdict(list)
    for r in runs:
        n = r["config"]["n_train"] or 100
        by[(key(r), n)].append(r)
    ns = sorted({n for (_, n) in by})
    rows = []
    for k in ORDER:
        if not any((k, n) in by for n in ns):
            continue
        cells = []
        for n in ns:
            rs = by.get((k, n), [])
            cells.append(pm([r["test_at_best"]["micro_f1"] for r in rs]))
            cells.append(pm([r["test_at_best"]["macro_f1"] for r in rs]))
        any_run = next(r for n in ns for r in by.get((k, n), []))
        secs = [r["seconds"] for n in ns for r in by.get((k, n), [])]
        mem = [r.get("peak_gpu_gb", 0) for n in ns for r in by.get((k, n), [])]
        trainable = any_run["trainable"]
        rows.append(f"{METHOD_LABEL[k]} & {('\\num{' + str(trainable) + '}') if trainable else '--'} & "
                    + " & ".join(cells) +
                    f" & {fmt(statistics.mean(secs) / 60, 1) if k[0] != 'zeroshot' else '--'} & "
                    f"{fmt(max(mem), 1) if k[0] != 'zeroshot' else '--'} \\\\")
        for n in ns:
            rs = by.get((k, n), [])
            if rs:
                tag = "".join(p.capitalize() for p in (k[0] + " " + k[1].replace("+", " ")).split()) + f"N{n}"
                tag = tag.replace("1", "One").replace("2", "Two").replace("5", "Five").replace("0", "Zero")
                micro = [r["test_at_best"]["micro_f1"] for r in rs]
                macro(f"{tag}Micro", fmt(statistics.mean(micro)))
                macro(f"{tag}MicroSd", fmt(statistics.stdev(micro)) if len(micro) > 1 else "0.0")
                macro(f"{tag}Macro", fmt(statistics.mean([r["test_at_best"]["macro_f1"] for r in rs])))
                macro(f"{tag}Minutes", fmt(statistics.mean([r["seconds"] for r in rs]) / 60))
                macro(f"{tag}Seeds", str(len(rs)))
                summary.setdefault("main", {})[f"{'/'.join(k)}/n{n}"] = {
                    "micro": micro, "macro": [r["test_at_best"]["macro_f1"] for r in rs],
                    "seconds": [r["seconds"] for r in rs], "trainable": trainable,
                    "best_step": [r["best_step"] for r in rs]}
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{$n={n}$}}" for n in ns)
    sub = " & ".join("micro & macro" for _ in ns)
    rules = " ".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(len(ns)))
    write("main.tex", "\\begin{table}[htbp]\n\\centering\n"
          "\\caption{Test F1 on the scenario after adaptation with $n$ training sentences (mean $\\pm$ standard "
          "deviation over three seeds; the zero-shot model is deterministic). \\emph{Trainable}: values the optimiser "
          "updates. \\emph{Time}: wall-clock minutes per run of 300 steps including evaluation; \\emph{GB}: peak GPU "
          "memory. Weights are selected by validation micro-F1.}\n\\label{tab:main}\n\\small\n"
          "\\setlength{\\tabcolsep}{4.2pt}\n"
          f"\\begin{{tabular}}{{@{{}}lr{'rr' * len(ns)}rr@{{}}}}\n\\toprule\n"
          f" & & {head} & & \\\\\n{rules}\n"
          f"Method & Trainable & {sub} & Time & GB \\\\\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    # curves: mean validation micro-F1 per step, per method, per n
    CURVES.mkdir(parents=True, exist_ok=True)
    for n in ns:
        for k in ORDER:
            rs = by.get((k, n), [])
            if not rs or k[0] == "zeroshot":
                continue
            steps = sorted({p["step"] for r in rs for p in r["curve"]})
            lines = ["step,mean,lo,hi"]
            for s in steps:
                vals = [p["val_micro"] for r in rs for p in r["curve"] if p["step"] == s]
                m = statistics.mean(vals)
                lo, hi = min(vals), max(vals)
                lines.append(f"{s},{m:.3f},{lo:.3f},{hi:.3f}")
            (CURVES / f"{k[0]}_{k[1].replace('+', '-') or 'all'}_n{n}.csv").write_text("\n".join(lines) + "\n")
    # learning speed: validation micro-F1 after 25/50/100 steps, and first step reaching a threshold
    speed_rows = []
    for n in ns:
        for k in ORDER:
            rs = by.get((k, n), [])
            if not rs or k[0] == "zeroshot":
                continue

            def at(step):
                vals = [p["val_micro"] for r in rs for p in r["curve"] if p["step"] == step]
                return statistics.mean(vals) if vals else float("nan")

            best_val = statistics.mean([r["best_val"]["micro_f1"] for r in rs])
            speed_rows.append(f"{n} & {METHOD_LABEL[k]} & {fmt(at(25))} & {fmt(at(50))} & {fmt(at(100))} & "
                              f"{fmt(at(300))} & {fmt(best_val)} \\\\")
            summary.setdefault("speed", {})[f"{'/'.join(k)}/n{n}"] = {
                "val@25": at(25), "val@50": at(50), "val@100": at(100), "val@300": at(300), "best_val": best_val}
        speed_rows.append("\\midrule")
    if speed_rows:
        speed_rows.pop()
        write("speed.tex", "\\begin{table}[htbp]\n\\centering\n"
              "\\caption{Learning speed: validation micro-F1 after a given number of steps (mean over seeds), "
              "and the best value reached in 300 steps.}\n\\label{tab:speed}\n\\small\n"
              "\\begin{tabular}{@{}rlrrrrr@{}}\n\\toprule\n"
              "$n$ & Method & 25 & 50 & 100 & 300 & best \\\\\n\\midrule\n" + "\n".join(speed_rows) +
              "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    zero = [r for r in runs if r["config"]["method"] == "zeroshot"]
    if zero:
        macro("ZeroVal", fmt(zero[0]["best_val"]["micro_f1"]))
        macro("ZeroMicro", fmt(zero[0]["test_at_best"]["micro_f1"]))
        macro("ZeroMacro", fmt(zero[0]["test_at_best"]["macro_f1"]))


# ------------------------------------------------------------------ reconstruction
def reconstruction() -> None:
    runs = load("results/reconstruction/*.json")
    preliminary = not runs
    if preliminary:
        runs = load("runs/test_recon/*.json")
    if not runs:
        placeholder("reconstruction.tex", "Reconstruction.", "tab:recon")
        return
    order = {"theta-200M": 0, "theta-1B": 1, "theta-3B": 2}
    runs.sort(key=lambda r: (r["model"], order.get(r["theta"].split("/")[-1], 9)))
    rows = []
    CURVES.mkdir(parents=True, exist_ok=True)
    for r in runs:
        theta = r["theta"].split("/")[-1]
        model = r["model"].split("/")[-1].replace("gliner2.5-", "").replace("-v1", "")
        f = r["f1_replaced"]
        ref = r["refinement"]
        top = [k for k in ref if k.startswith("layer.")][0]
        rows.append(
            f"{model} & {theta} & {100 * r['rel_err_all']:.1f} & {fmt(f['original']['micro_f1'])} & "
            f"{fmt(f['all']['micro_f1'])} & {fmt(f['encoder']['micro_f1'])} & {fmt(f['embeddings']['micro_f1'])} & "
            f"{fmt(f['boundary_head']['micro_f1'])} & {fmt(ref['boundary_head']['f1_refined']['micro_f1'])} & "
            f"{fmt(f[top]['micro_f1'])} & {fmt(ref[top]['f1_refined']['micro_f1'])} \\\\")
        tag = f"{model.capitalize()}{theta.replace('theta-', 'Theta').replace('200M', 'Small').replace('1B', 'One').replace('3B', 'Three')}"
        macro(f"Rec{tag}Err", fmt(100 * r["rel_err_all"]))
        macro(f"Rec{tag}All", fmt(f["all"]["micro_f1"]))
        macro(f"Rec{tag}Head", fmt(f["boundary_head"]["micro_f1"]))
        macro(f"Rec{tag}HeadErr", fmt(100 * r["groups"]["boundary_head"]["rel_err"]))
        macro(f"Rec{tag}HeadRef", fmt(ref["boundary_head"]["f1_refined"]["micro_f1"]))
        macro(f"Rec{tag}HeadRefErr", fmt(100 * ref["boundary_head"]["rel_err_refined"]))
        macro(f"Rec{tag}Top", fmt(f[top]["micro_f1"]))
        macro(f"Rec{tag}TopRef", fmt(ref[top]["f1_refined"]["micro_f1"]))
        macro(f"Rec{tag}EmbErr", fmt(100 * r["groups"]["embeddings"]["rel_err"]))
        macro(f"Rec{tag}Emb", fmt(f["embeddings"]["micro_f1"]))
        macro(f"Rec{tag}Enc", fmt(f["encoder"]["micro_f1"]))
        macro(f"Rec{tag}Seconds", fmt(r["encode_decode_seconds"], 0))
        macro(f"Rec{tag}Windows", str(r["windows"]))
        nb = r["neighbours"][0]
        macro(f"Rec{tag}NNCos", f"{nb['cosine']:.4f}")
        macro(f"Rec{tag}NNType", nb["model_type"])
        macro(f"Rec{tag}NNSecondCos", f"{r['neighbours'][1]['cosine']:.4f}")
        macro(f"Rec{tag}NNSecondType", r["neighbours"][1]["model_type"])
        # per-layer error curve
        layers = sorted(k for k in r["groups"] if k.startswith("layer."))
        (CURVES / f"recon_layers_{model}_{theta}.csv").write_text(
            "layer,err,f1\n" + "\n".join(
                f"{int(k.split('.')[1])},{100 * r['groups'][k]['rel_err']:.3f},{f[k]['micro_f1']:.3f}" for k in layers) + "\n")
        summary.setdefault("reconstruction", []).append({k: v for k, v in r.items() if k != "embedding"})
    write("reconstruction.tex", "\\begin{table}[tbp]\n\\centering\n"
          "\\caption{Theta's reconstruction of GLiNER2.5 and its effect on the scenario's test micro-F1. "
          "\\emph{Err}: relative squared error $\\lVert\\hat w-w\\rVert^2/\\lVert w\\rVert^2$ over all weights, in percent. "
          "The F1 columns replace one part of the extractor by its reconstruction and keep the rest: everything, "
          "the encoder, the embeddings, the boundary head (plain, then after 10 refinement steps on the head's own encoding), "
          "and the top encoder layer (plain, then refined)."
          + (" Preliminary: theta-200M and the small checkpoint only, two refinement steps instead of ten." if preliminary else "")
          + "}\n"
          "\\label{tab:recon}\n\\small\n\\setlength{\\tabcolsep}{3.6pt}\n"
          "\\begin{tabular}{@{}llrrrrrrrrr@{}}\n\\toprule\n"
          " & & & & \\multicolumn{7}{c}{Micro-F1 with this part reconstructed} \\\\\n\\cmidrule(l){5-11}\n"
          "Model & Theta & Err & Original & All & Encoder & Embed. & Head & refined & Top layer & refined \\\\\n"
          "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def early() -> None:
    """The first comparison of all five methods: 50 steps, n=100, seed 0 (runs/smoke)."""
    runs = load("runs/smoke/*.json")
    if not runs:
        return
    rows = []
    for k in ORDER:
        for r in runs:
            if key(r) != k:
                continue
            t = r["test_at_best"]
            name = {"zeroshot": "Zero", "weights": "Weights", "latent": "Latent", "lora": "Lora", "full": "Full"}[k[0]]
            macro(f"Early{name}", fmt(t["micro_f1"]))
            macro(f"Early{name}Macro", fmt(t["macro_f1"]))
            macro(f"Early{name}Seconds", fmt(r["seconds"], 0))
            rows.append(f"{METHOD_LABEL[k]} & {('\\num{' + str(r['trainable']) + '}') if r['trainable'] else '--'} & "
                        f"{fmt(r['best_val']['micro_f1'])} & {fmt(t['micro_f1'])} & {fmt(t['macro_f1'])} & "
                        f"{fmt(r['seconds'], 0) if r['trainable'] else '--'} \\\\")
    write("early.tex", "\\begin{table}[htbp]\n\\centering\n"
          "\\caption{First comparison of all methods after 50 steps ($n=100$, seed 0, one run each; learning rate "
          "$5\\cdot10^{-4}$ for the weight-space methods and $3\\cdot10^{-3}$ for the latents, before the sweep). "
          "\\emph{Trainable}: values the optimiser updates; \\emph{Time}: seconds for 50 steps with two evaluations.}\n"
          "\\label{tab:early}\n\\small\n\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n"
          "Method & Trainable & Val.\\ micro & Test micro & Test macro & Time (s) \\\\\n\\midrule\n" + "\n".join(rows) +
          "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def preliminary_numbers() -> None:
    p = RES / "preliminary.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    h = d["head_base_theta200M"]
    macro("PreHeadErr", fmt(100 * h["rel_err"]))
    macro("PreHeadRecon", fmt(h["f1_reconstructed"]))
    macro("PreHeadRefined", fmt(h["f1_refined_10_steps"]))
    macro("PreHeadDecode", f"{h['decode_s_fp32']:.2f}")
    a = d["active_head_base"]
    macro("PreActiveErr", fmt(100 * a["rel_err"]))
    pr = {r["precision"]: r for r in d["precision_head_top2"]["rows"]}
    macro("PreTopTwoErr", fmt(100 * d["precision_head_top2"]["reconstruction_rel_err"]))
    macro("PreTopTwoStepFP", fmt(pr["fp32"]["decode_s"] + pr["fp32"]["backward_s"], 0))
    macro("PreTopTwoStepTF", fmt(pr["tf32"]["decode_s"] + pr["tf32"]["backward_s"], 0))
    macro("PreTopTwoStepBF", fmt(pr["bf16"]["decode_s"] + pr["bf16"]["backward_s"], 1))
    macro("PreTFErr", fmt(100 * pr["tf32"]["update_err_vs_fp32"], 0))
    macro("PreBFErr", fmt(100 * pr["bf16"]["update_err_vs_fp32"], 0))


def main() -> None:
    RES.mkdir(exist_ok=True)
    early()
    preliminary_numbers()
    components()
    precision()
    sweep()
    main_table()
    reconstruction()
    (RES / "numbers.tex").write_text(
        "% Written by scripts/aggregate.py -- do not edit.\n" +
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(numbers.items())) + "\n")
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{len(numbers)} numbers, tables: {sorted(p.name for p in TABLES.glob('*.tex'))}")


if __name__ == "__main__":
    main()
