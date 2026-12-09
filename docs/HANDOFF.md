# Handoff: wsp-with-theta (GLiNER2.5 adapted through Theta latents)

Written 2026-12-09 at the end of the first session, on the old laptop. The next session runs on a
faster computer. This file is `docs/HANDOFF.md` in the repo; delete it once the work is finished.

## Goal

The user's original request: research Theta (https://weightspacelabs.ai/theta/ and the pages it
links to) and build two things showing how to program or fine-tune Fastino's GLiNER2.5 models for a
given scenario through Theta:

- a proof of concept;
- a LaTeX whitepaper, styled after `~/code/jena-intrinsic-provenance/`. That repo is on the old
  laptop and may not be on the new machine.

The scenario is CrossNER AI, chosen by the user. Both deliverables exist. The PoC works. The
whitepaper is a **preliminary draft**: most experiments still have to run before its results and
conclusions can be finalised.

## Where things stand

- **Repo:** https://github.com/larsw/wsp-with-theta (public), branch `main`, commits `067ef74` and
  `a2a4136`, plus the commit that added this file. Everything is pushed.
- **README.md** covers setup, the eight experiment stages and their status, where data is stored,
  the build, usage and layout. Don't repeat it here; follow it.
- **Whitepaper:** `docs/whitepaper/*.tex`. Method and design are in `sec-design.tex`. Results,
  discussion, summary and abstract are written against preliminary data.
- **Finished stages:** `sweep` (14 runs in `runs/sweep/*.json`; summarise them with
  `.venv/bin/python scripts/summarize.py runs/sweep`) and `precision` (`results/precision.json`).
  - Sweep headline, test micro-F1:

    | Run | Test micro-F1 |
    |---|---|
    | Zero-shot | 49.3 |
    | Weights, head | 53.7 |
    | Latent, head, best on validation (lr 1e-2, val 51.2) | 52.8 |
    | Latent, head, lr 3e-2 | 53.3 |
    | LoRA | 69.6 |
    | Full fine-tuning | 68.7 |

  - The lr 1e-2 and 3e-2 latent runs were still improving at step 300.
- **Pending stages:** `recon200` (it had just started when it was stopped), `main-cheap`,
  `main-latent`, `recon1b`, `latent-top1`, `recon3b`.

## Next steps

1. **Set up** following README → Setup. Check that `torch.cuda.is_available()` is True and that
   `scripts/fetch_data.py` ran.
2. **Ask the user about hardware consistency before running anything.**
   - The timings in `runs/sweep` and `results/precision.json` come from the laptop: an RTX 3500
     Ada with 12 GB, in power-saving mode. The main grid will run on the new machine.
   - F1 does not depend on the hardware, but the cost comparisons (RQ3) do.
   - Recommendation: delete `results/precision.json` so the `precision` stage re-runs (a few
     minutes), and say in each table which hardware its timings come from.
3. **Ask whether to strengthen the plan now that the GPU is faster.** The current plan was cut
   down for the laptop. Options:
   - `latent-top1` with FP32 decoding and 3 seeds. TF32 is hard-coded in
     `scripts/run_main.py`; the seed count is set with `--top1-seeds`.
   - Load theta-3B in FP32 if the GPU has 24 GB or more. `load_theta` in
     `src/wsp_gliner/theta_io.py` uses bf16 for 3B by default.
   - Longer latent runs, since they had not converged at step 300.
4. **Run the experiments:** `nohup scripts/experiments.sh >/dev/null 2>&1 &`, and follow
   `runs/logs/experiments.log`. Already-finished stages are skipped, so `sweep` and `precision` are
   no-ops unless their outputs were deleted. Never run two GPU jobs at once: on the laptop that
   made each run about 20 times slower.
5. **Finalise** the whitepaper and README with the checklist below, then build, render and inspect
   the PDF. Commit and push.

## Checklist for finalising the whitepaper

- **`whitepaper.tex`:** change the date line from "Preliminary draft … experiments in progress"
  and update the numbers in the abstract.
- **`sec-results.tex`:**
  - Remove the "Status of this draft" box.
  - RQ1 should use the full `results/tables/reconstruction.tex`, covering theta-200M, 1B and 3B
    for both the base and small checkpoints.
  - The per-layer figure currently reads only `results/curves/recon_layers_small_theta-200M.csv`.
    Consider small multiples across Theta sizes.
  - RQ2 should use `results/tables/main.tex`, `speed.tex` and the learning curves under
    `results/curves/`, all written by `main_table()` in `scripts/aggregate.py`.
- **Cost paragraph (`sec-results.tex`) and Numerical Precision paragraph (`sec-design.tex`):** both
  still quote an interactive measurement on the head+top2 scope (`\PreTopTwoStep*`, `\PreTFErr`
  = 9 %, `\PreBFErr` = 56 %). The real benchmark measures the head and head+top1 scopes:
  - update error: TF32 4.4–5 %, bf16 57–71 %;
  - head+top1, 18 windows, decode/backward in seconds: FP32 5.7/14.6, TF32 3.1/12.1,
    bf16 1.7/4.0.

  Switch the text to the `\Prec…` macros in `results/numbers.tex`.
- **`sec-setup.tex` Hardware section:** it describes the laptop in power-saving mode. Update it.
- **`sec-discussion.tex`, `sec-summary.tex` and the Conclusion:** the RQ2 statements are marked
  "provisional". Reword them from the final data and check every number.
- **Early table:** decide whether to keep `tables/early.tex` (the `\Early*` macros, a 50-step
  comparison) as a "first comparison" or drop it.
- **README:** update the Status section and the stage table, and fill the `<!-- RESULTS -->`
  placeholder.
- **Build quality:** zero undefined references, zero overfull boxes. Render pages with `pdftoppm`
  and look at them.

## Gotchas

- **Preliminary inputs.** `runs/smoke/*.json` (the source of `tables/early.tex` and the `\Early*`
  macros) and `runs/test_recon/*.json` (the preliminary reconstruction, source of
  `\RecSmallThetaSmall*`) are committed. `scripts/aggregate.py` rewrites `results/numbers.tex`
  from scratch from these records, so deleting them breaks the build. Once
  `results/reconstruction/*.json` exists, the aggregator uses it instead of `runs/test_recon`;
  check that the reconstruction macro names the text uses still exist (they follow `macro()` in
  `scripts/aggregate.py`).
- **The components table assumes the default Hugging Face cache.** `components()` in
  `scripts/aggregate.py` reads `~/.cache/huggingface/hub/...` directly, so setting `HF_HOME`
  elsewhere silently empties that table.
- **Macro names can't contain digits.** `macro()` spells them out; for example `head+top2` becomes
  `…TopTwo…`.
- **Precision matters.** The anchored update `w0 + Dec(Z) − Dec(Z0)` is a small difference of
  large decoder outputs. bf16 decoding destroys it, so the default is FP32. `scripts/finetune.py`
  sets `allow_tf32=False` globally.
- **theta-1B and theta-3B depend on theta-200M.** They reuse its LAPE store through symlinks in
  `runs/theta/` (see `theta_io.py`), so theta-200M must be downloaded too.
- **pgfplots inside `groupplot`:** write `/pgf/bar width`, not `bar width`. The preamble of
  `whitepaper.tex` top-aligns float pages through `\@fptop`.
- **Chart colours:** the method colours `cZero`…`cFull` in `whitepaper.tex` are Okabe-Ito and pass
  the dataviz validator. `cFull` and `cLora` are close for deuteranopes (ΔE 7.6), so the
  learning-curve figure needs a second cue such as line styles or direct labels next to the
  legend. Never use a dual axis; use small multiples.
- **Every number in the text comes from a macro** generated by `aggregate.py`. Keep it that way;
  don't type results by hand.

## User preferences seen

- Reports should be concise and factual, with caveats stated plainly. Run experiments one at a time.
- Don't use the user's account email anywhere. The whitepaper's author line is already set.
- On the old laptop the user wanted the power-saving profile left alone. That doesn't apply on
  the new machine.

## Suggested skills

- `report-drafting`: rewrite Results, Discussion, Executive Summary and the abstract from the
  final data.
- `dataviz`: load it before drawing the learning-curve figure (five methods) and the
  reconstruction figures across Theta sizes.
- `report-review`: a pass over the whole whitepaper before calling it final.
- `report-copyedit`: consistent terms (latent, weights, scope, anchored) and units.
- `diagnose`: if a stage fails or runs much slower than expected.
