# WeightCode vs. Theta for this project

Question: is [Gen-Verse/WeightCode](https://github.com/Gen-Verse/WeightCode) a better fit than Theta
for adapting a GLiNER2.5 extractor to a few-shot NER scenario (CrossNER AI)?

**Verdict: no, not as a drop-in replacement.** Keep Theta for this PoC; treat WeightCode as a
related method worth watching or a possible later comparison.

## What each does

| | Theta (this repo) | WeightCode |
|---|---|---|
| Idea | Gradient-optimise latents of a weight autoencoder; decode to weights | A frozen LLM (Claude Code) writes a NumPy program that outputs weight deltas; no gradient training |
| Target models | Any tensors Theta covers; GLiNER2.5 works | Small networks with exported forward code: ResNet-18/20, small seq/transformer models (SCAN, BabyAI), ViT-lite, GCN |
| Inputs | Few labelled sentences, differentiable loss | Experience/selection/final splits, a rule or demos, and an editor LLM budget |
| Execution | PyTorch on an NVIDIA GPU | CPU, Linux x86-64, bubblewrap sandbox, Python 3.14, Claude Code for synthesis |
| Safety | Anchored weights equal pretrained at `Z = Z0` | Edit limits (5% of weights, bounded norm), final-split gating, `base-kept` fallback |
| Maturity | WIP PoC, whitepaper draft | Paper (arXiv 2611.25476), MIT, ~70 stars, reproducible demos |

## Fit against this project's goals

- **Model support.** The skill's application loop accepts an FP32 torchvision ResNet-18 `state_dict`
  and image data. Nothing in `weightcode/application/` handles pretrained text encoders, span/boundary
  heads or NER. GLiNER2.5 would need a new importer, NumPy forward code for the extractor, a new
  sandbox task and an NER check metric. That is a research project, not a configuration.
- **Scale.** WeightCode's results use networks of about 1M to 11M weights. GLiNER2.5 is far larger
  and the editor works in a NumPy-only sandbox with the network's forward code, which is impractical
  for a transformer encoder.
- **What this repo measures.** The PoC asks how well Theta's latent space represents GLiNER2.5 and
  how latent adaptation compares with Adam on weights, LoRA and full fine-tuning. WeightCode has
  no latent space, so it does not answer that question.
- **Cost model.** Theta costs GPU time (about 17x the head-only weight run). WeightCode trades
  that for LLM calls and a sandboxed session per task; reruns on other compatible networks are free.
- **Current results.** Theta on the head: 53.3 micro-F1 vs 53.7 for direct weights, LoRA 69.6,
  zero-shot 49.3. Theta is not winning on accuracy, but no WeightCode number exists for this task.

## Where WeightCode is attractive

- No gradient training, no GPU needed for edits.
- Programs are readable, reusable across independently trained networks, and gated against
  regressions on held-out data.
- Good fit for rule/demo-based installation into small classifiers.

## Suggested follow-ups (optional)

1. Cite WeightCode in related work of the whitepaper as a contrasting weight-space programming approach.
2. If a comparison is wanted, prototype on a *small* NER model (e.g. a BiLSTM/small transformer tagger)
   rather than GLiNER2.5, using WeightCode's seq/transformer exporters as a template.
3. Re-evaluate if WeightCode adds pretrained-transformer or NLP-extractor support.

Evidence: reviewed both READMEs and the WeightCode source layout (`weightcode/application`,
`weightcode/models`, `programs/`); no WeightCode code was run against GLiNER2.5.
