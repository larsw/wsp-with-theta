"""One training loop for every way of adapting a GLiNER2.5 extractor to a scenario.

Methods
-------
``weights``  Adam on a selected set of tensors (the "scope"), the rest frozen.
``latent``   Adam on Theta latents of the same scope; weights are w0 + dec(z) - dec(z0).
``lora``     PEFT LoRA through gliner2's ``apply_lora`` (encoder and all task heads).
``full``     Every parameter, with gliner2's split learning rates (encoder vs heads).

All methods see the same batches in the same order, use the same boundary-head schedules
as ``gliner2``'s ExtractorTrainer (gold injection, consistency warm-up, soft-IoU anneal),
the same mixed precision for the extractor and the same evaluation.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch.func import functional_call

from .evaluation import evaluate
from .scenario import Example

SCOPES = {
    # The boundary (span) head: everything NER needs on top of the encoder.
    "head": lambda n: n.startswith("boundary_head."),
    # Head plus the top encoder layer.
    "head+top1": lambda n: n.startswith("boundary_head.") or ".layer.11." in n,
    # Head plus the top two encoder layers.
    "head+top2": lambda n: n.startswith("boundary_head.") or ".layer.10." in n or ".layer.11." in n,
}


@dataclass
class RunConfig:
    method: str  # weights | latent | lora | full | zeroshot
    scope: str = "head"
    model_id: str = "fastino/gliner2.5-base-v1"
    theta_id: str = "weightspacelabs/theta-200M"
    n_train: int | None = None
    seed: int = 0
    steps: int = 300
    batch_size: int = 8
    lr: float = 5e-4
    encoder_lr: float = 1e-5  # full fine-tuning only
    lora_r: int = 8
    lora_alpha: float = 16.0
    eval_every: int = 25
    max_grad_norm: float = 1.0
    threshold: float = 0.5
    theta_precision: str = "fp32"  # fp32 | tf32 | bf16 for Theta's decoder
    chunk_windows: int = 8
    tag: str = ""

    @property
    def run_id(self) -> str:
        n = "all" if self.n_train is None else str(self.n_train)
        theta = self.theta_id.split("-")[-1] if self.method == "latent" else ""
        if self.method == "latent" and self.theta_precision != "fp32":
            theta += self.theta_precision
        parts = [self.model_id.split("/")[-1], self.method, self.scope if self.method in ("weights", "latent") else "",
                 theta, f"n{n}", f"lr{self.lr:g}", f"s{self.seed}", self.tag]
        return "_".join(p for p in parts if p)


@dataclass
class RunResult:
    config: dict
    trainable: int  # number of optimised values (weights, latents or LoRA parameters)
    selected_weights: int  # weights the method can change
    curve: list[dict] = field(default_factory=list)  # step, loss, val micro/macro
    best_step: int = 0
    best_val: dict = field(default_factory=dict)
    test_at_best: dict = field(default_factory=dict)
    test_final: dict = field(default_factory=dict)
    seconds: float = 0.0
    peak_gpu_gb: float = 0.0
    latent_stats: dict | None = None


def _seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _batches(records: list[dict], batch_size: int, seed: int):
    """Endless seeded epochs over the records (the last partial batch of an epoch is kept)."""
    rng = random.Random(seed)
    while True:
        order = list(range(len(records)))
        rng.shuffle(order)
        for i in range(0, len(order), batch_size):
            yield [(records[j]["input"], records[j]["output"]) for j in order[i : i + batch_size]]


def _schedules(model, step: int, total: int) -> None:
    """The boundary-head schedules of gliner2's ExtractorTrainer (defaults of TrainingConfig)."""
    from gliner2.training.trainer import ExtractorTrainer

    head = model.boundary_head
    progress = step / max(total, 1)
    head.set_gold_injection_prob(ExtractorTrainer._gold_injection_probability(progress, 1.0, 0.25, 0.15))
    warmup = getattr(head.settings, "consistency_warmup_steps", 0)
    head.set_consistency_scale(1.0 if warmup <= 0 else min(step / warmup, 1.0))
    head.set_soft_iou_scale(
        ExtractorTrainer._soft_iou_anneal_scale(step, getattr(head.settings, "soft_iou_anneal_steps", 0))
    )


def active_tensors(model, collator, records: list[dict], predicate) -> list[str]:
    """Tensors in the scope that receive a gradient from the training loss on a probe batch.

    Theta decodes a whole window jointly, so moving the latents of one tensor also moves its
    neighbours. Tensors the loss never touches (for NER: the per-query pair scorer, unused
    when the candidate pool is shared) are kept out of the latent space so they stay at w0.
    """
    names = [n for n, _ in model.named_parameters() if predicate(n)]
    params = dict(model.named_parameters())
    probe = {n: params[n].detach().clone().requires_grad_() for n in names}
    model.train()
    batch = collator([(r["input"], r["output"]) for r in records[:16]])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = functional_call(model, probe, (batch,), strict=False)["total_loss"]
    loss.backward()
    return [n for n in names if probe[n].grad is not None and probe[n].grad.abs().sum() > 0]


def run(
    cfg: RunConfig,
    train: list[Example],
    val: list[Example],
    test: list[Example],
    labels: list[str],
    out_dir: Path | None = None,
    pipeline=None,
    log=print,
) -> RunResult:
    from gliner2 import AutoExtractor
    from gliner2.training.trainer import ExtractorCollator

    _seed_all(cfg.seed)
    torch.cuda.reset_peak_memory_stats()
    model = AutoExtractor.from_pretrained(cfg.model_id, map_location="cuda")
    records = [x.to_record(labels) for x in train]
    max_gold = model.config.boundary_head.get("max_gold_per_query", 32)
    collator = ExtractorCollator(model.processor, is_training=True, architecture="boundary",
                                 max_gold_per_query=max_gold)

    def eval_all(split):
        return evaluate(model, split, labels, threshold=cfg.threshold).as_dict()

    t0 = time.time()
    latent = None
    if cfg.method == "zeroshot":
        res = RunResult(config=asdict(cfg), trainable=0, selected_weights=0)
        res.best_val = eval_all(val)
        res.test_at_best = res.test_final = eval_all(test)
        res.seconds = time.time() - t0
        return _save(res, cfg, out_dir)

    model.requires_grad_(False)
    if cfg.method in ("weights", "latent"):
        names = active_tensors(model, collator, records, SCOPES[cfg.scope])
        params = dict(model.named_parameters())
        selected = sum(params[n].numel() for n in names)
        if cfg.method == "weights":
            for n in names:
                params[n].requires_grad_(True)
            leaves = [params[n] for n in names]
            trainable = selected
        else:
            from .latent import ThetaLatentSpace

            latent = ThetaLatentSpace(pipeline, {n: params[n] for n in names},
                                      chunk_windows=cfg.chunk_windows, precision=cfg.theta_precision)
            z = latent.z0.clone().requires_grad_()
            leaves = [z]
            trainable = z.numel()
            log(f"  latent space: {latent.stats}")
        optimizer = torch.optim.AdamW(leaves, lr=cfg.lr, weight_decay=0.0)
    elif cfg.method == "lora":
        model.apply_lora(r=cfg.lora_r, alpha=cfg.lora_alpha, targets=["encoder", "all_task_heads"])
        leaves = [p for p in model.parameters() if p.requires_grad]
        trainable = sum(p.numel() for p in leaves)
        selected = sum(p.numel() for n, p in model.named_parameters()
                       if "lora_" not in n and ("encoder" in n or "head" in n))
        optimizer = torch.optim.AdamW(leaves, lr=cfg.lr, weight_decay=0.01)
    elif cfg.method == "full":
        model.requires_grad_(True)
        enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
        rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
        leaves = enc + rest
        trainable = selected = sum(p.numel() for p in leaves)
        optimizer = torch.optim.AdamW([{"params": enc, "lr": cfg.encoder_lr}, {"params": rest, "lr": cfg.lr}],
                                      weight_decay=0.01)
    else:
        raise ValueError(cfg.method)

    res = RunResult(config=asdict(cfg), trainable=trainable, selected_weights=selected,
                    latent_stats=asdict(latent.stats) if latent else None)
    warmup = max(1, int(0.1 * cfg.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (cfg.steps - s) / max(cfg.steps - warmup, 1))))
    params = dict(model.named_parameters())

    def sync_latent_weights():
        """Write w(z) into the model so inference (and evaluation) sees it."""
        with torch.no_grad():
            for n, w in latent.weights(z).items():
                params[n].copy_(w)

    best, best_state = -1.0, None
    batches = _batches(records, cfg.batch_size, cfg.seed)
    losses = []
    for step in range(1, cfg.steps + 1):
        model.train()
        _schedules(model, step, cfg.steps)
        batch = collator(next(batches))
        optimizer.zero_grad(set_to_none=True)
        if latent is None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(batch)["total_loss"]
            loss.backward()
        else:
            w = {n: t.requires_grad_() for n, t in latent.weights(z).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = functional_call(model, w, (batch,), strict=False)["total_loss"]
            loss.backward()
            latent.backward(z, {n: t.grad for n, t in w.items()})
        if not torch.isfinite(loss):
            log(f"  step {step}: non-finite loss, skipped")
            continue
        torch.nn.utils.clip_grad_norm_(leaves, cfg.max_grad_norm)
        optimizer.step()
        sched.step()
        losses.append(loss.item())

        if step % cfg.eval_every == 0 or step == cfg.steps:
            if latent is not None:
                sync_latent_weights()
            v = eval_all(val)
            point = {"step": step, "loss": sum(losses) / len(losses), "val_micro": v["micro_f1"],
                     "val_macro": v["macro_f1"], "seconds": time.time() - t0}
            losses = []
            res.curve.append(point)
            log(f"  step {step:4d} loss {point['loss']:8.3f} val micro {v['micro_f1']:.2f} macro {v['macro_f1']:.2f}")
            if v["micro_f1"] > best:
                best, res.best_step, res.best_val = v["micro_f1"], step, v
                best_state = {n: p.detach().clone() for n, p in model.named_parameters()
                              if p.requires_grad or (latent is not None and n in latent.names)}
    res.seconds = time.time() - t0
    res.peak_gpu_gb = torch.cuda.max_memory_allocated() / 1e9
    res.test_final = eval_all(test)
    if best_state is not None:
        with torch.no_grad():
            for n, p in best_state.items():
                params[n].copy_(p)
    res.test_at_best = eval_all(test)
    log(f"  test@best(step {res.best_step}) micro {res.test_at_best['micro_f1']:.2f} "
        f"macro {res.test_at_best['macro_f1']:.2f} | final micro {res.test_final['micro_f1']:.2f} "
        f"| {res.seconds:.0f}s peak {res.peak_gpu_gb:.1f} GB")
    if latent is not None and out_dir is not None:
        # Keep the latents: the adapted scope is fully described by (Theta, z, w0 anchor).
        torch.save({"z": z.detach().cpu(), "names": latent.names}, Path(out_dir) / f"{cfg.run_id}.latents.pt")
    return _save(res, cfg, out_dir)


def _save(res: RunResult, cfg: RunConfig, out_dir: Path | None) -> RunResult:
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{cfg.run_id}.json").write_text(json.dumps(asdict(res), indent=1))
    return res
