"""Entity-level evaluation: micro and macro F1 over exact (start, end, label) matches."""

from __future__ import annotations

import collections
from dataclasses import dataclass

import torch

from .scenario import Example


@dataclass
class Scores:
    micro_f1: float
    macro_f1: float
    precision: float
    recall: float
    per_label: dict[str, float]
    n_gold: int
    n_pred: int

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def _f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


@torch.no_grad()
def evaluate(
    model,
    examples: list[Example],
    labels: list[str],
    threshold: float = 0.5,
    batch_size: int = 32,
) -> Scores:
    was_training = model.training
    model.eval()
    outputs = model.batch_extract_entities(
        [x.text for x in examples], labels, batch_size=batch_size,
        threshold=threshold, include_spans=True,
    )
    if was_training:
        model.train()
    tp, fp, fn = collections.Counter(), collections.Counter(), collections.Counter()
    n_pred = 0
    for example, output in zip(examples, outputs, strict=True):
        gold = {(e.start, e.end, e.label) for e in example.entities}
        pred = {
            (span["start"], span["end"], label)
            for label, spans in output["entities"].items()
            for span in spans
        }
        n_pred += len(pred)
        for _, _, label in pred & gold:
            tp[label] += 1
        for _, _, label in pred - gold:
            fp[label] += 1
        for _, _, label in gold - pred:
            fn[label] += 1
    p, r, micro = _f1(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    per_label = {label: _f1(tp[label], fp[label], fn[label])[2] for label in labels}
    present = [label for label in labels if tp[label] + fn[label] > 0]
    macro = sum(per_label[label] for label in present) / max(len(present), 1)
    return Scores(
        micro_f1=100 * micro, macro_f1=100 * macro, precision=100 * p, recall=100 * r,
        per_label={k: 100 * v for k, v in per_label.items()},
        n_gold=sum(len(x.entities) for x in examples), n_pred=n_pred,
    )
