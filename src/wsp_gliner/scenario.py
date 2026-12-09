"""Scenarios: what a user wants a GLiNER2.5 extractor to do, and the data that shows it.

A scenario is a YAML file with a name, a free-text description, a label map and a data
source. The label map translates the dataset's tag names into the natural-language entity
types that go into the GLiNER2.5 schema, so the same data can be tried with different
wordings. Every split becomes a list of records in the ``gliner2`` training format with
explicit character spans:

    {"input": "...", "output": {"entities": {"algorithm": [{"text": ..., "start": .., "end": ..}], ...}}}

Every label appears in every record, with an empty list when absent, so the model also
learns from negatives.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# CrossNER's global tag set (DFKI-SLT/cross_ner, all domains share one ClassLabel).
CROSSNER_TYPES = [
    "academicjournal", "album", "algorithm", "astronomicalobject", "award", "band", "book",
    "chemicalcompound", "chemicalelement", "conference", "country", "discipline", "election",
    "enzyme", "event", "field", "literarygenre", "location", "magazine", "metrics", "misc",
    "musicalartist", "musicalinstrument", "musicgenre", "organisation", "person", "poem",
    "politicalparty", "politician", "product", "programlang", "protein", "researcher",
    "scientist", "song", "task", "theory", "university", "writer",
]
CROSSNER_TAGS = ["O"] + [f"{p}-{t}" for t in CROSSNER_TYPES for p in ("B", "I")]


@dataclass(frozen=True)
class Entity:
    start: int  # character offset, inclusive
    end: int  # character offset, exclusive
    label: str  # natural-language label
    text: str


@dataclass
class Example:
    text: str
    entities: list[Entity]

    def to_record(self, labels: list[str]) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = {label: [] for label in labels}
        for e in self.entities:
            grouped[e.label].append({"text": e.text, "start": e.start, "end": e.end})
        return {"input": self.text, "output": {"entities": grouped}}


@dataclass
class Scenario:
    name: str
    description: str
    label_map: dict[str, str]  # dataset tag -> schema label
    source: dict[str, Any]
    label_descriptions: dict[str, str] = field(default_factory=dict)

    @property
    def labels(self) -> list[str]:
        return list(dict.fromkeys(self.label_map.values()))

    @classmethod
    def load(cls, path: str | Path) -> "Scenario":
        spec = yaml.safe_load(Path(path).read_text())
        return cls(
            name=spec["name"],
            description=" ".join(spec["description"].split()),
            label_map=spec["labels"],
            source=spec["source"],
            label_descriptions=spec.get("label_descriptions", {}),
        )

    def split(self, name: str) -> list[Example]:
        kind = self.source["kind"]
        if kind == "crossner":
            return _load_crossner(Path(self.source["path"]) / f"{name}.parquet", self.label_map)
        if kind == "jsonl":
            return _load_jsonl(Path(self.source["path"]) / f"{name}.jsonl", self.label_map)
        raise ValueError(f"Unknown scenario source kind {kind!r}")

    def few_shot(self, n: int | None, seed: int) -> list[Example]:
        """The first ``n`` training examples after a seeded shuffle (all if ``n`` is None)."""
        train = self.split("train")
        if n is None or n >= len(train):
            return train
        rng = random.Random(seed)
        order = list(range(len(train)))
        rng.shuffle(order)
        return [train[i] for i in sorted(order[:n])]


def _load_crossner(path: Path, label_map: dict[str, str]) -> list[Example]:
    import pandas as pd

    examples = []
    for row in pd.read_parquet(path).itertuples():
        tokens = [str(t) for t in row.tokens]
        tags = [CROSSNER_TAGS[int(i)] for i in row.ner_tags]
        offsets, pos = [], 0
        for tok in tokens:
            offsets.append((pos, pos + len(tok)))
            pos += len(tok) + 1
        text = " ".join(tokens)
        entities, current = [], None
        for i, tag in enumerate(tags + ["O"]):
            continues = current is not None and tag == f"I-{current[1]}"
            if current is not None and not continues:
                start, end = offsets[current[0]][0], offsets[i - 1][1]
                if current[1] in label_map:
                    entities.append(Entity(start, end, label_map[current[1]], text[start:end]))
                current = None
            if tag.startswith("B-") or (tag.startswith("I-") and current is None):
                current = (i, tag[2:])
        examples.append(Example(text, entities))
    return examples


def _load_jsonl(path: Path, label_map: dict[str, str]) -> list[Example]:
    examples = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        entities = [
            Entity(e["start"], e["end"], label_map[e["label"]], row["text"][e["start"] : e["end"]])
            for e in row["entities"]
            if e["label"] in label_map
        ]
        examples.append(Example(row["text"], entities))
    return examples
