"""Seeded synthetic clinical-literature generator.

Produces a corpus of fake — but realistically structured — clinical study
abstracts. No real patient data, no real trials: every document is generated
from templates with a fixed random seed so the corpus is fully reproducible.

Run:  python -m clinical_rag.synth_data --n 40 --out data/corpus.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

INTERVENTIONS = [
    "platelet-rich plasma (PRP) injection",
    "autologous chondrocyte implantation",
    "hyaluronic acid supplementation",
    "mesenchymal stromal cell therapy",
    "low-intensity pulsed ultrasound",
    "collagen scaffold implantation",
    "corticosteroid injection",
    "physiotherapy-led exercise programme",
]

CONDITIONS = [
    "knee osteoarthritis",
    "rotator cuff tendinopathy",
    "lateral epicondylitis",
    "focal cartilage defects of the knee",
    "achilles tendinopathy",
    "degenerative disc disease",
]

DESIGNS = [
    "randomized controlled trial",
    "double-blind placebo-controlled trial",
    "prospective cohort study",
    "systematic review and meta-analysis",
    "retrospective case-control study",
]

OUTCOMES = [
    ("VAS pain score", "points", 0.8, 3.4),
    ("WOMAC index", "points", 4.0, 18.0),
    ("KOOS score", "points", 5.0, 22.0),
    ("range of motion", "degrees", 3.0, 14.0),
    ("return-to-sport time", "weeks", 1.5, 9.0),
]

ADVERSE = [
    "transient injection-site pain",
    "mild effusion resolving within 72 hours",
    "no serious adverse events",
    "self-limiting synovitis in a minority of participants",
]


@dataclass
class SyntheticStudy:
    doc_id: str
    title: str
    design: str
    condition: str
    intervention: str
    n_participants: int
    follow_up_months: int
    primary_outcome: str
    effect_summary: str
    adverse_events: str
    conclusion: str
    body: str


def _make_study(rng: random.Random, idx: int) -> SyntheticStudy:
    design = rng.choice(DESIGNS)
    condition = rng.choice(CONDITIONS)
    intervention = rng.choice(INTERVENTIONS)
    n = rng.randrange(40, 480, 4)
    follow_up = rng.choice([3, 6, 12, 24])
    outcome, unit, lo, hi = rng.choice(OUTCOMES)
    delta = round(rng.uniform(lo, hi), 1)
    p_value = round(rng.uniform(0.001, 0.2), 3)
    significant = p_value < 0.05
    adverse = rng.choice(ADVERSE)

    effect = (
        f"mean improvement of {delta} {unit} in {outcome} versus control "
        f"(p={p_value}{', statistically significant' if significant else ', not statistically significant'})"
    )
    conclusion = (
        f"{intervention.capitalize()} {'was associated with' if significant else 'did not demonstrate'} "
        f"{'clinically meaningful improvement' if significant else 'a significant benefit'} "
        f"in {condition} at {follow_up} months."
    )
    title = f"{intervention.capitalize()} for {condition}: a {design} (SYN-{idx:03d})"
    body = (
        f"Background: {condition.capitalize()} is a common musculoskeletal disorder. "
        f"This {design} evaluated {intervention} in adults with {condition}.\n\n"
        f"Methods: {n} participants were enrolled and followed for {follow_up} months. "
        f"The primary outcome was change in {outcome}. Secondary outcomes included "
        f"function, quality of life, and adverse events.\n\n"
        f"Results: The intervention group showed a {effect}. "
        f"Adverse events: {adverse}.\n\n"
        f"Conclusion: {conclusion}"
    )
    return SyntheticStudy(
        doc_id=f"SYN-{idx:03d}",
        title=title,
        design=design,
        condition=condition,
        intervention=intervention,
        n_participants=n,
        follow_up_months=follow_up,
        primary_outcome=outcome,
        effect_summary=effect,
        adverse_events=adverse,
        conclusion=conclusion,
        body=body,
    )


def generate_corpus(n_docs: int = 40, seed: int = 42) -> list[dict]:
    """Generate a reproducible corpus of synthetic study documents."""
    rng = random.Random(seed)
    return [asdict(_make_study(rng, i + 1)) for i in range(n_docs)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/corpus.jsonl"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    corpus = generate_corpus(args.n, args.seed)
    with args.out.open("w") as f:
        for doc in corpus:
            f.write(json.dumps(doc) + "\n")
    print(f"Wrote {len(corpus)} synthetic studies to {args.out}")


if __name__ == "__main__":
    main()
