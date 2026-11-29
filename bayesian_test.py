"""Bayesian A/B testing with Beta posteriors and Monte Carlo comparison."""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class ExperimentResult:
    control_rate: float
    variant_rate: float
    probability_variant_better: float
    variant_interval: tuple[float, float]


class BetaPosterior:
    """Beta posterior for a Bernoulli conversion rate with a Beta prior."""

    def __init__(self, successes: int, trials: int, prior_alpha: float = 1.0, prior_beta: float = 1.0) -> None:
        if trials < 0 or successes < 0 or successes > trials:
            raise ValueError("successes and trials must describe valid counts")
        if prior_alpha <= 0 or prior_beta <= 0:
            raise ValueError("prior parameters must be positive")
        self.alpha = prior_alpha + successes
        self.beta = prior_beta + trials - successes
        self.successes = successes
        self.trials = trials

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    def sample(self, rng: random.Random | None = None) -> float:
        return (rng or random.Random()).betavariate(self.alpha, self.beta)

    def credible_interval(self, level: float = 0.95, samples: int = 20000, seed: int = 7) -> tuple[float, float]:
        if not 0 < level < 1 or samples < 1:
            raise ValueError("level must be in (0, 1) and samples must be positive")
        rng = random.Random(seed)
        draws = sorted(self.sample(rng) for _ in range(samples))
        lower_index = int((1 - level) / 2 * samples)
        upper_index = min(samples - 1, int((1 + level) / 2 * samples))
        return draws[lower_index], draws[upper_index]


def probability_variant_better(
    control: BetaPosterior, variant: BetaPosterior, samples: int = 30000, seed: int = 7
) -> float:
    """Estimate P(variant rate > control rate) by posterior sampling."""
    if samples < 1:
        raise ValueError("samples must be positive")
    rng = random.Random(seed)
    wins = sum(variant.sample(rng) > control.sample(rng) for _ in range(samples))
    return wins / samples


def analyze(
    control_successes: int, control_trials: int, variant_successes: int, variant_trials: int,
    prior_alpha: float = 1.0, prior_beta: float = 1.0, samples: int = 30000, seed: int = 7,
) -> ExperimentResult:
    control = BetaPosterior(control_successes, control_trials, prior_alpha, prior_beta)
    variant = BetaPosterior(variant_successes, variant_trials, prior_alpha, prior_beta)
    return ExperimentResult(
        control_rate=control.mean,
        variant_rate=variant.mean,
        probability_variant_better=probability_variant_better(control, variant, samples, seed),
        variant_interval=variant.credible_interval(seed=seed),
    )


def load_experiment(path: str | Path) -> tuple[int, int, int, int]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"group", "successes", "trials"}.issubset(rows[0]):
        raise ValueError("CSV must contain group, successes, and trials columns")
    values = {}
    for row in rows:
        try:
            values[row["group"]] = (int(row["successes"]), int(row["trials"]))
        except (TypeError, ValueError) as exc:
            raise ValueError("successes and trials must be integers") from exc
    if "control" not in values or "variant" not in values:
        raise ValueError("CSV must contain control and variant groups")
    return (*values["control"], *values["variant"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV experiment summary")
    parser.add_argument("--samples", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    counts = load_experiment(args.input)
    result = analyze(*counts, samples=args.samples, seed=args.seed)
    print(f"Control posterior mean: {result.control_rate:.4f}")
    print(f"Variant posterior mean: {result.variant_rate:.4f}")
    print(f"P(variant > control): {result.probability_variant_better:.4f}")
    print(f"Variant 95% credible interval: [{result.variant_interval[0]:.4f}, {result.variant_interval[1]:.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
