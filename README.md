# Bayesian A/B Testing

A dependency-free data-science mini-project for comparing conversion rates with Bayesian Beta posteriors. It estimates each group’s posterior mean, the probability that the variant is better, and a credible interval for the variant rate.

## Overview

A/B experiments are often analyzed with a binary outcome such as conversion or click. Bayesian inference represents uncertainty directly and answers a practical question: given the observed data and prior assumptions, how probable is it that the variant’s true rate exceeds the control’s?

## Problem statement

Analyze two Bernoulli experiment groups without relying on a single point estimate, quantify uncertainty in the conversion rate, and avoid declaring a winner when evidence is weak.

## Features

- Beta-Binomial conjugate posterior updates.
- Posterior means for control and variant conversion rates.
- Monte Carlo probability that the variant beats control.
- Reproducible 95% credible intervals.
- Configurable prior, sample count, and random seed through the API.
- CSV loader and command-line interface.
- Unit tests for inference, uncertainty, comparison, loading, and validation.

## Technology stack

- Python 3.10+
- Bayesian inference and data science
- Beta distributions and Bernoulli likelihoods
- Monte Carlo posterior sampling
- Python `random`, `csv`, `dataclasses`, and `argparse`
- Standard library only

## Installation

```bash
git clone https://github.com/mohan843/bayesian-ab-testing.git
cd bayesian-ab-testing
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

No third-party dependencies are required.

## Input format

The CSV must contain one row for each group with `group`, `successes`, and `trials` columns:

```csv
group,successes,trials
control,820,10000
variant,910,10000
```

## Execution

```bash
python bayesian_test.py data/experiment.csv --samples 30000 --seed 7
```

Use the Python API:

```python
from bayesian_test import analyze

result = analyze(820, 10000, 910, 10000, samples=30000, seed=7)
print(result.probability_variant_better)
```

## Sample output

```text
Control posterior mean: 0.0821
Variant posterior mean: 0.0911
P(variant > control): 0.9871
Variant 95% credible interval: [0.0855, 0.0967]
```

Monte Carlo estimates vary slightly with the sample count and seed.

## Testing

```bash
python -m unittest discover -s tests -v
```

## Interpretation

The probability of superiority is not the probability that the observed result was caused by the variant; it is a posterior comparison under the chosen model and prior. Credible intervals describe posterior uncertainty, not a long-run guarantee. Practical impact, experiment duration, guardrail metrics, and multiple-testing context should also inform decisions.

## Limitations and responsible use

This project assumes independent Bernoulli outcomes, a common prior by default, and no sequential-peeking correction or covariate adjustment. Do not stop experiments solely because a probability crosses an arbitrary threshold. Protect user privacy, pre-register metrics where possible, and check for sample-ratio mismatch and subgroup harm.

## Future improvements

- Add hierarchical Bayesian models for multiple segments.
- Support continuous outcomes and Bayesian regression.
- Add sequential decision policies and expected loss.
- Include posterior visualizations and prior-sensitivity analysis.
- Add experiment guardrails and multiple-variant corrections.
