import numpy as np


def uncertainty_of(probs):
    return 1 - probs.max(axis=1)


def risk_coverage_curve(uncertainty, correct):
    order = np.argsort(uncertainty, kind="stable")
    hits = np.asarray(correct, dtype=float)[order]
    answered = np.arange(1, len(hits) + 1)

    return answered / len(hits), 1.0 - np.cumsum(hits) / answered


def aurc(uncertainty, correct):
    _, risk = risk_coverage_curve(uncertainty, correct)

    return float(risk.mean())


def accuracy_at_coverage(risk, coverage):
    return float(1 - risk[int(coverage * len(risk)) - 1])


def downsample_curve(coverage, risk, points=100):
    index = np.unique(np.linspace(0, len(coverage) - 1, points).round().astype(int))

    return {
        "coverage": coverage[index].round(4).tolist(),
        "risk": risk[index].round(4).tolist(),
    }


def threshold_for_defer_rate(uncertainty, defer_rate):
    return float(np.quantile(uncertainty, 1.0 - defer_rate))
