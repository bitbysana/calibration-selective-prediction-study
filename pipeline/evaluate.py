import json
import numpy as np

import constants
from pipeline import report
from shared.enums import Method
from src import calibration, checkpoint, data, plots, selective, training


def score(probs, labels):
    correct = probs.argmax(axis=1) == labels

    return {
        "error": float(1 - correct.mean()),
        "confidence": float(probs.max(axis=1).mean()),
        "nll": calibration.negative_log_likelihood(probs, labels),
        "ece": calibration.expected_calibration_error(probs, labels, constants.ECE_BINS),
        "aurc": selective.aurc(selective.uncertainty_of(probs), correct),
        "reliability": calibration.reliability_bins(probs, labels, constants.ECE_BINS),
    }


def temperature_sweep(logits, labels, fitted):
    low, high = constants.TEMPERATURE_RANGE
    steps = round((high - low) / constants.TEMPERATURE_STEP) + 1
    temperatures = np.linspace(low, high, steps)
    points = []

    for temperature in sorted((*temperatures, fitted)):
        scores = score(calibration.softmax(logits, temperature), labels)
        bins = scores["reliability"]
        points.append(
            {
                "ece": round(scores["ece"], 4),
                "temperature": round(float(temperature), 2),
                "confidence": round(scores["confidence"], 4),
                "bins": {
                    "count": bins["count"],
                    "accuracy": np.round(bins["accuracy"], 4).tolist(),
                    "confidence": np.round(bins["confidence"], 4).tolist(),
                },
            }
        )

    return points


def main():
    constants.ensure_dirs()
    device = training.get_device()
    model, weights = checkpoint.load_model()

    val_images, val_labels = data.load_images("val")
    test_images, test_labels = data.load_images("test")
    val_logits = training.predict_logits(model, val_images, device)
    test_logits = training.predict_logits(model, test_images, device)
    temperature = calibration.fit_temperature(val_logits, val_labels)

    results = {
        "paper": constants.PAPER,
        "temperature": temperature,
        "profile": constants.PROFILE,
        "epochs": weights["epoch"],
        "model": f"ResNet-{weights['depth']}",
        "val_images": len(val_labels),
        "test_images": len(test_labels),
        "methods": {
            Method.SOFTMAX: score(calibration.softmax(test_logits), test_labels),
            Method.TEMPERATURE: score(calibration.softmax(test_logits, temperature), test_labels),
        },
        "sweep": temperature_sweep(test_logits, test_labels, temperature),
    }

    table = report.reproduction_table(results)
    (constants.RESULTS_DIR / "reproduction.json").write_text(json.dumps(results))
    (constants.RESULTS_DIR / "reproduction_table.md").write_text(table)
    plots.reliability_diagrams(results, constants.FIGURES_DIR / "reliability_diagram.png")
    plots.paper_vs_ours(results, constants.FIGURES_DIR / "paper_vs_ours.png")
    print(table)


if __name__ == "__main__":
    main()
