import json

import constants
from pipeline import report
from src import calibration, checkpoint, data, plots, selective, shifts, training


def score(logits, labels, temperature, threshold):
    raw = calibration.softmax(logits)
    scaled = calibration.softmax(logits, temperature)
    correct = raw.argmax(axis=1) == labels
    uncertainty = selective.uncertainty_of(scaled)
    coverage, risk = selective.risk_coverage_curve(uncertainty, correct)

    row = {
        "accuracy": float(correct.mean()),
        "aurc": selective.aurc(uncertainty, correct),
        "confidence_softmax": float(raw.max(axis=1).mean()),
        "confidence_temperature": float(scaled.max(axis=1).mean()),
        "nll_softmax": calibration.negative_log_likelihood(raw, labels),
        "nll_temperature": calibration.negative_log_likelihood(scaled, labels),
        "ece_softmax": calibration.expected_calibration_error(raw, labels, constants.ECE_BINS),
        "ece_temperature": calibration.expected_calibration_error(
            scaled,
            labels,
            constants.ECE_BINS,
        ),
        "accuracy_at_80": selective.accuracy_at_coverage(risk, 0.8),
        "deferred": float((uncertainty > threshold).mean()),
    }

    return row, selective.downsample_curve(coverage, risk)


def main():
    constants.ensure_dirs()
    device = training.get_device()
    model, _ = checkpoint.load_model()

    val_images, val_labels = data.load_images("val")
    val_logits = training.predict_logits(model, val_images, device)
    temperature = calibration.fit_temperature(val_logits, val_labels)
    val_uncertainty = selective.uncertainty_of(calibration.softmax(val_logits, temperature))
    threshold = selective.threshold_for_defer_rate(val_uncertainty, constants.DEFER_RATE)

    images, labels = data.load_images("test")
    clean_logits = training.predict_logits(model, images, device)
    clean = score(clean_logits, labels, temperature, threshold)
    results = {
        "threshold": threshold,
        "temperature": temperature,
        "profile": constants.PROFILE,
        "defer_rate": constants.DEFER_RATE,
        "rows": {},
        "curves": {},
    }

    for shift, parameters in constants.SHIFTS.items():
        scored = [clean]

        for severity in range(1, constants.MAX_SEVERITY + 1):
            shifted = shifts.apply(images, shift, severity)
            logits = training.predict_logits(model, shifted, device)
            scored.append(score(logits, labels, temperature, threshold))
            print(f"{shift.title} {severity}: accuracy {scored[-1][0]['accuracy']:.3f}")

        results["curves"][shift] = [curve for _, curve in scored]
        results["rows"][shift] = [
            {"severity": severity, "parameter": parameter, **row}
            for severity, (parameter, (row, _)) in enumerate(zip((0, *parameters), scored))
        ]

    table = report.shift_table(results)
    (constants.RESULTS_DIR / "shift_results.json").write_text(json.dumps(results))
    (constants.RESULTS_DIR / "shift_table.md").write_text(table)
    plots.ece_vs_shift(results, constants.FIGURES_DIR / "ece_vs_shift.png")
    plots.risk_coverage_shift(results, constants.FIGURES_DIR / "risk_coverage_shift.png")
    print(table)


if __name__ == "__main__":
    main()
