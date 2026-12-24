import matplotlib
import numpy as np
import matplotlib.pyplot as plt

from shared.enums import Method, Shift

matplotlib.use("Agg")

INK = "#1a1c1e"
MUTED = "#63686e"
GRID = "#e6e8ea"
AXIS = "#c3c7cb"
COLORS = {
    Method.SOFTMAX: "#257de0",
    Method.TEMPERATURE: "#e0632a",
}
SEVERITIES = ("#1a1c1e", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0e3d7e")

plt.rcParams.update(
    {
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "font.family": "sans-serif",
        "grid.color": GRID,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def save(figure, path):
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def draw_reliability(axis, bins, color):
    lower = np.array(bins["lower"])
    width = np.array(bins["upper"]) - lower
    accuracy = np.array(bins["accuracy"])
    confidence = np.array(bins["confidence"])
    used = np.array(bins["count"]) > 0

    axis.bar(
        lower[used],
        confidence[used] - accuracy[used],
        width[used],
        accuracy[used],
        align="edge",
        color=color,
        alpha=0.22,
        edgecolor="white",
        label="Gap to confidence",
    )
    axis.bar(
        lower[used],
        accuracy[used],
        width[used],
        align="edge",
        color=color,
        edgecolor="white",
        label="Accuracy",
    )
    axis.plot([0, 1], [0, 1], "--", color=MUTED, linewidth=1.2, label="Perfect calibration")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence")


def reliability_diagrams(results, path):
    methods = results["methods"]
    figure, axes = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 4.2), sharey=True)

    for axis, (method, scores) in zip(axes, methods.items()):
        draw_reliability(axis, scores["reliability"], COLORS[method])
        axis.set_title(f"{method.title}\nECE = {scores['ece'] * 100:.2f}%")

    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="upper left")
    save(figure, path)


def paper_vs_ours(results, path):
    paper = results["paper"]
    figure, axis = plt.subplots(figsize=(6.0, 4.0))

    for offset, method in ((-0.18, Method.SOFTMAX), (0.18, Method.TEMPERATURE)):
        values = np.array([paper[f"ece_{method}"], results["methods"][method]["ece"]]) * 100
        bars = axis.bar(
            np.arange(2) + offset,
            values,
            0.34,
            color=COLORS[method],
            label=method.title,
        )
        axis.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9, color=INK)

    axis.margins(y=0.2)
    axis.set_xticks(range(2), [f"Paper, {paper['model']}", f"This study, {results['model']}"])
    axis.set(ylabel="ECE on the CIFAR-10 test set (%)", title="Calibration error, paper and here")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    save(figure, path)


def ece_vs_shift(results, path):
    columns = len(results["rows"])
    figure, axes = plt.subplots(2, columns, figsize=(11, 7.6), sharex=True, sharey="row")

    for column, (shift, rows) in enumerate(results["rows"].items()):
        severity = [row["severity"] for row in rows]
        accuracy = [row["accuracy"] * 100 for row in rows]

        for method in Method:
            ece = [row[f"ece_{method}"] * 100 for row in rows]
            confidence = [row[f"confidence_{method}"] * 100 for row in rows]
            style = {"marker": "o", "color": COLORS[method], "label": method.title}
            axes[0, column].plot(severity, ece, **style)
            axes[1, column].plot(severity, confidence, **style)

        axes[1, column].plot(severity, accuracy, marker="s", color=MUTED, label="Accuracy")
        axes[0, column].set_title(f"{Shift(shift).title}: calibration error")
        axes[1, column].set_title(f"{Shift(shift).title}: accuracy and confidence")
        axes[1, column].set_xlabel("Severity")

    axes[0, 0].set(ylabel="ECE (%)", ylim=(0, None))
    axes[1, 0].set_ylabel("%")

    for axis in axes[:, 0]:
        axis.legend()

    figure.tight_layout()
    save(figure, path)


def risk_coverage_shift(results, path):
    figure, axes = plt.subplots(1, len(results["curves"]), figsize=(11, 4.4), sharey=True)

    for axis, (shift, curves) in zip(axes, results["curves"].items()):
        for severity, (curve, color) in enumerate(zip(curves, SEVERITIES)):
            coverage = np.array(curve["coverage"]) * 100
            risk = np.array(curve["risk"]) * 100
            axis.plot(coverage, risk, color=color, label=f"Severity {severity}")

        axis.set(xlim=(0, 100), xlabel="Images the model answers (%)", title=Shift(shift).title)

    axes[0].set(ylim=(0, None), ylabel="Error rate on answered images (%)")
    axes[0].legend(loc="upper left")
    save(figure, path)
