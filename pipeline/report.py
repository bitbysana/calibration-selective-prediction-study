from shared.enums import Method, Shift


def percent(value):
    return f"{value * 100:.2f}"


def markdown_table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]

    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines) + "\n"


def comparison_rows(results):
    paper = results["paper"]
    raw = results["methods"][Method.SOFTMAX]
    scaled = results["methods"][Method.TEMPERATURE]

    return [
        {"name": "Test error (%)", "paper": paper["error"], "ours": raw["error"]},
        {"name": "ECE, uncalibrated (%)", "paper": paper["ece_softmax"], "ours": raw["ece"]},
        {
            "name": "ECE, temperature scaling (%)",
            "paper": paper["ece_temperature"],
            "ours": scaled["ece"],
        },
        {"name": "NLL, uncalibrated", "paper": paper["nll_softmax"], "ours": raw["nll"]},
        {
            "name": "NLL, temperature scaling",
            "paper": paper["nll_temperature"],
            "ours": scaled["nll"],
        },
    ]


def reproduction_table(results):
    rows = []

    for row in comparison_rows(results):
        display = percent if row["name"].endswith("(%)") else "{:.4f}".format
        rows.append([row["name"], display(row["paper"]), display(row["ours"])])

    rows.append(["Temperature", "not reported", f"{results['temperature']:.3f}"])
    ours = f"This study ({results['model']}, {results['epochs']} epochs)"

    return markdown_table(["Metric", f"Paper ({results['paper']['model']})", ours], rows)


def shift_table(results):
    headers = [
        "Shift",
        "Severity",
        "Accuracy %",
        "ECE, uncalibrated %",
        "ECE, scaled %",
        "Confidence, scaled %",
        "AURC %",
        "Accuracy at 80% coverage",
        "Deferred %",
    ]
    rows = [
        [
            Shift(shift).title if row["severity"] else "None",
            row["severity"],
            percent(row["accuracy"]),
            percent(row["ece_softmax"]),
            percent(row["ece_temperature"]),
            percent(row["confidence_temperature"]),
            percent(row["aurc"]),
            percent(row["accuracy_at_80"]),
            percent(row["deferred"]),
        ]
        for position, (shift, shift_rows) in enumerate(results["rows"].items())
        for row in shift_rows
        if row["severity"] or position == 0
    ]

    return markdown_table(headers, rows)
