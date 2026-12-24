from shared.enums import Method, Shift


def comparison(results):
    paper = results["paper"]
    raw = results["methods"][Method.SOFTMAX]
    scaled = results["methods"][Method.TEMPERATURE]

    return {
        "error": {"paper": paper["error"], "ours": raw["error"]},
        "rows": [
            {
                "method": method,
                "title": Method(method).title,
                "ece": {"paper": paper[f"ece_{method}"], "ours": scores["ece"]},
                "nll": {"paper": paper[f"nll_{method}"], "ours": scores["nll"]},
            }
            for method, scores in results["methods"].items()
        ],
        "reduction": {
            "ours": raw["ece"] / scaled["ece"],
            "paper": paper["ece_softmax"] / paper["ece_temperature"],
        },
    }


def dial_data(results):
    bins = results["methods"][Method.SOFTMAX]["reliability"]

    return {
        "sweep": results["sweep"],
        "best": results["temperature"],
        "edges": {"lower": bins["lower"], "upper": bins["upper"]},
        "accuracy": 1 - results["methods"][Method.SOFTMAX]["error"],
    }


def shift_summaries(results):
    return [
        {
            "key": shift,
            "title": Shift(shift).title,
            "clean": rows[0],
            "worst": rows[-1],
            "worst_error": 1 - rows[-1]["accuracy"],
            "clean_error": 1 - rows[0]["accuracy"],
        }
        for shift, rows in results["rows"].items()
    ]


def shift_tables(results):
    return [
        {"title": Shift(shift).title, "rows": rows} for shift, rows in results["rows"].items()
    ]
