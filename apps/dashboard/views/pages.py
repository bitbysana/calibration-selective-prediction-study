from django.shortcuts import render

import constants
from shared.enums import Shift

from ..services import (
    dial_data,
    lab_ready,
    comparison,
    read_result,
    shift_tables,
    pipeline_steps,
    shift_summaries,
)


def overview(request):
    results = read_result("reproduction.json")
    shifted = read_result("shift_results.json")
    context = {
        "results": results,
        "steps": pipeline_steps(),
        "dial": dial_data(results) if results else None,
        "comparison": comparison(results) if results else None,
        "summaries": shift_summaries(shifted) if shifted else None,
    }

    return render(request, "dashboard/overview.html", context)


def paper(request):
    results = read_result("reproduction.json")
    context = {
        "results": results,
        "comparison": comparison(results) if results else None,
        "charts": {"methods": results["methods"]} if results else None,
    }

    return render(request, "dashboard/paper.html", context)


def shift(request):
    results = read_result("shift_results.json")
    context = {
        "results": results,
        "tables": shift_tables(results) if results else None,
        "summaries": shift_summaries(results) if results else None,
        "charts": {"rows": results["rows"], "curves": results["curves"]} if results else None,
    }

    return render(request, "dashboard/shift.html", context)


def lab(request):
    rule = read_result("shift_results.json")
    context = {
        "ready": lab_ready(),
        "limit": 1 - rule["threshold"] if rule else None,
        "shifts": [{"key": item, "title": item.title} for item in Shift],
    }

    return render(request, "dashboard/lab.html", context)


def about(request):
    context = {
        "training": read_result("training_log.json"),
        "shifts": [
            {"title": item.title, "values": values} for item, values in constants.SHIFTS.items()
        ],
    }

    return render(request, "dashboard/about.html", context)
