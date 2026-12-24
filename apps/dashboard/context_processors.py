NAVIGATION = (
    {"name": "overview", "label": "Overview"},
    {"name": "paper", "label": "Paper and here"},
    {"name": "shift", "label": "Under shift"},
    {"name": "lab", "label": "Lab"},
    {"name": "about", "label": "Data and limits"},
)


def navigation(request):
    match = request.resolver_match

    return {"navigation": NAVIGATION, "active_page": match.url_name if match else ""}
