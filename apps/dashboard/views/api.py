from django.http import JsonResponse
from django.views.decorators.http import require_GET

from shared.enums import Shift

from ..services import LabNotReady, shift_levels


def error(message, status=400):
    return JsonResponse({"error": message}, status=status)


@require_GET
def lab_image(request):
    try:
        shift = Shift(request.GET.get("shift", Shift.GAUSSIAN_BLUR))
        index = request.GET.get("index")
        index = None if index is None else int(index)
    except ValueError:
        return error("Choose blur or noise, and a whole number for the image.")

    try:
        return JsonResponse(shift_levels(shift, index))
    except LabNotReady:
        return error("Train the model and run the shift experiment first.", 503)
