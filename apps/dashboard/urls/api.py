from django.urls import path

from ..views import lab_image

urlpatterns = [
    path("api/lab/", lab_image, name="lab_image"),
]
