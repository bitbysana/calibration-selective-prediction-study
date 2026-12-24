from django.urls import path

from ..views import about, lab, overview, paper, shift

urlpatterns = [
    path("", overview, name="overview"),
    path("paper/", paper, name="paper"),
    path("shift/", shift, name="shift"),
    path("lab/", lab, name="lab"),
    path("about/", about, name="about"),
]
