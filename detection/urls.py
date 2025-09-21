from django.urls import path
from . import views

urlpatterns = [
    path("analyze/", views.detect_audio, name="analyze_file"),
]