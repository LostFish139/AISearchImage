from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('search/upload/', views.search_by_upload, name='search_upload'),
    path('search/example/', views.search_by_example, name='search_example'),
    path('search/history/', views.search_history, name='search_history'),
    path('search/redo/<int:history_id>/', views.redo_search, name='redo_search'),
    path('about/', views.about, name='about'),
    path('api/search/', views.api_search, name='api_search'),
    path('search/history/result/<int:history_id>/', views.show_history_result, name='show_history_result'),
]