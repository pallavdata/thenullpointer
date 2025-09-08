from django.urls import path
from . import views

urlpatterns = [
    path('',views.home,name="home"),
    path('metadata/<str:state>/<str:district>/',views.show_data,name="data"),
    path('predict-depletion/', views.predict_api, name='predict_api'),
    path('predict-crop/', views.crop_prediction_view, name='predict_crop_api'),
    path('graph/<str:state>/<str:district>/', views.show_graph, name='show_graph'),
    
]