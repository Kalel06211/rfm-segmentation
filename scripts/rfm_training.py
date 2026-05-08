
#Libraries importing
import os
import re
import time
import pickle

import pandas as pd
import polars as pl
from io import BytesIO
import boto3


from datetime import datetime, date, timedelta

from collections import Counter

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score
from yellowbrick.cluster import KElbowVisualizer, SilhouetteVisualizer, InterclusterDistance

#Deactivate warnings
import warnings
warnings.simplefilter("ignore")

#===================================================================================================

# Crear cliente S3
s3_client = boto3.client('s3')
bucket_name = 'your-s3-bucket-test'
folder_name = 'models/segmentation_rfm'

# Función de exploración de K en KMeans
def rfm_k_explorer(df_rfm, curr_time=None, k_min=2, k_max=10): # se cambia a 6  
    
    # Verificar si es DataFrame de Polars
    if isinstance(df_rfm, pl.DataFrame):
        pass
    elif isinstance(df_rfm, str):
        df_rfm = pl.read_csv(df_rfm)
    else:
        print('[MSG] - Invalid data object')

    # Asignar fecha actual si no se pasa curr_time
    if curr_time is None:
        curr_time = date.today().strftime("%Y%m%d")
    
    # Preparar los datos para KMeans
    df_kmeans_data = df_rfm.select(['id', 'R', 'F', 'M'])
    X = df_kmeans_data.select(['R', 'F', 'M']).to_numpy()

    # Escalar los datos
    scaler = StandardScaler()
    df_kmeans_data_scaled = scaler.fit_transform(X)

    # Guardar el scaler en S3
    folder_name = 'models/segmentation_rfm'
    scaler_buffer = BytesIO()
    pickle.dump(scaler, scaler_buffer)
    scaler_buffer.seek(0)
    scaler_path = f"{folder_name}/validation/kmeans_scaler_no_distrib_exploration_v2_{curr_time}.pkl"
    s3_client.upload_fileobj(scaler_buffer, bucket_name, scaler_path)

    print("Scaler mean: ", scaler.mean_)
    print("Scaler scale: ", scaler.scale_)

    # Visualización de Elbow
    model = KMeans(random_state=73)
    k_values_list = list(range(k_min, k_max))

    elb_visualizer = KElbowVisualizer(model, k=(k_values_list[0], k_values_list[-1]))
    elb_visualizer.fit(df_kmeans_data_scaled)

    # Obtener el mejor valor de k por Elbow
    if elb_visualizer.elbow_value_ is not None:
        k_elbow_winner = elb_visualizer.elbow_value_
        print(f"Best k by Elbow's was {k_elbow_winner}")
    else:
        k_elbow_winner = None
        print('[MSG] - No k-elbow found')

    # Evaluación con Davies-Bouldin Index
    davies_results = {}
    best_davies_bouldin = float('inf')
    best_k_davies = None

    for i in range(k_min, k_max):
        kmeans_model = KMeans(n_clusters=i, random_state=73)
        model_labels = kmeans_model.fit_predict(df_kmeans_data_scaled)
        db_index = davies_bouldin_score(df_kmeans_data_scaled, model_labels)
        davies_results[i] = db_index
        
        # Encontrar el mejor k según Davies-Bouldin (el valor más bajo es mejor)
        if db_index < best_davies_bouldin:
            best_davies_bouldin = db_index
            best_k_davies = i

    print(f"Best k by Davies-Bouldin Index: {best_k_davies}")

    # Comparar los resultados de Elbow y Davies-Bouldin
    comparison_message = ""
    if k_elbow_winner == best_k_davies:
        comparison_message = "Both methods suggest the same number of clusters."
    else:
        comparison_message = "The methods suggest different numbers of clusters."

    # Guardar los resultados en un archivo de texto
    results_text = (
        f"Best k by Elbow's method: {k_elbow_winner}\n"
        f"Best k by Davies-Bouldin Index: {best_k_davies}\n"
        f"{comparison_message}\n"
        f"Davies-Bouldin scores: {davies_results}\n"
    )
    
    # Guardar el archivo en S3
    results_buffer = BytesIO()
    results_buffer.write(results_text.encode('utf-8'))
    results_buffer.seek(0)
    results_path = f"{folder_name}/validation/kmeans_results_{curr_time}.csv"
    s3_client.upload_fileobj(results_buffer, bucket_name, results_path)
    
    print(comparison_message)

    return {
        "k_elbow_winner": k_elbow_winner,
        "best_k_davies": best_k_davies,
        "comparison_message": comparison_message,
        "davies_results": davies_results
    }
