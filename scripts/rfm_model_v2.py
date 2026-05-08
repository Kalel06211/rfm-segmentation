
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
centroides_folder = f'{folder_name}/centroids'

# Función para entrenar RFM usando KMeans y guardar los resultados en S3
def rfm_train_v2(df_rfm, curr_time=None, k_value=4, c_list=['Potenciales', 'Ocasionales', 'Criticos', 'Durmientes'], run_name='base'):
    
    
    # Verificar si es DataFrame de Polars
    if isinstance(df_rfm, pl.DataFrame):
        #print ("SI es polars")
        pass
    elif isinstance(df_rfm, str):
        df_rfm = pl.read_csv(df_rfm) 
        #print("Yo pase por acá")
    else:
        print('[MSG] - Invalid data object')

    # Asignar fecha actual si no se pasa curr_time
    if curr_time is None:
        curr_time = date.today().strftime("%Y%m%d")
    
    #print(len(df_rfm))
    
    #print (df_rfm)
    
    # Preparar los datos para KMeans
    df_kmeans_data = df_rfm.select(['id', 'R', 'F', 'M'])
    X = df_kmeans_data.select(['R', 'F', 'M']).to_numpy()
    
    #print(X)
    
    n_samples = X.shape[0]
    print(f"Numero de muestras: {n_samples}")

    # Escalar los datos
    scaler = StandardScaler()
    df_kmeans_data_scaled = scaler.fit_transform(X)

    # Guardar el scaler en S3
    scaler_buffer = BytesIO()
    pickle.dump(scaler, scaler_buffer)
    scaler_buffer.seek(0)
    scaler_path = f"{folder_name}/kmeans_scaler_no_distrib_{run_name}_v2_{curr_time}.pkl"
    s3_client.upload_fileobj(scaler_buffer, bucket_name, scaler_path)
    
    # Cargar los centroides fijos desde S3
    centroides_path = f"{centroides_folder}/df_kmeans_centroids_scaled_v2_base_pot_20230515.csv"
    centroides_buffer = BytesIO()
    s3_client.download_fileobj(bucket_name, centroides_path, centroides_buffer)
    centroides_buffer.seek(0)
    centroides_fijos = pl.read_csv(centroides_buffer)

    # Limpiar los centroides fijos
    centroides_fijos = centroides_fijos.drop('y_c')
    centroides_fijos_ = centroides_fijos.to_numpy()
    
    # Entrenar KMeans con los centroides fijos - Hasta acá bien 
    kmeans = KMeans(n_clusters=k_value, init=centroides_fijos_).fit(df_kmeans_data_scaled)
    centroids = kmeans.cluster_centers_

    # Predecir los clusters
    labels = kmeans.predict(df_kmeans_data_scaled)
    clust_names = ['C' + str(x) for x in range(k_value)]
    clust_id_list = [clust_names[label] for label in labels]

    # Crear DataFrame escalado y asignar clusters
    df_data_scaled = pl.DataFrame({
        'R': df_kmeans_data_scaled[:, 0],
        'F': df_kmeans_data_scaled[:, 1],
        'M': df_kmeans_data_scaled[:, 2],
        'y_c': clust_id_list
    })

    df_rfm = df_rfm.with_columns(pl.Series(name='y_c', values=clust_id_list))

    # Guardar los centroids y clusters escalados en S3
    df_clusters_C = pl.DataFrame({
        'X': centroids[:, 0],
        'Y': centroids[:, 1],
        'Z': centroids[:, 2],
        'y_c': clust_names
    })
    
    # Imprimir las columnas X, Y, Z, y y_c
    print("Columnas X, Y, Z, y y_c del DataFrame df_clusters_C:")
    print(df_clusters_C.select(['X', 'Y', 'Z', 'y_c']))
    
    # Guardar df_data_scaled en S3
    data_scaled_buffer = BytesIO()
    df_data_scaled.write_csv(data_scaled_buffer)
    data_scaled_buffer.seek(0)
    #data_scaled_path = f"{folder_name}/datasets_rfm/df_data_classif_scaled_v2_{run_name}_{curr_time}.csv"
    data_scaled_path= f"prediction/segmentation_rfm/datasets_input/df_data_classif_scaled_v2_{run_name}_{curr_time}.csv"
    s3_client.upload_fileobj(data_scaled_buffer, bucket_name, data_scaled_path)

    # Actualizar y clasificar df_rfm con los clusters
    summary_rfm = df_rfm.group_by('y_c').agg([
        pl.col('R').count().alias('R_count'),
        pl.col('R').sum().alias('R_sum'),
        pl.col('R').median().alias('R_median'),
        pl.col('R').mean().alias('R_mean'),
        pl.col('R').min().alias('R_min'),
        pl.col('R').max().alias('R_max'),
        pl.col('F').sum().alias('F_sum'),
        pl.col('F').median().alias('F_median'),
        pl.col('F').mean().alias('F_mean'),
        pl.col('F').min().alias('F_min'),
        pl.col('F').max().alias('F_max'),
        pl.col('M').sum().alias('M_sum'),
        pl.col('M').median().alias('M_median'),
        pl.col('M').mean().alias('M_mean'),
        pl.col('M').min().alias('M_min'),
        pl.col('M').max().alias('M_max')
    ])

    # Ordenar los clusters para reemplazar los valores
    summary_rfm_sort = summary_rfm.sort(
    by=['R_median', 'F_median', 'M_median'],
    descending=[False, True, False] # RFM TRAINING V2
)
    
    print(summary_rfm_sort)
    
    rfm_clust_list_ordered = summary_rfm_sort['y_c'].to_list()

    # Reemplazar clusters por categorías en df_rfm
    df_rfm = df_rfm.with_columns(
        pl.col('y_c').map_elements(lambda x: c_list[rfm_clust_list_ordered.index(x)],return_dtype=pl.String).alias('y_c')
    )

    # Guardar df_rfm clasificado en S3
    rfm_classif_buffer = BytesIO()
    df_rfm.write_csv(rfm_classif_buffer)
    rfm_classif_buffer.seek(0)
    #rfm_classif_path = f"{folder_name}/datasets_rfm/rfm_data_v2_clasif_{run_name}_{curr_time}.csv"
    rfm_classif_path= f"prediction/segmentation_rfm/datasets_input/rfm_data_v2_clasif_{run_name}_{curr_time}.csv"
    s3_client.upload_fileobj(rfm_classif_buffer, bucket_name, rfm_classif_path)

    return df_rfm
    
# Crear cliente S3
s3_client = boto3.client('s3')
bucket_name = 'your-s3-bucket-test'
folder_name = 'prediction/segmentation_rfm/datasets_input'


def get_top(df, ftr, per):
    top_len = int(len(df) * per)
    
    # Ordenar el DataFrame por la columna `ftr` en orden descendente
    df_sort = df.sort(by=ftr, descending=True) # SEGUNDO
    
    # Seleccionar los primeros `top_len` registros
    df_sort = df_sort.slice(0, top_len)
    
    return df_sort
    
# Función para clustering basado en percentiles
def rfm_percentile_clust(df_rfm, best_clust_name='Leales', top_value=0.3,
                         c_list={'Leales':'Leales', 'C':'PTop-1', 'PTop-1':'PTop-2', 'PTop-2':'PTop-3', 'PTop-3':'PTop-4'}):
    
    # Obtener la fecha actual
    curr_time = date.today().strftime("%Y%m%d")
    
    # Filtrar por el mejor clúster
    top_df = df_rfm.filter(pl.col('y_c').is_in([best_clust_name]))

    # Obtener el top basado en M y F
    top_m = get_top(top_df, 'M', top_value)
    top_f = get_top(top_df, 'F', top_value)

    # Realizar un join entre top_m y top_f basado en la columna 'Identificacion'
    top_df = top_m.join(top_f, on='id', how='inner')

    # Eliminar las columnas adicionales que resultan del join
    columns_to_keep = [col for col in top_df.columns if not col.endswith('_DROP')]
    top_df = top_df.select(columns_to_keep)

    # Cambiar la categoría del clúster a 'C'
    top_df = top_df.with_columns(pl.lit('C').alias('y_c'))

    # Eliminar las filas del DataFrame original que ya están en el top_df
    top_id_list = top_df['id'].to_list()
    df_rfm_fix = df_rfm.filter(~pl.col('id').is_in(top_id_list))

    # **Imprimir las columnas de df_rfm_fix y top_df antes de concatenar**
    print("Columnas de df_rfm_fix:", df_rfm_fix.columns)
    print("Columnas de top_df:", top_df.columns)

    # Combinar los DataFrames filtrados y top_df
    common_columns = df_rfm_fix.columns  # Asegurar las mismas columnas antes de concatenar
    top_df = top_df.select(common_columns)
    df_leales = pl.concat([df_rfm_fix, top_df])

    # Agrupar por el nuevo clúster
    summary_rfm = df_leales.group_by('y_c').agg([
        pl.col('R').count().alias('R_count'),
        pl.col('R').sum().alias('R_sum'),
        pl.col('R').median().alias('R_median'),
        pl.col('R').mean().alias('R_mean'),
        pl.col('R').min().alias('R_min'),
        pl.col('R').max().alias('R_max'),
        pl.col('F').sum().alias('F_sum'),
        pl.col('F').median().alias('F_median'),
        pl.col('F').mean().alias('F_mean'),
        pl.col('F').min().alias('F_min'),
        pl.col('F').max().alias('F_max'),
        pl.col('M').sum().alias('M_sum'),
        pl.col('M').median().alias('M_median'),
        pl.col('M').mean().alias('M_mean'),
        pl.col('M').min().alias('M_min'),
        pl.col('M').max().alias('M_max')
    ])

    summary_rfm_sort = summary_rfm.sort(
    by=['R_median', 'F_median', 'M_median'],
    descending=[False, True, False] # tercero PERCENTIL
)
    
    print(summary_rfm_sort)

    # Convertir la lista ordenada a una lista de clústeres
    rfm_clust_list_ordered = summary_rfm_sort['y_c'].to_list()

    # Reemplazar los clústeres en el DataFrame por los valores de c_list
    df_leales = df_leales.with_columns(
        pl.col('y_c').map_elements(lambda x: c_list.get(x, x))
    )

    # Guardar el DataFrame resultante en S3
    data_buffer = BytesIO()
    df_leales.write_csv(data_buffer)
    data_buffer.seek(0)
    s3_client.upload_fileobj(data_buffer, bucket_name, f'{folder_name}/rfm_data_v2_clasif_top_loyal_percentiles_{curr_time}.csv')

    return df_leales


def df_prepare(df, col_name):
    # Contar la frecuencia de valores en la columna
    df_count = df.group_by(col_name).count().sort(by='count', descending= True) # sort(by='count', reverse=True) cuarti
    
    # Calcular el porcentaje acumulativo
    df_count = df_count.with_columns(
        (pl.col('count').cum_sum() / pl.col('count').sum() * 100).alias('cum_per')
    )
    
    return df_count



# Función para clustering basado en Pareto
def rfm_pareto_clust(df_rfm, best_clust_name='Leales', pareto_per_value=80,
                     c_list={'Leales':'Leales', 'C':'PTop-1', 'PTop-1':'PTop-2', 'PTop-2':'PTop-3', 'PTop-3':'PTop-4'}):
    
    
    s3_client = boto3.client('s3')
    bucket_name = 'your-s3-bucket-test'
    folder_name_data = 'prediction/segmentation_rfm/datasets_input'
    
    # Asignar fecha actual si no se pasa curr_time
    
    curr_time = date.today().strftime("%Y%m%d")
        
    # Filtrar por el mejor clúster
    top_df = df_rfm.filter(pl.col('y_c') == best_clust_name)

    # Aplicar el principio de Pareto a las columnas R, F y M
    top_df_r = df_prepare(top_df, 'R')
    tdr_filt = top_df_r.filter(pl.col('cum_per') <= pareto_per_value)

    top_df_f = df_prepare(top_df, 'F')
    tdf_filt = top_df_f.filter(pl.col('cum_per') <= pareto_per_value)

    top_df_m = df_prepare(top_df, 'M')
    tdm_filt = top_df_m.filter(pl.col('cum_per') <= pareto_per_value)

    # Filtrar filas según los valores de R, F y M
    r_list = tdr_filt['R'].to_list()
    f_list = tdf_filt['F'].to_list()
    m_list = tdm_filt['M'].to_list()

    top_df_size_1 = len(top_df)

    top_df = top_df.filter(pl.col('M').is_in(m_list))
    top_df_size_2 = len(top_df)

    top_df = top_df.filter(pl.col('F').is_in(f_list))
    top_df_size_3 = len(top_df)

    top_df = top_df.filter(pl.col('R').is_in(r_list))
    top_df_size_4 = len(top_df)

    # Crear reporte de tamaños
    rows2append = [['top_clust_size_orig', 'Original Top cluster size', top_df_size_1],
                   ['monetary_pareto', 'Top cluster size after monetary pareto', top_df_size_2],
                   ['frequency_pareto', 'Top cluster size after frequency pareto', top_df_size_3],
                   ['recency_pareto', 'Top cluster size after recency pareto', top_df_size_4]]
    
    df_report = pl.DataFrame(rows2append, schema=['feature', 'description', 'stats'])

    # Cambiar la categoría del clúster a 'C'
    top_df = top_df.with_columns(pl.lit('C').alias('y_c'))

    # Eliminar las filas originales que ya están en el top_df
    top_id_list = top_df['id'].to_list()
    df_rfm_fix = df_rfm.filter(~pl.col('id').is_in(top_id_list))

    # Combinar los DataFrames filtrados y top_df
    df_leales = pl.concat([df_rfm_fix, top_df])

    # Agrupar por el nuevo clúster
    summary_rfm = df_leales.group_by('y_c').agg([
        pl.col('R').count().alias('R_count'),
        pl.col('R').sum().alias('R_sum'),
        pl.col('R').median().alias('R_median'),
        pl.col('R').mean().alias('R_mean'),
        pl.col('R').min().alias('R_min'),
        pl.col('R').max().alias('R_max'),
        pl.col('F').sum().alias('F_sum'),
        pl.col('F').median().alias('F_median'),
        pl.col('F').mean().alias('F_mean'),
        pl.col('F').min().alias('F_min'),
        pl.col('F').max().alias('F_max'),
        pl.col('M').sum().alias('M_sum'),
        pl.col('M').median().alias('M_median'),
        pl.col('M').mean().alias('M_mean'),
        pl.col('M').min().alias('M_min'),
        pl.col('M').max().alias('M_max')
    ])

    # Ordenar por las columnas R_median, F_median y M_median
    summary_rfm_sort = summary_rfm.sort(
    by=['R_median', 'F_median', 'M_median'], # Pareto
    descending=[False, True, False]
)
    
    print(summary_rfm_sort)

    # Convertir la lista ordenada a una lista de clústeres
    rfm_clust_list_ordered = summary_rfm_sort['y_c'].to_list()

    # Reemplazar los clústeres en el DataFrame por los valores de c_list
    df_leales = df_leales.with_columns(
        pl.col('y_c').map_elements(lambda x: c_list.get(x, x))
    )

    # Guardar el DataFrame en S3
    data_buffer = BytesIO()
    df_leales.write_csv(data_buffer)
    data_buffer.seek(0)
    s3_client.upload_fileobj(data_buffer, bucket_name, f'{folder_name_data}/rfm_data_v2_clasif_top_loyal_pareto_{curr_time}.csv')

    # Guardar el reporte en S3
    #report_buffer = BytesIO()
    #df_report.write_csv(report_buffer)
    #report_buffer.seek(0)
    #s3_client.upload_fileobj(report_buffer, bucket_name, f'{folder_name_reports}/repo_pareto_clasi_{curr_time}.csv')

    return df_leales