import numpy as np
#from sklearn.preprocessing import StandardScaler
#from sklearn.cluster import KMeans
#from sklearn.metrics import davies_bouldin_score
#from yellowbrick.cluster import KElbowVisualizer, SilhouetteVisualizer, InterclusterDistance
import polars as pl
import boto3
from datetime import date
import os
from io import BytesIO

#===================================================================================================
# Se inicia el proceso desde la consolidación de clientes 2 que son clientes ya identificados y el cruce de la informacón y calculo de las variables RFM 


#===============================================
#-------- Used in contacts preprocesing---------
# Crear cliente S3
s3_client = boto3.client('s3')
bucket_name = 'your-s3-bucket-test'

folder_name = 'prediction/segmentation_rfm'

# Función para determinar anomalías
def anom_grader(v_mean, v_std, v_val, n):
    if (v_val >= v_mean + (v_std * n)):
        return 1
    return 0

# Función de filtrado de outliers con Polars y guardado en S3
def outlier_filter(df, n_val=1, stage=None, checkpoint='N', checkpoint_df='N', curr_time=None):

        # Validación del tipo de `df`
    if isinstance(df, pl.DataFrame):
        pass
    elif isinstance(df, str):
        df = pl.read_csv(df)
    else:
        print('[MSG] - Invalid data object')
        
    # Asignar fecha actual si no se pasa curr_time
    if curr_time is None:
        curr_time = date.today().strftime("%Y%m%d")

    # Calcular media y desviación estándar
    v_mean = df[stage].mean()
    v_std = df[stage].std()

    # Crear la columna de anomalías
    df = df.with_columns(
        pl.col(stage).map_elements(lambda x: anom_grader(v_mean, v_std, x, n_val), return_dtype=pl.Int64).alias("anom")
    )

    # Separar outliers y limpiar dataframe
    df_outliers = df.filter(pl.col("anom") == 1)
    df = df.filter(pl.col("anom") == 0).drop("anom")

    # Guardar outliers si se indica el checkpoint
    if checkpoint == 'Y':
        outliers_path = f"{folder_name}/outliers/tx_outliers_{stage}_{curr_time}.parquet"
        
        # Guardar en S3 directamente desde la memoria
        outliers_buffer = BytesIO()
        df_outliers.write_parquet(outliers_buffer)
        outliers_buffer.seek(0)  # Resetear la posición del buffer
        s3_client.upload_fileobj(outliers_buffer, bucket_name, outliers_path)

    # Guardar el dataframe procesado si se indica el checkpoint_df
    if checkpoint_df == 'Y':
        processed_path = f"{folder_name}/datasets_input/rfm_data_v2_{curr_time}.parquet"
        
        # Guardar en S3 directamente desde la memoria
        processed_buffer = BytesIO()
        df.write_parquet(processed_buffer)
        processed_buffer.seek(0)  # Resetear la posición del buffer
        s3_client.upload_fileobj(processed_buffer, bucket_name, processed_path)

    return df
