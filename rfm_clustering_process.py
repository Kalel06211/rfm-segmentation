from rfm_outliers import *
from rfm_data_proc import * 
from rfm_model_v2 import *
from rfm_training import *
from rfm_data_getters import *
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score
from yellowbrick.cluster import KElbowVisualizer, SilhouetteVisualizer, InterclusterDistance
import polars as pl
import boto3
import pickle
from datetime import date, datetime
import pandas as pd
from io import BytesIO
import sys


try:
    arg_test = sys.argv[1]
    
except: 
    arg_test =None

print(arg_test)

def main(testing = None):
    # Step 1: Set up global parameters and S3 client
    
    # Get the current date and time
    now = datetime.now()
    YEAR_MONTH = now.strftime("%Y-%m")
    print('Executing predictions for period: ', YEAR_MONTH)

    # Define database and output location for Athena query
    database = "your_database"
    output_location = "s3://your-athena-results-bucket/"
    
    
    
    if testing == 'Prod':
        bucket_name = 'your-s3-bucket'
        contacts_path = 'prediction/segmentation_rfm/datasets_input/contacts_crm_x_icomm_proc_20240718.csv'
        query= """
        SELECT
          fvp.num_factura Factura
        , fvp.cant_unidades_vendidas Cantidad
        , vdecf.estructura_canal NombreTienda
        , dc.id_cuenta Identificacion
        , df.id_fecha FechaTransaccion
        , dp.id_producto_largo CodigoProductoLargo
        , fvp.valor_precio_bruto_ml ValorProducto
        , dp.ds_unidad_negocio_old UnidadNegocio
        , dp.ds_linea_producto LineaProducto
        , dp.ds_genero GeneroProducto
        , dp.ds_gama_color_producto GamaColor
        , dp.ds_producto_largo NombreProducto
        FROM
          (((((fact_ventas_pos fvp
        LEFT JOIN dim_fecha df ON (fvp.sk_fecha_venta_pos = df.sk_fecha))
        LEFT JOIN vw_dim_estructura_canal_franquicias vdecf ON (fvp.sk_estructura_canal = vdecf.sk_estructura_canal))
        LEFT JOIN vw_dim_estructura_canal vdec ON (fvp.sk_centro_costo = vdec.sk_centro_costo))
        LEFT JOIN dim_producto dp ON (fvp.sk_producto = dp.sk_producto))
        LEFT JOIN dim_cliente dc ON (fvp.sk_cliente = dc.sk_cliente))
        WHERE 
        NOT (
        (dp.cod_nivel_ppal_producto = '01') 
        OR ((dp.ds_nivel_ppal_producto = 'SERVICIOS') AND (dp.id_producto_largo LIKE 'DC%')) 
        OR ((dp.ds_nivel_ppal_producto = 'OTROS') AND (dp.id_producto_largo LIKE 'AI37-00%'))
        )
        AND fvp.cant_unidades_vendidas > 0
        AND fvp.valor_precio_bruto_ml > 0            """
    else :
        bucket_name = 'your-s3-bucket-test'
        contacts_path = 'prediction/segmentation_rfm/datasets_input/contacts_crm_x_icomm_proc_20240718_small.csv'
        query= """
        SELECT
          fvp.num_factura Factura
        , fvp.cant_unidades_vendidas Cantidad
        , vdecf.estructura_canal NombreTienda
        , dc.id_cuenta Identificacion
        , df.id_fecha FechaTransaccion
        , dp.id_producto_largo CodigoProductoLargo
        , fvp.valor_precio_bruto_ml ValorProducto
        , dp.ds_unidad_negocio_old UnidadNegocio
        , dp.ds_linea_producto LineaProducto
        , dp.ds_genero GeneroProducto
        , dp.ds_gama_color_producto GamaColor
        , dp.ds_producto_largo NombreProducto
        FROM
          (((((fact_ventas_pos fvp
        LEFT JOIN dim_fecha df ON (fvp.sk_fecha_venta_pos = df.sk_fecha))
        LEFT JOIN vw_dim_estructura_canal_franquicias vdecf ON (fvp.sk_estructura_canal = vdecf.sk_estructura_canal))
        LEFT JOIN vw_dim_estructura_canal vdec ON (fvp.sk_centro_costo = vdec.sk_centro_costo))
        LEFT JOIN dim_producto dp ON (fvp.sk_producto = dp.sk_producto))
        LEFT JOIN dim_cliente dc ON (fvp.sk_cliente = dc.sk_cliente))
        WHERE (dc.id_cuenta IN ('29197679', '29197700', '66681893', '29197808', '29199675', '29199779', '29200058', '1028483076', '1028483115', '51894535', '1030537631', '1028484215', '1028484342', '1028484411', '1028484721', '1028484761', '10285243', '1028484805', '10284857', '10285135', '102851513', '10285185', '10285185', '10285193','9994941', '9994574', '9994210', '9977686', '9977417', '1000002901', '1000002762', '1000002165', '1000002081', '1000001046') AND (NOT (vdec."seg1._canal" IN ('E-COMMERCE', 'MARKETPLACE', 'INBOUND'))) AND ((dp.cod_nivel_ppal_producto = '01') OR ((dp.ds_nivel_ppal_producto = 'SERVICIOS') AND (dp.id_producto_largo LIKE 'DC%')) OR ((dp.ds_nivel_ppal_producto = 'OTROS') AND (dp.id_producto_largo LIKE 'AI37-00%'))))   
            """
    
    print (bucket_name)

    
    transactions = get_athena_query_results(query, database, output_location)
    
    # Convert Pandas DataFrame to Polars DataFrame
    pl_transactions = pl.from_pandas(transactions)
    pl_transactions = pl_transactions.with_columns(
        pl.col('Identificacion').cast(pl.Utf8)  # Convertir a string
    )
    
    print("Columns in transactions DataFrame:", pl_transactions.columns)
    #print("Sample of transactions DataFrame:\n", pl_transactions.head())
    print("----------------- Initial Athena query loaded into DataFrame ----------")
    
    # Step 3: Load contact data from S3
    s3_client = boto3.client('s3')
    

    
    #contacts_path = 'prediction/segmentation_rfm/datasets_input/contacts_crm_x_icomm_proc_20240718_small.csv'
    
    df_contacts = load_csv_from_s3_1(s3_client, bucket_name, contacts_path)
    df_contacts = df_contacts.with_columns(
        pl.col('Identificacion_compress').cast(pl.Utf8)  # Convertir a string
    )
    
    print("Columns in contacts DataFrame:", df_contacts.columns)    

    
    # Step 4: Filter transactions based on contacts data
    
    folder_name = 'prediction/segmentation_rfm/datasets_input'
    filtered_transactions = transactions_x_contacts(pl_transactions, df_contacts)
    print(f"Number of filtered transactions: {len(filtered_transactions)}")

    # Step 5: Apply outlier filtering to transactions data

    folder_name = 'prediction/segmentation_rfm'
    
    rfm_data_o1 = outlier_filter(filtered_transactions, n_val=5, stage='Cantidad', checkpoint='N', curr_time=None)
    print("Filtered RFM data after outlier removal (Stage 'Cantidad'):")
    print(rfm_data_o1)
    print(f"Number of rows in RFM data (Stage 'Cantidad'): {len(rfm_data_o1)}")

    
    # Step 6: Generate RFM features
    
    rfm_results, rfm_description = rfm_features_gen(rfm_data_o1)
    print("RFM results DataFrame:")
    print(rfm_results)
    print(f"Number of rows in RFM results: {len(rfm_results)}")
    print("Columns in RFM results DataFrame:", rfm_results.columns)
    
    # Step 7: Apply further outlier filtering
    rfm_data_o2 = outlier_filter(rfm_results, n_val=3, stage='F', checkpoint='N', curr_time=None)
    print("Columns after filtering Stage 'F':", rfm_data_o2.columns)
    
    rfm_data_o3 = outlier_filter(rfm_data_o2, n_val=1, stage='M', checkpoint_df='Y', curr_time=None)
    
    print("Columns after filtering Stage 'M':", rfm_data_o3.columns)
    
    print(f"Number of rows in RFM results last df: {len(rfm_data_o3)}")
    
    # Step 8: Perform KMeans clustering and save results to S3
    
    folder_name = 'models/segmentation_rfm'
    centroides_folder = f'{folder_name}/centroids'
    
    print("Performing KMeans clustering and saving centroids to S3")
    evaluacion = rfm_k_explorer(df_rfm=rfm_data_o3)
    
    print("Evaluation of KMeans clustering:\n", evaluacion)
    
    #print(len(rfm_data_o3))
    
    # Step 9: First training run
    print("First training run for RFM clustering")
    rfm_df_clust_base = rfm_train_v2(df_rfm=rfm_data_o3)
    
    # Step 10: Second training run for 'Potenciales' cluster
    print("Second training run for 'Potenciales' cluster")
    rfm_data_pot = rfm_df_clust_base.filter(pl.col('y_c').is_in(['Potenciales']))
    
    rfm_df_clust_base_pot = rfm_train_v2(df_rfm=rfm_data_pot, c_list=['Leales', 'PTop-1', 'PTop-2', 'PTop-3'], run_name='base_pot')
    
    # Step 11: Execute percentile and Pareto clustering
    folder_name = 'prediction/segmentation_rfm/datasets_input'
    
    
    # Paso 5: Ejecución del clustering por percentil y Pareto
    print("Executing Percentile clustering")
    top_leales_percentile = rfm_percentile_clust(rfm_df_clust_base_pot)
    
    print("Executing Pareto clustering")
    top_leales_pareto = rfm_pareto_clust(rfm_df_clust_base_pot)

    # Step 12: Data merging and saving to S3
    
    last_run_date = date.today().strftime("%Y%m%d")
    
    if testing == 'Prod':
        df_contacts_data_path = f"prediction/segmentation_rfm/datasets_input/contacts_crm_x_icomm_proc_20240718.csv"
    else :
        df_contacts_data_path = f"prediction/segmentation_rfm/datasets_input/contacts_crm_x_icomm_proc_20240718_small.csv"
    
    
    print("Merging data and saving to S3")
    rfm_db = rfm_data_mixer(df_rfm_path=f"prediction/segmentation_rfm/datasets_input/rfm_data_v2_clasif_base_{last_run_date}.csv",
                            df_rfm_pareto_path=f"prediction/segmentation_rfm/datasets_input/rfm_data_v2_clasif_top_loyal_pareto_{last_run_date}.csv",
                            df_rfm_percent_path=f"prediction/segmentation_rfm/datasets_input/rfm_data_v2_clasif_top_loyal_percentiles_{last_run_date}.csv",
                            df_contacts_data_path= df_contacts_data_path)
    
    # Step 13: Process completion message
    print("............ Process Completed Successfully .................")  

# Punto de entrada del script
if __name__ == "__main__":
    main(testing=arg_test)
