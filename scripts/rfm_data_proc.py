
import polars as pl
import numpy as np
from datetime import date, datetime
import boto3
from io import BytesIO
import time
from typing import Union

#===================================================================================================

# Crear cliente S3
s3_client = boto3.client('s3')
bucket_name = 'your-s3-bucket-test'
folder_name = 'prediction/segmentation_rfm/datasets_input'

# Función para cargar un archivo CSV desde S3 usando Polars
def load_csv_from_s3(s3_client, bucket_name, file_path):
    csv_buffer = BytesIO()
    s3_client.download_fileobj(bucket_name, file_path, csv_buffer)
    csv_buffer.seek(0)
    return pl.read_csv(csv_buffer)
    
def load_csv_from_s3_1(s3_client, bucket_name, file_path):
    csv_buffer = BytesIO()
    s3_client.download_fileobj(bucket_name, file_path, csv_buffer)
    csv_buffer.seek(0)
    return pl.read_csv(csv_buffer,separator=';', truncate_ragged_lines=True)

# Función para cruzar transacciones con contactos y guardar el resultado en S3
def transactions_x_contacts(txdata: pl.DataFrame = None, contacts: pl.DataFrame = None, curr_time=None) -> pl.DataFrame:
    
    # Verificar que se proporcionen los DataFrames
    if txdata is None:
        print('[MSG] - Missing transactions data')
        return 404
    
    if contacts is None:
        print('[MSG] - Missing contacts data')
        return 404

    # Asignar fecha actual si no se pasa curr_time
    if curr_time is None:
        curr_time = date.today()
        curr_time = curr_time.strftime("%Y%m%d")

    # Crear DataFrame de reporte con tipos definidos
    df_report = pl.DataFrame({
        'feature': pl.Series([], dtype=pl.Utf8),
        'description': pl.Series([], dtype=pl.Utf8),
        'stats': pl.Series([], dtype=pl.Float64)  # Definir el tipo de dato explícitamente
    })

    # Tamaño original del DataFrame de transacciones
    original_data_size = txdata.height

    # Agregar tamaño original al reporte
    df_report = df_report.vstack(pl.DataFrame({
        'feature': ['original_length'],
        'description': ['Initial dataframe length (# of registers)'],
        'stats': [float(original_data_size)]
    }))

    # Filtrar transacciones que están en la lista de contactos
    contacts_list = contacts['Identificacion_compress'].to_list()
    filtered_txdata = txdata.filter(pl.col('Identificacion').is_in(contacts_list))

    # Guardar el DataFrame de transacciones cruzado en S3
    output_path = f"{folder_name}/tx_crm_x_icomm_cross_proc_{curr_time}.csv"
    csv_buffer = BytesIO()
    filtered_txdata.write_csv(csv_buffer)
    csv_buffer.seek(0)
    s3_client.upload_fileobj(csv_buffer, bucket_name, output_path)

    # Devolver el DataFrame filtrado
    return filtered_txdata



folder_name = 'prediction/segmentation_rfm/datasets_input'

# Función para generar características RFM
def rfm_features_gen(df: pl.DataFrame, curr_time=None):
    
    if df is None:
        print('[MSG] - Missing data')
        return 404
    
    if curr_time is None:
        curr_time = date.today()
        curr_time = curr_time.strftime("%Y%m%d")

    # Generación de datos
    df = df.with_columns(
        (pl.col('Cantidad') * pl.col('ValorProducto')).alias('gross')
    )
    
    # Agrupar por 'CodigoProductoLargo' para obtener el total de ventas por producto
    data_st = time.time()
    stock_grouping = df.group_by('CodigoProductoLargo').agg(
        pl.sum('gross').alias('gross')
    )
    p20 = int(stock_grouping.height * 0.2)  # Obtener el top 20% de productos

    # Obtener los productos con más ventas
    top_20_products = stock_grouping.sort('gross', descending=True).head(p20) # Primero
    df = df.with_columns(
        pl.when(pl.col('CodigoProductoLargo').is_in(top_20_products['CodigoProductoLargo']))
        .then(1)
        .otherwise(0)
        .alias('top_products')
    )
    data_et = time.time()
    print('Total seconds to map top products: ', data_et - data_st)

    # Agrupar por 'FechaTransaccion' y 'Identificacion'
    data_st = time.time()
    id_grouping = df.group_by(['FechaTransaccion', 'Identificacion']).agg([
        pl.col('Factura').n_unique().alias('invoices_no'),
        pl.count('CodigoProductoLargo').alias('categories'),
        pl.sum('Cantidad').alias('quantity'),
        pl.mean('ValorProducto').alias('unitprice'),
        pl.sum('gross').alias('gross'),
        pl.mean('top_products').alias('top_products')
    ])
    data_et = time.time()
    print('Total seconds to id group: ', data_et - data_st)

    # Cambiar los nombres de las columnas
    df_daily = id_grouping.rename({
        'FechaTransaccion': 'DateTime',
        'Identificacion': 'id'
    })
    
    # **Cambio en la función `str.strptime()` para usar el argumento correcto**
    df_daily = df_daily.with_columns(
        pl.col('DateTime').str.strptime(pl.Date, format="%Y-%m-%d").alias('DateTime')
    )

    '''# Calcular Recency (R)
    data_st = time.time()
    df_daily_sort = df_daily.sort(['id', 'DateTime'], descending=[True, False]) # Ajuste 
    df_last_transaction = df_daily_sort.unique(subset=['id'], keep='last')

    current_date = datetime.today().date()

    # **Cambio para dividir la duración por 86400000 (milisegundos en un día)**
    df_last_transaction = df_last_transaction.with_columns(
        ((pl.lit(current_date) - pl.col('DateTime')).cast(pl.Int64) / 86400000).cast(pl.Int32).alias('R')
    )
    
    data_et = time.time()
    print('Total seconds to get recency: ', data_et - data_st)

    # Calcular Frequency (F)
    data_st = time.time()
    df_daily_sort = df_daily.sort(['id', 'DateTime'], descending=[True, False])  # Ajuste antes de calcular Frequency

    df_daily_freq = (
        df_daily_sort.group_by('id')
        .agg(pl.count('id').alias('freq'))  # Contar las ocurrencias para cada 'id'
        .sort('id')
    )
    data_et = time.time()
    print('Total seconds to get frequency: ', data_et - data_st)

    # Calcular Monetary (M)
    data_st = time.time()
    
    df_daily_sort = df_daily.sort(['id', 'DateTime'], descending=[True, False])  # Ajuste antes de calcular Frequency
    df_monetary = df_daily_sort.group_by('id').agg(pl.sum('gross').alias('monetary')).sort('id')
    data_et = time.time()
    print('Total seconds to get monetary: ', data_et - data_st)'''

    # Calcular Recency (R)
    data_st = time.time()
    df_daily = df_daily.sort(['id', 'DateTime'], descending=[True, False]) # Ajuste 
    df_last_transaction = df_daily.unique(subset=['id'], keep='last')

    current_date = datetime.today().date()

    # **Cambio para dividir la duración por 86400000 (milisegundos en un día)**
    df_last_transaction = df_last_transaction.with_columns(
        ((pl.lit(current_date) - pl.col('DateTime')).cast(pl.Int64) / 86400000).cast(pl.Int32).alias('R')
    )
    
    data_et = time.time()
    print('Total seconds to get recency: ', data_et - data_st)

    # Calcular Frequency (F)
    data_st = time.time()
    df_daily_freq = (
        df_daily.group_by('id')
        .agg(pl.count('id').alias('freq'))  # Contar las ocurrencias para cada 'id'
        .sort('id')
    )
    data_et = time.time()
    print('Total seconds to get frequency: ', data_et - data_st)

    # Calcular Monetary (M)
    data_st = time.time()
    df_monetary = df_daily.group_by('id').agg(pl.sum('gross').alias('monetary')).sort('id')
    data_et = time.time()
    print('Total seconds to get monetary: ', data_et - data_st)
    
    # Mezclar los resultados para obtener el RFM completo
    full_df = df_last_transaction.select(['id', 'R', 'gross', 'categories', 'quantity', 'unitprice', 'top_products'])
    full_df = full_df.join(df_daily_freq.rename({'freq': 'F'}), on='id', how='left')
    full_df = full_df.join(df_monetary.rename({'monetary': 'M'}), on='id', how='left')
    full_df = full_df.fill_null(0)  # Llenar valores nulos con 0

    # Descripción del DataFrame
    full_df_describ = full_df.describe()

    # Guardar el DataFrame procesado en S3
    output_path_full = f"{folder_name}/rfm_data_proc_{curr_time}.csv"
    output_path_describ = f"{folder_name}/rfm_data_describ_{curr_time}.csv"

    # Guardar `full_df`
    csv_buffer_full = BytesIO()
    full_df.write_csv(csv_buffer_full)
    csv_buffer_full.seek(0)
    s3_client.upload_fileobj(csv_buffer_full, bucket_name, output_path_full)

    # Guardar `full_df_describ`
    csv_buffer_describ = BytesIO()
    full_df_describ.write_csv(csv_buffer_describ)
    csv_buffer_describ.seek(0)
    s3_client.upload_fileobj(csv_buffer_describ, bucket_name, output_path_describ)

    return full_df, full_df_describ
    
    
folder_name = 'prediction/segmentation_rfm/datasets_output'


def row_simpler(x: str) -> str:
    df_data_cols = ['NombreCompleto', 'OrigenDelCliente', 'Genero', 'EstadoCliente', 'AutorizaEmail',
                    'AutorizaCelular', 'Ciudad', 'Departamento', 'Cumpleaños', 'Empleado',
                    'TieneHijos', 'Ocupacion', 'SegmentoContacto', 'PromedioNSU',
                    'PromedioNPS', 'FechaCreacion', 'FechaModificacion', 'Edad',
                    'TieneHijosTexto', 'Kids', 'Travel', 'Pets', 'NewCasual', 'Core']
    
    x = x.replace("[", "").replace("]", "").replace("'", "")
    row_lists = list(x.split(", "))

    data_list = [element.split("#¬#") for element in row_lists]

    df = pl.DataFrame(data_list, schema=df_data_cols)

    # Procesamiento de columnas
    for col in df.columns:
        actual_col = df[col].fill_null('nan').to_list()
        actual_col = [str(value) for value in actual_col if value != 'nan']

        # Aplicar reglas específicas para cada columna
        if col == 'Genero':
            actual_col = [value for value in actual_col if value != 'NoEspecificado']
            if not actual_col: actual_col = ['NoEspecificado']
        elif col == 'EstadoCliente':
            actual_col = [value for value in actual_col if value != 'NoClasificado']
            if not actual_col: actual_col = ['NoClasificado']
        elif col in ['AutorizaEmail', 'AutorizaCelular']:
            actual_col = [value for value in actual_col if value != 'NotAllow']
            if not actual_col: actual_col = ['NotAllow']
        elif col in ['Ciudad', 'Departamento']:
            if not actual_col: actual_col = ['NoEspecificado']
        elif col == 'Cumpleaños':
            if not actual_col: actual_col = ['nan']
        elif col == 'TieneHijos':
            if not actual_col: actual_col = ['-1']
        elif col == 'Ocupacion':
            if not actual_col: actual_col = ['NoEspecificado']
        elif col == 'SegmentoContacto':
            if not actual_col: actual_col = ['NoEspecificado']
        elif col in ['PromedioNSU', 'PromedioNPS']:
            if not actual_col: actual_col = ['nan']
        elif col == 'Edad':
            actual_col = [value for value in actual_col if value != '0']
            if not actual_col: actual_col = ['0']
        elif col == 'TieneHijosTexto':
            actual_col = [value for value in actual_col if value != 'NO']
            if not actual_col: actual_col = ['NO']

        if not actual_col: actual_col = ['nan']
        df = df.with_columns(pl.lit(actual_col[-1]).alias(col))

    # Convertir las filas a una sola cadena con separador "#¬#"
    new_row_single = "#¬#".join([str(df[col][0]) for col in df.columns])

    return new_row_single


def contacts_data_posproc(df: pl.DataFrame, curr_time: str = None) -> pl.DataFrame:
    if curr_time is None:
        curr_time = date.today().strftime("%Y%m%d")

    # Aplicar `row_simpler` a cada fila de 'ALL_DATA_compress'
    df = df.with_columns(
        pl.col('ALL_DATA_compress').apply(row_simpler, return_dtype=pl.Utf8).alias('ALL_DATA')
    )

    # Definir los nombres de las nuevas columnas
    new_cols = ['NombreCompleto', 'OrigenDelCliente', 'Genero', 'EstadoCliente', 'AutorizaEmail',
                'AutorizaCelular', 'Ciudad', 'Departamento', 'Cumpleaños', 'Empleado',
                'TieneHijos', 'Ocupacion', 'SegmentoContacto', 'PromedioNSU',
                'PromedioNPS', 'FechaCreacion', 'FechaModificacion', 'Edad',
                'TieneHijosTexto', 'Kids', 'Travel', 'Pets', 'NewCasual', 'Core']

    # Dividir 'ALL_DATA' en las nuevas columnas
    df = df.with_columns(
        pl.col('ALL_DATA').str.split("#¬#").alias('ALL_DATA_SPLIT')
    )

    # Expandir 'ALL_DATA_SPLIT' en múltiples columnas
    df = df.hstack(df['ALL_DATA_SPLIT'].arr.to_frame(names=new_cols))

    # Eliminar la columna temporal 'ALL_DATA_SPLIT'
    df = df.drop('ALL_DATA_SPLIT')

    # Guardar el DataFrame procesado en S3
    output_path_full = f"{folder_name}/contacts_crm_x_icomm_proc_singledata_full_{curr_time}.csv"

    # Guardar `df` en S3
    csv_buffer_full = BytesIO()
    df.write_csv(csv_buffer_full)
    csv_buffer_full.seek(0)
    s3_client.upload_fileobj(csv_buffer_full, bucket_name, output_path_full)

    return df



# Función para mezclar los datos de RFM
def rfm_data_mixer(df_rfm_path: str,
                   df_rfm_pareto_path: str,
                   df_rfm_percent_path: str,
                   df_contacts_data_path: str,
                   curr_time: str = None):
    
    # Si no se pasa curr_time, selecciona la fecha actual
    if curr_time is None:
        curr_time = date.today().strftime("%Y%m%d")

    # Cargar los archivos CSV desde S3
    df_rfm = load_csv_from_s3(s3_client, bucket_name, df_rfm_path)
    df_rfm_pareto = load_csv_from_s3(s3_client, bucket_name, df_rfm_pareto_path)
    df_rfm_percent = load_csv_from_s3(s3_client, bucket_name, df_rfm_percent_path)
    df_contacts = load_csv_from_s3_1(s3_client, bucket_name, df_contacts_data_path)
    
    # Cambiar el nombre de la columna 'id' a 'Identificacion' en df1, df2 y df3
    df_rfm = df_rfm.rename({'id': 'Identificacion'})
    df_rfm_pareto = df_rfm_pareto.rename({'id': 'Identificacion'})
    df_rfm_percent = df_rfm_percent.rename({'id': 'Identificacion'})
    
    # Convertir las columnas 'id' y 'Identificacion_compress' a tipo str
    df_rfm = df_rfm.with_columns(pl.col('Identificacion').cast(pl.Utf8))
    df_rfm_pareto = df_rfm_pareto.with_columns(pl.col('Identificacion').cast(pl.Utf8))
    df_rfm_percent = df_rfm_percent.with_columns(pl.col('Identificacion').cast(pl.Utf8))
    df_contacts_data_path = df_contacts.with_columns(pl.col('Identificacion_compress').cast(pl.Utf8))
    
    print( df_rfm.shape)
    print( df_rfm_pareto.shape)
    print( df_rfm_percent.shape)
    print( df_contacts_data_path.shape)

    # Filtrar y procesar datos, eliminando los que sean 'Potenciales'
    df_rfm = df_rfm.filter(pl.col('y_c') != 'Potenciales')

    # Concatenar df_rfm y df_rfm_pareto
    df_rfm_pareto = pl.concat([df_rfm, df_rfm_pareto]).rename({'y_c': 'pareto_c'}).sort('Identificacion', descending=True) # OK

    # Concatenar df_rfm y df_rfm_percent para obtener t30_c
    df_rfm_t30 = pl.concat([df_rfm, df_rfm_percent]).rename({'y_c': 't30_c'}).sort('Identificacion', descending=True) # OK
    

    # Añadir columna 't30_c' a df_rfm_pareto desde df_rfm_t30
    df_rfm_pareto = df_rfm_pareto.with_columns(df_rfm_t30['t30_c'])

    # Copiar y ordenar el DataFrame final
    df_rfm = df_rfm_pareto.sort('Identificacion', descending=True) #OK

    # Filtrar los contactos relevantes según los identificadores
    contacts_list = df_rfm['Identificacion'].to_list()
    df_contacts_data_filter = df_contacts_data_path.filter(pl.col('Identificacion_compress').is_in(contacts_list)).sort('Identificacion_compress', descending=True) # OK

    # Añadir columnas R, F, M, pareto_c y t30_c a los contactos
    df_contacts_data_filter = df_contacts_data_filter.with_columns([
        df_rfm['R'], df_rfm['F'], df_rfm['M'],
        df_rfm['pareto_c'], df_rfm['t30_c']
    ])

    # Guardar en S3
    rfm_db_buffer = BytesIO()
    df_contacts_data_filter.write_csv(rfm_db_buffer)
    rfm_db_buffer.seek(0)
    s3_client.upload_fileobj(rfm_db_buffer, bucket_name, f'prediction/segmentation_rfm/results_rfm/rfm_clients_db_{curr_time}.csv')

    return df_contacts_data_filter