import boto3
import io
from datetime import datetime
from boto3.s3.transfer import TransferConfig ## to load the big pickle file
import pandas as pd
import time


def get_athena_query_results(query, database, output_location, region_name='us-east-1'):
    client = boto3.client('athena', region_name=region_name)
    
    # Start the query execution
    response = client.start_query_execution(
        QueryString=query,
        QueryExecutionContext={'Database': database},
        ResultConfiguration={'OutputLocation': output_location}
    )
    
    query_execution_id = response['QueryExecutionId']
    
    # Wait for the query to complete
    while True:
        response = client.get_query_execution(QueryExecutionId=query_execution_id)
        status = response['QueryExecution']['Status']['State']
        
        if status in ['SUCCEEDED', 'FAILED', 'CANCELLED']:
            break
        time.sleep(2)
    
    if status != 'SUCCEEDED':
        raise Exception(f"Query failed or was cancelled with status: {status}")
    
    # Construct the S3 path to the results
    s3_output = f"{output_location}{query_execution_id}.csv"
    
    # Use boto3 to get the file location in S3
    s3 = boto3.client('s3')
    bucket = output_location.split('/')[2]
    key = '/'.join(output_location.split('/')[3:]) + f"{query_execution_id}.csv"
    
    obj = s3.get_object(Bucket=bucket, Key=key)
    df = pd.read_csv(obj['Body'])
    
    return df