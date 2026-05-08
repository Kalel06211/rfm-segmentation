# RFM Customer Segmentation Model

**Author:** Kevin L.

## Objective
Segment customers based on their purchase behavior using the RFM framework (Recency, Frequency, Monetary) combined with K-Means clustering, enabling targeted CRM and marketing strategies.

## Methodology
1. **Data extraction** — Transaction data pulled from AWS Athena (DWH).
2. **Outlier treatment** — Statistical outlier detection and capping before scaling.
3. **Feature engineering** — Calculates R, F, and M scores per customer.
4. **Clustering** — K-Means with optimal K selection via Elbow method, Silhouette score, and Davies-Bouldin index.
5. **Segment labeling** — Assigns business-meaningful labels (e.g., Champions, At Risk, Lost) based on cluster centroids.
6. **Storage** — Model artifact (`.pkl`) and results saved to S3.

## Project Structure
```
rfm-segmentation/
├── rfm_clustering_process.py      # Main orchestrator
└── scripts/
    ├── rfm_data_getters.py        # Athena queries and S3 I/O
    ├── rfm_data_proc.py           # Feature engineering (R, F, M calculation)
    ├── rfm_outliers.py            # Outlier detection and treatment
    ├── rfm_model_v2.py            # K-Means model and cluster labeling
    └── rfm_training.py            # Model persistence to S3
```

## Configuration
Set the following environment variables:

```bash
export S3_BUCKET_PROD=your-s3-bucket
export S3_BUCKET_TEST=your-s3-bucket-test
export ATHENA_OUTPUT=s3://your-athena-results-bucket/
export ATHENA_DATABASE=your_database
```

## Usage
```bash
# Test run
python rfm_clustering_process.py test

# Production run
python rfm_clustering_process.py Prod
```

## Requirements
- Python 3.10+
- AWS credentials configured
- Key libraries: `scikit-learn`, `yellowbrick`, `polars`, `boto3`, `pandas`
