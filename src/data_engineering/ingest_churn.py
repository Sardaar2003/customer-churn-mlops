#!/usr/bin/env python3
"""
Data Ingestion Script for Customer Churn Prediction Platform.
Uploads Telco Churn CSV to GCS and creates a BigQuery External Table.
"""

import argparse
import logging
import os
import sys
from google.cloud import storage
from google.cloud import bigquery

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def upload_to_gcs(local_file_path: str, bucket_name: str, destination_blob_name: str, project_id: str) -> str:
    """Uploads a local file to a Google Cloud Storage bucket.

    Args:
        local_file_path (str): Path to local file to upload.
        bucket_name (str): Destination GCS bucket name.
        destination_blob_name (str): Destination path/name in the bucket.
        project_id (str): GCP Project ID.

    Returns:
        str: The GCS URI (gs://bucket/blob) of the uploaded file.
    """
    logger.info("Initializing Storage client...")
    storage_client = storage.Client(project=project_id)
    
    try:
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(destination_blob_name)
        
        logger.info(f"Uploading {local_file_path} to gs://{bucket_name}/{destination_blob_name}...")
        blob.upload_from_filename(local_file_path)
        gcs_uri = f"gs://{bucket_name}/{destination_blob_name}"
        logger.info(f"File uploaded successfully to {gcs_uri}")
        return gcs_uri
    except Exception as e:
        logger.error(f"Failed to upload file to GCS: {e}")
        raise


def create_bq_external_table(
    project_id: str,
    gcs_uri: str,
    dataset_id: str = "churn_raw",
    table_id: str = "telco_churn_raw"
) -> None:
    """Creates a BigQuery external table pointing to a CSV file in GCS.

    Args:
        project_id (str): GCP Project ID.
        gcs_uri (str): GCS CSV URI (gs://...).
        dataset_id (str): Target BigQuery dataset ID.
        table_id (str): Target BigQuery table ID.
    """
    logger.info("Initializing BigQuery client...")
    bq_client = bigquery.Client(project=project_id)
    
    # 1. Ensure Raw Dataset Exists
    dataset_ref = bigquery.DatasetReference(project_id, dataset_id)
    dataset = bigquery.Dataset(dataset_ref)
    dataset.location = "us-central1"
    
    logger.info(f"Ensuring dataset {dataset_id} exists in project {project_id}...")
    try:
        bq_client.create_dataset(dataset, exists_ok=True)
        logger.info(f"Dataset {dataset_id} is ready.")
    except Exception as e:
        logger.error(f"Failed to create/verify dataset {dataset_id}: {e}")
        raise

    # 2. Define External Table configuration
    table_ref = dataset_ref.table(table_id)
    table = bigquery.Table(table_ref)
    
    external_config = bigquery.ExternalConfig("CSV")
    external_config.source_uris = [gcs_uri]
    
    # Configure CSV parsing parameters
    external_config.options.skip_leading_rows = 1
    external_config.options.allow_quoted_newlines = True
    
    # Auto-detect schema for raw landing zone
    external_config.autodetect = True
    
    table.external_data_configuration = external_config
    
    logger.info(f"Creating external table {project_id}.{dataset_id}.{table_id} pointing to {gcs_uri}...")
    try:
        bq_client.create_table(table, exists_ok=True)
        logger.info(f"External table {dataset_id}.{table_id} created successfully.")
    except Exception as e:
        logger.error(f"Failed to create external table: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Ingest IBM customer churn data to GCP.")
    parser.add_argument("--project-id", required=True, help="GCP Project ID")
    parser.add_argument("--environment", required=True, choices=["dev", "prod"], help="Environment name")
    parser.add_argument("--csv-path", required=True, help="Path to local dataset CSV file")
    parser.add_argument("--skip-upload", action="store_true", help="Skip uploading CSV to GCS if already uploaded")
    
    args = parser.parse_args()
    
    bucket_name = f"churn-raw-{args.environment}-{args.project_id}"
    destination_blob_name = "raw_customer_churn.csv"
    
    if not args.skip_upload and not os.path.exists(args.csv_path):
        logger.error(f"Local file not found at {args.csv_path}")
        sys.exit(1)
        
    try:
        gcs_uri = f"gs://{bucket_name}/{destination_blob_name}"
        if not args.skip_upload:
            # Ingest to GCS
            gcs_uri = upload_to_gcs(
                local_file_path=args.csv_path,
                bucket_name=bucket_name,
                destination_blob_name=destination_blob_name,
                project_id=args.project_id
            )
        else:
            logger.info(f"Skipping GCS upload. Using existing GCS object at {gcs_uri}")
        
        # Create BigQuery Raw Layer (External Table)
        create_bq_external_table(
            project_id=args.project_id,
            gcs_uri=gcs_uri,
            dataset_id="churn_raw",
            table_id="telco_churn_raw"
        )
        logger.info("Day 2 Raw Ingestion Layer completed successfully!")
    except Exception as e:
        logger.critical(f"Ingestion pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
