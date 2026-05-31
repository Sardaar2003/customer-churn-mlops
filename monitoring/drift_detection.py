#!/usr/bin/env python3
"""
Data Drift Detection & Retraining Trigger.
Compares production feature distributions against baseline data and triggers Vertex AI pipeline retraining.
"""

import argparse
import logging
import sys
import numpy as np
import pandas as pd
from scipy import stats
from google.cloud import bigquery
from google.cloud import aiplatform

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def fetch_baseline_data(project_id: str, feature_table: str) -> pd.DataFrame:
    """Fetches baseline training features from BigQuery."""
    logger.info(f"Fetching baseline data from {feature_table}...")
    bq_client = bigquery.Client(project=project_id)
    
    # We fetch a sample of numeric columns (e.g. tenure, monthly_charges)
    query = f"""
        SELECT tenure, monthly_charges, total_charges 
        FROM `{feature_table}`
    """
    df = bq_client.query(query).to_dataframe()
    logger.info(f"Retrieved {df.shape[0]} baseline rows.")
    return df


def fetch_production_data(project_id: str, minutes_back: int = 1440) -> pd.DataFrame:
    """Simulates/fetches recent production inference data from BigQuery request logs.

    In a production system, Cloud Run logs are routed to a BigQuery table (e.g. churn_raw.inference_logs).
    Here we simulate or query this table. If it doesn't exist, we generate mock drifted data for demonstration.
    """
    bq_client = bigquery.Client(project=project_id)
    query = f"""
        SELECT tenure, monthly_charges, total_charges 
        FROM `{project_id}.churn_features.telco_churn_features` 
        LIMIT 500
    """
    try:
        logger.info("Attempting to query production logs in BigQuery...")
        df = bq_client.query(query).to_dataframe()
        logger.info(f"Retrieved {df.shape[0]} production rows.")
        return df
    except Exception as e:
        logger.warning(f"Could not query production logs table ({e}). Falling back to simulated drifted data.")
        
        # Simulating drift: we shift the mean of monthly_charges and tenure downward
        np.random.seed(42)
        n_samples = 500
        sim_data = pd.DataFrame({
            "tenure": np.random.poisson(lam=18, size=n_samples), # Shorter tenure (drifted)
            "monthly_charges": np.random.normal(loc=85.0, scale=15.0, size=n_samples), # Higher charges (drifted)
            "total_charges": np.random.normal(loc=1500.0, scale=800.0, size=n_samples)
        })
        return sim_data


def check_distribution_drift(
    baseline_df: pd.DataFrame, 
    production_df: pd.DataFrame, 
    threshold: float = 0.05
) -> bool:
    """Performs Kolmogorov-Smirnov test on numerical features to identify data drift.

    Args:
        baseline_df (pd.DataFrame): Historical baseline features.
        production_df (pd.DataFrame): Recent production inference data.
        threshold (float): Alpha value (p-value threshold) for statistical significance.

    Returns:
        bool: True if drift is detected in at least one feature, otherwise False.
    """
    logger.info("Starting Kolmogorov-Smirnov (KS) test for data drift...")
    drift_detected = False
    
    numeric_features = ["tenure", "monthly_charges", "total_charges"]
    
    for feature in numeric_features:
        base_series = baseline_df[feature].dropna()
        prod_series = production_df[feature].dropna()
        
        # KS-Test
        ks_stat, p_value = stats.ks_2samp(base_series, prod_series)
        logger.info(f"Feature '{feature}': KS Statistic = {ks_stat:.4f}, p-value = {p_value:.4g}")
        
        # If p-value is lower than our significance level, reject the null hypothesis (distributions differ)
        if p_value < threshold:
            logger.warning(f"!!! DATA DRIFT DETECTED on feature '{feature}' (p-value {p_value:.4g} < {threshold}) !!!")
            drift_detected = True
            
    if not drift_detected:
        logger.info("No significant data drift detected. All feature distributions are stable.")
        
    return drift_detected


def trigger_pipeline_retraining(
    project_id: str, 
    region: str, 
    pipeline_json_path: str,
    pipeline_root: str
) -> None:
    """Triggers Vertex AI Pipeline execution to retrain the model."""
    logger.info(f"Initializing Vertex AI SDK to trigger pipeline in {region}...")
    aiplatform.init(project=project_id, location=region)
    
    pipeline_name = "customer-churn-training-pipeline"
    logger.info(f"Submitting job for pipeline definition: {pipeline_json_path}...")
    
    job = aiplatform.PipelineJob(
        display_name=f"churn-retraining-drift-triggered",
        template_path=pipeline_json_path,
        pipeline_root=pipeline_root,
        parameter_values={
            "project_id": project_id,
            "region": region,
            "feature_table": f"{project_id}.churn_features.telco_churn_features",
            "model_name": "customer-churn-model",
            "metric_threshold": 0.8,
            "n_iter_tuning": 15
        },
        enable_caching=False
    )
    
    job.submit(service_account=f"sa-churn-pipeline@{project_id}.iam.gserviceaccount.com")
    logger.info(f"Retraining job submitted successfully: {job.resource_name}")


def main():
    parser = argparse.ArgumentParser(description="Monitor data drift and trigger Vertex AI retraining.")
    parser.add_argument("--project-id", required=True, help="GCP Project ID")
    parser.add_argument("--region", default="us-central1", help="GCP region")
    parser.add_argument("--feature-table", required=True, help="BQ feature table to compare (baseline)")
    parser.add_argument("--pipeline-json", default="churn_training_pipeline.json", help="Path to compiled pipeline JSON file")
    parser.add_argument("--pipeline-root-bucket", required=True, help="GCS bucket name for Vertex AI artifacts (e.g. churn-vertex-artifacts-dev-project)")
    parser.add_argument("--significance-level", type=float, default=0.05, help="KS-test alpha threshold")

    args = parser.parse_args()

    try:
        # 1. Fetch data
        baseline_df = fetch_baseline_data(args.project_id, args.feature_table)
        production_df = fetch_production_data(args.project_id)
        
        # 2. Check drift
        drift_found = check_distribution_drift(
            baseline_df=baseline_df,
            production_df=production_df,
            threshold=args.significance_level
        )
        
        # 3. Trigger Retraining if drift detected
        if drift_found:
            pipeline_root = f"gs://{args.pipeline_root_bucket}/pipeline_root"
            trigger_pipeline_retraining(
                project_id=args.project_id,
                region=args.region,
                pipeline_json_path=args.pipeline_json,
                pipeline_root=pipeline_root
            )
        else:
            logger.info("Drift check completed. No actions needed.")
            
    except Exception as e:
        logger.critical(f"Drift monitoring agent failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
