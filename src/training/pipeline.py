#!/usr/bin/env python3
"""
Vertex AI/Kubeflow Pipeline for IBM Customer Churn Prediction.
Defines modular components for data extraction, training with tuning,
evaluation, and registration in Vertex Model Registry.
"""

import argparse
import os
import sys
from typing import NamedTuple
from kfp import dsl
from kfp import compiler


# =========================================================================
# COMPONENT 1: Data Extraction & Train/Test Split
# =========================================================================
@dsl.component(
    base_image="python:3.9-slim",
    packages_to_install=[
        "google-cloud-bigquery",
        "pandas",
        "pyarrow",
        "db-dtypes",
        "scikit-learn",
        "google-cloud-storage"
    ]
)
def extract_data(
    project_id: str,
    feature_table: str,
    train_dataset: dsl.Output[dsl.Dataset],
    test_dataset: dsl.Output[dsl.Dataset],
    test_size: float = 0.2
):
    """Extracts features from BigQuery and splits into train/test sets."""
    import logging
    import os
    import pandas as pd
    from google.cloud import bigquery
    from sklearn.model_selection import train_test_split

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info(f"Connecting to BigQuery project {project_id}...")
    bq_client = bigquery.Client(project=project_id)
    
    query = f"SELECT * FROM `{feature_table}`"
    logger.info(f"Running query: {query}")
    df = bq_client.query(query).to_dataframe()
    logger.info(f"Extracted {df.shape[0]} rows and {df.shape[1]} columns.")

    # Split into train and test
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=42, stratify=df["label"])
    logger.info(f"Train size: {train_df.shape[0]}, Test size: {test_df.shape[0]}")

    # Save outputs as CSV artifacts
    try:
        os.makedirs(os.path.dirname(train_dataset.path), exist_ok=True)
        os.makedirs(os.path.dirname(test_dataset.path), exist_ok=True)
        
        train_df.to_csv(train_dataset.path, index=False)
        test_df.to_csv(test_dataset.path, index=False)
        logger.info("Datasets saved successfully via GCS FUSE.")
    except Exception as e:
        logger.warning(f"Failed to save datasets via FUSE ({e}). Uploading via GCS client...")
        from google.cloud import storage
        client = storage.Client()
        
        def upload_df_to_uri(df, uri, filename):
            if uri.startswith("gs://"):
                bucket_name = uri.split("/")[2]
                blob_name = "/".join(uri.split("/")[3:])
                bucket = client.bucket(bucket_name)
                blob = bucket.blob(blob_name)
                local_path = f"/tmp/{filename}"
                os.makedirs("/tmp", exist_ok=True)
                df.to_csv(local_path, index=False)
                blob.upload_from_filename(local_path)
                if os.path.exists(local_path):
                    os.remove(local_path)
                logger.info(f"Uploaded {filename} to {uri}")
        
        upload_df_to_uri(train_df, train_dataset.uri, "train_dataset.csv")
        upload_df_to_uri(test_df, test_dataset.uri, "test_dataset.csv")


# =========================================================================
# COMPONENT 2: Model Training & Hyperparameter Tuning
# =========================================================================
@dsl.component(
    base_image="python:3.9-slim",
    packages_to_install=[
        "pandas",
        "xgboost",
        "scikit-learn",
        "joblib",
        "google-cloud-storage"
    ]
)
def train_model(
    train_dataset: dsl.Input[dsl.Dataset],
    trained_model: dsl.Output[dsl.Model],
    n_iter_tuning: int = 10
):
    """Trains an XGBoost Model with RandomizedSearchCV hyperparameter tuning."""
    import logging
    import os
    import pandas as pd
    import xgboost as xgb
    from sklearn.model_selection import RandomizedSearchCV
    import joblib

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Load data
    logger.info(f"Loading training data from {train_dataset.path}...")
    try:
        df = pd.read_csv(train_dataset.path)
        logger.info("Successfully read training dataset via FUSE.")
    except Exception as e:
        logger.warning(f"Failed to read dataset from FUSE path ({e}). Downloading via GCS client...")
        from google.cloud import storage
        client = storage.Client()
        uri = train_dataset.uri
        if uri.startswith("gs://"):
            bucket_name = uri.split("/")[2]
            blob_name = "/".join(uri.split("/")[3:])
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(blob_name)
            local_path = "temp_train_dataset.csv"
            blob.download_to_filename(local_path)
            df = pd.read_csv(local_path)
            if os.path.exists(local_path):
                os.remove(local_path)
    
    # Drop customer ID (non-feature) and separate label
    X = df.drop(columns=["customer_id", "label"]).values
    y = df["label"].values

    logger.info("Initializing XGBoost classifier...")
    xgb_model = xgb.XGBClassifier(
        eval_metric="logloss",
        random_state=42
    )

    # Param grid for tuning
    param_distributions = {
        "n_estimators": [50, 100, 150, 200],
        "max_depth": [3, 4, 5, 6, 7],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 3, 5]
    }

    logger.info("Starting hyperparameter tuning using RandomizedSearchCV...")
    random_search = RandomizedSearchCV(
        estimator=xgb_model,
        param_distributions=param_distributions,
        n_iter=n_iter_tuning,
        scoring="roc_auc",
        cv=3,
        random_state=42,
        n_jobs=-1
    )
    
    random_search.fit(X, y)
    
    logger.info(f"Best Hyperparameters: {random_search.best_params_}")
    logger.info(f"Best ROC AUC Score: {random_search.best_score_:.4f}")

    # Export best model object
    best_estimator = random_search.best_estimator_
    local_model_path = "model.bst"
    best_estimator.save_model(local_model_path)

    # Save to KFP expected local path via FUSE
    try:
        os.makedirs(os.path.dirname(trained_model.path), exist_ok=True)
        best_estimator.save_model(trained_model.path)
        logger.info(f"Model saved to local FUSE path: {trained_model.path}")
    except Exception as e:
        logger.warning(f"Failed to write model to FUSE path ({e}). Proceeding via GCS client.")

    # Upload to GCS directly (to both the KFP URI and model.bst in the parent folder for Vertex Registry)
    from google.cloud import storage
    client = storage.Client()
    uri = trained_model.uri
    if uri.startswith("gs://"):
        bucket_name = uri.split("/")[2]
        blob_name_kfp = "/".join(uri.split("/")[3:])
        parent_blob_dir = "/".join(uri.split("/")[3:-1])
        blob_name_vertex = f"{parent_blob_dir}/model.bst" if parent_blob_dir else "model.bst"

        bucket = client.bucket(bucket_name)
        
        # 1. Upload to KFP uri
        blob_kfp = bucket.blob(blob_name_kfp)
        blob_kfp.upload_from_filename(local_model_path)
        logger.info(f"Uploaded model to KFP URI: {uri}")

        # 2. Upload to model.bst uri for Vertex AI serving compatibility
        blob_vertex = bucket.blob(blob_name_vertex)
        blob_vertex.upload_from_filename(local_model_path)
        logger.info(f"Uploaded model to Vertex serving URI: gs://{bucket_name}/{blob_name_vertex}")
        
    if os.path.exists(local_model_path):
        os.remove(local_model_path)


# =========================================================================
# COMPONENT 3: Model Evaluation
# =========================================================================
@dsl.component(
    base_image="python:3.9-slim",
    packages_to_install=[
        "pandas",
        "xgboost",
        "scikit-learn",
        "joblib",
        "google-cloud-storage"
    ]
)
def evaluate_model(
    test_dataset: dsl.Input[dsl.Dataset],
    trained_model: dsl.Input[dsl.Model],
    metrics: dsl.Output[dsl.Metrics],
    metric_threshold: float = 0.8
) -> NamedTuple("Outputs", [("deploy_decision", bool), ("auc", float)]):
    """Evaluates the model on test data, registers metrics, and checks threshold."""
    import logging
    import pandas as pd
    import joblib
    from sklearn.metrics import precision_score, recall_score, roc_auc_score, f1_score
    import collections
    import os

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Load test dataset
    logger.info(f"Loading test data from {test_dataset.path}...")
    try:
        df = pd.read_csv(test_dataset.path)
        logger.info("Successfully read test data via FUSE.")
    except Exception as e:
        logger.warning(f"Failed to read test data from FUSE path ({e}). Downloading via GCS client...")
        from google.cloud import storage
        client = storage.Client()
        uri = test_dataset.uri
        if uri.startswith("gs://"):
            bucket_name = uri.split("/")[2]
            blob_name = "/".join(uri.split("/")[3:])
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(blob_name)
            local_path = "temp_test_dataset.csv"
            blob.download_to_filename(local_path)
            df = pd.read_csv(local_path)
            if os.path.exists(local_path):
                os.remove(local_path)

    X = df.drop(columns=["customer_id", "label"])
    y = df["label"]

    # Load model
    logger.info(f"Loading model from {trained_model.path}...")
    import xgboost as xgb
    model = xgb.XGBClassifier()
    try:
        model.load_model(trained_model.path)
        logger.info("Successfully loaded model via FUSE.")
    except Exception as e:
        logger.warning(f"Failed to load model from FUSE path ({e}). Downloading via GCS client...")
        from google.cloud import storage
        client = storage.Client()
        uri = trained_model.uri
        if uri.startswith("gs://"):
            bucket_name = uri.split("/")[2]
            blob_name = "/".join(uri.split("/")[3:])
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(blob_name)
            local_path = "temp_model.bst"
            blob.download_to_filename(local_path)
            model.load_model(local_path)
            if os.path.exists(local_path):
                os.remove(local_path)

    # Predict
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    # Calculate metrics
    precision = float(precision_score(y, preds))
    recall = float(recall_score(y, preds))
    f1 = float(f1_score(y, preds))
    auc = float(roc_auc_score(y, probs))

    logger.info(f"Evaluation Metrics - AUC: {auc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

    # Register KFP metrics
    metrics.log_metric("auc", auc)
    metrics.log_metric("precision", precision)
    metrics.log_metric("recall", recall)
    metrics.log_metric("f1_score", f1)

    deploy_decision = bool(auc >= metric_threshold)
    logger.info(f"Deploy decision: {deploy_decision} (Threshold: {metric_threshold})")

    outputs = collections.namedtuple("Outputs", ["deploy_decision", "auc"])
    return outputs(deploy_decision, auc)


# =========================================================================
# COMPONENT 4: Model Registration
# =========================================================================
@dsl.component(
    base_image="python:3.9-slim",
    packages_to_install=[
        "google-cloud-aiplatform",
        "joblib",
        "scikit-learn",
        "xgboost"
    ]
)
def register_model(
    project_id: str,
    region: str,
    model_name: str,
    trained_model: dsl.Input[dsl.Model],
    auc: float,
    serving_container_image: str = "us-docker.pkg.dev/vertex-ai/prediction/xgboost-cpu.2-0:latest"
):
    """Registers the trained model in Vertex AI Model Registry."""
    import logging
    import os
    from google.cloud import aiplatform

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info(f"Initializing Vertex AI SDK for project {project_id} in {region}...")
    aiplatform.init(project=project_id, location=region)

    # Derive GCS directory path directly from trained_model.uri to bypass FUSE
    uri = trained_model.uri
    if uri.startswith("gs://"):
        bucket_name = uri.split("/")[2]
        parent_blob_dir = "/".join(uri.split("/")[3:-1])
        gcs_model_dir = f"gs://{bucket_name}/{parent_blob_dir}"
    else:
        gcs_model_dir = os.path.dirname(trained_model.path)
        
    logger.info(f"Artifact URI to upload: {gcs_model_dir}")
    
    xgboost_container = serving_container_image

    logger.info(f"Uploading model {model_name} to Model Registry...")
    registered_model = aiplatform.Model.upload(
        display_name=model_name,
        artifact_uri=gcs_model_dir,
        serving_container_image_uri=xgboost_container,
        labels={
            "framework": "xgboost",
            "eval_auc": str(round(auc, 4)).replace(".", "_")
        }
    )

    logger.info(f"Model registered successfully. ID: {registered_model.resource_name}")


# =========================================================================
# PIPELINE DEFINITION
# =========================================================================
@dsl.pipeline(
    name="customer-churn-training-pipeline",
    description="End-to-end churn prediction training pipeline"
)
def churn_pipeline(
    project_id: str,
    region: str,
    feature_table: str,
    model_name: str,
    metric_threshold: float = 0.8,
    n_iter_tuning: int = 10
):
    # 1. Extraction
    extract_task = extract_data(
        project_id=project_id,
        feature_table=feature_table,
        test_size=0.2
    )
    extract_task.set_caching_options(False)

    # 2. Training (Tuning)
    train_task = train_model(
        train_dataset=extract_task.outputs["train_dataset"],
        n_iter_tuning=n_iter_tuning
    )
    train_task.set_caching_options(False)

    # 3. Evaluation
    eval_task = evaluate_model(
        test_dataset=extract_task.outputs["test_dataset"],
        trained_model=train_task.outputs["trained_model"],
        metric_threshold=metric_threshold
    )
    eval_task.set_caching_options(False)

    # 4. Conditional Registration
    with dsl.Condition(
        eval_task.outputs["deploy_decision"] == True,
        name="Deploy-Threshold-Passed"
    ):
        register_task = register_model(
            project_id=project_id,
            region=region,
            model_name=model_name,
            trained_model=train_task.outputs["trained_model"],
            auc=eval_task.outputs["auc"]
        )
        register_task.set_caching_options(False)


def compile_pipeline(output_path: str = "churn_training_pipeline.json"):
    """Compiles the Kubeflow Pipeline definition to a JSON file."""
    compiler.Compiler().compile(
        pipeline_func=churn_pipeline,
        package_path=output_path
    )
    print(f"Pipeline compiled successfully to {output_path}")


if __name__ == "__main__":
    compile_pipeline()
