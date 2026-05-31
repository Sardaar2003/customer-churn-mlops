#!/usr/bin/env python3
"""
Model Deployment Script for Vertex AI.
Creates an Endpoint and deploys the registered Churn Prediction model to it.
"""

import argparse
import logging
import sys
from google.cloud import aiplatform

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


def deploy_model_to_endpoint(
    project_id: str,
    region: str,
    model_name: str,
    endpoint_name: str,
    machine_type: str = "n1-standard-2",
    min_replica_count: int = 1,
    max_replica_count: int = 3
) -> None:
    """Deploys a model from the registry to a highly available Vertex AI Endpoint.

    Args:
        project_id (str): GCP Project ID.
        region (str): GCP region.
        model_name (str): The model display name in the registry.
        endpoint_name (str): The target endpoint display name.
        machine_type (str): GCE machine type for serving.
        min_replica_count (int): Minimum replicas for autoscaling.
        max_replica_count (int): Maximum replicas for autoscaling.
    """
    logger.info(f"Initializing Vertex AI SDK for project {project_id} in {region}...")
    aiplatform.init(project=project_id, location=region)

    # 1. Fetch the Model from Registry
    logger.info(f"Searching for registered model: {model_name}...")
    models = aiplatform.Model.list(filter=f'display_name="{model_name}"')
    if not models:
        logger.error(f"No model found with name '{model_name}' in registry.")
        raise ValueError(f"Model {model_name} not found.")
    
    # Retrieve the latest uploaded model
    target_model = models[0]
    logger.info(f"Found model: {target_model.resource_name} (ID: {target_model.name})")

    # 2. Check if Endpoint already exists, otherwise create it
    logger.info(f"Checking if endpoint '{endpoint_name}' exists...")
    endpoints = aiplatform.Endpoint.list(filter=f'display_name="{endpoint_name}"')
    
    if endpoints:
        endpoint = endpoints[0]
        logger.info(f"Reusing existing Endpoint: {endpoint.resource_name}")
    else:
        logger.info(f"Creating new Endpoint '{endpoint_name}'...")
        endpoint = aiplatform.Endpoint.create(
            display_name=endpoint_name,
            project=project_id,
            location=region
        )
        logger.info(f"Endpoint created: {endpoint.resource_name}")

    # 3. Deploy the model to the endpoint
    logger.info(f"Deploying model to endpoint with machine_type={machine_type}, min_replicas={min_replica_count}, max_replicas={max_replica_count}...")
    
    # This will deploy the model and assign 100% traffic to it
    model_deployment = endpoint.deploy(
        model=target_model,
        deployed_model_display_name=f"{model_name}-deployed",
        machine_type=machine_type,
        min_replica_count=min_replica_count,
        max_replica_count=max_replica_count,
        traffic_split={"0": 100}
    )
    
    logger.info(f"Model deployed successfully! Endpoint URL: {endpoint.resource_name}")


def main():
    parser = argparse.ArgumentParser(description="Deploy registered model to Vertex AI Endpoint.")
    parser.add_argument("--project-id", required=True, help="GCP Project ID")
    parser.add_argument("--region", default="us-central1", help="GCP Region")
    parser.add_argument("--model-name", default="customer-churn-model", help="Registered model name")
    parser.add_argument("--endpoint-name", default="customer-churn-endpoint", help="Vertex AI Endpoint name")
    parser.add_argument("--machine-type", default="n1-standard-2", help="Machine type for deployment")
    parser.add_argument("--min-replicas", type=int, default=1, help="Min replica count")
    parser.add_argument("--max-replicas", type=int, default=3, help="Max replica count")

    args = parser.parse_args()

    try:
        deploy_model_to_endpoint(
            project_id=args.project_id,
            region=args.region,
            model_name=args.model_name,
            endpoint_name=args.endpoint_name,
            machine_type=args.machine_type,
            min_replica_count=args.min_replicas,
            max_replica_count=args.max_replicas
        )
        logger.info("Model deployment completed successfully.")
    except Exception as e:
        logger.critical(f"Deployment failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
