#!/usr/bin/env python3
"""
FastAPI Model Serving Proxy Server.
Validates input payloads, calls the Vertex AI Endpoint, and returns churn predictions.
"""

import logging
import os
import sys
import time
from typing import List
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
from google.cloud import aiplatform

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Load config from environment variables
PROJECT_ID = os.getenv("PROJECT_ID")
REGION = os.getenv("REGION", "us-central1")
ENDPOINT_ID = os.getenv("ENDPOINT_ID")

# Initialize Vertex AI Endpoint client lazily
endpoint_client = None

def get_endpoint_client():
    global endpoint_client
    if endpoint_client is None:
        if not PROJECT_ID or not ENDPOINT_ID:
            logger.error("PROJECT_ID or ENDPOINT_ID env variables are missing!")
            raise RuntimeError("Server is misconfigured: Missing PROJECT_ID or ENDPOINT_ID")
        
        logger.info(f"Connecting to Vertex AI Endpoint: projects/{PROJECT_ID}/locations/{REGION}/endpoints/{ENDPOINT_ID}")
        endpoint_client = aiplatform.Endpoint(
            endpoint_name=f"projects/{PROJECT_ID}/locations/{REGION}/endpoints/{ENDPOINT_ID}"
        )
    return endpoint_client


# FastAPI App
app = FastAPI(
    title="Customer Churn Prediction API",
    description="REST API proxy for Vertex AI churn prediction endpoints.",
    version="1.0.0"
)


# --- Pydantic Data Schemas ---

class CustomerFeatures(BaseModel):
    """Pydantic model representing the 28 engineered features expected by the ML model."""
    is_male: int = Field(..., ge=0, le=1, description="Binary flag for male customer")
    senior_citizen: int = Field(..., ge=0, le=1, description="Binary flag for senior citizen status")
    has_partner: int = Field(..., ge=0, le=1, description="Binary flag for partner status")
    has_dependents: int = Field(..., ge=0, le=1, description="Binary flag for dependents status")
    tenure: int = Field(..., ge=0, description="Months customer has stayed with company")
    contract_month_to_month: int = Field(..., ge=0, le=1, description="One-hot contract Month-to-month")
    contract_one_year: int = Field(..., ge=0, le=1, description="One-hot contract One year")
    contract_two_year: int = Field(..., ge=0, le=1, description="One-hot contract Two year")
    paperless_billing_enabled: int = Field(..., ge=0, le=1, description="Binary flag for paperless billing")
    pay_electronic_check: int = Field(..., ge=0, le=1, description="One-hot payment Method Electronic check")
    pay_mailed_check: int = Field(..., ge=0, le=1, description="One-hot payment Method Mailed check")
    pay_bank_transfer: int = Field(..., ge=0, le=1, description="One-hot payment Method Bank transfer (automatic)")
    pay_credit_card: int = Field(..., ge=0, le=1, description="One-hot payment Method Credit card (automatic)")
    internet_dsl: int = Field(..., ge=0, le=1, description="One-hot internet Service DSL")
    internet_fiber: int = Field(..., ge=0, le=1, description="One-hot internet Service Fiber optic")
    internet_none: int = Field(..., ge=0, le=1, description="One-hot internet Service No")
    phone_service_active: int = Field(..., ge=0, le=1, description="Binary phone service active")
    multiple_lines_active: int = Field(..., ge=0, le=1, description="Binary multiple lines active")
    online_security_active: int = Field(..., ge=0, le=1, description="Binary online security active")
    online_backup_active: int = Field(..., ge=0, le=1, description="Binary online backup active")
    device_protection_active: int = Field(..., ge=0, le=1, description="Binary device protection active")
    tech_support_active: int = Field(..., ge=0, le=1, description="Binary tech support active")
    streaming_tv_active: int = Field(..., ge=0, le=1, description="Binary streaming TV active")
    streaming_movies_active: int = Field(..., ge=0, le=1, description="Binary streaming movies active")
    monthly_charges: float = Field(..., ge=0.0, description="Monthly charges amount")
    total_charges: float = Field(..., ge=0.0, description="Total charges amount")
    monthly_to_total_charges_ratio: float = Field(..., ge=0.0, description="Ratio of monthly to total charges")
    total_services_count: int = Field(..., ge=0, le=8, description="Total active services counts")

    def to_list(self) -> List[float]:
        """Convert fields to a flat list in the exact order required by the model."""
        return [
            float(self.is_male),
            float(self.senior_citizen),
            float(self.has_partner),
            float(self.has_dependents),
            float(self.tenure),
            float(self.contract_month_to_month),
            float(self.contract_one_year),
            float(self.contract_two_year),
            float(self.paperless_billing_enabled),
            float(self.pay_electronic_check),
            float(self.pay_mailed_check),
            float(self.pay_bank_transfer),
            float(self.pay_credit_card),
            float(self.internet_dsl),
            float(self.internet_fiber),
            float(self.internet_none),
            float(self.phone_service_active),
            float(self.multiple_lines_active),
            float(self.online_security_active),
            float(self.online_backup_active),
            float(self.device_protection_active),
            float(self.tech_support_active),
            float(self.streaming_tv_active),
            float(self.streaming_movies_active),
            self.monthly_charges,
            self.total_charges,
            self.monthly_to_total_charges_ratio,
            float(self.total_services_count)
        ]


class SinglePredictionRequest(BaseModel):
    customer_id: str = Field(..., description="Unique customer identification ID")
    features: CustomerFeatures


class BatchPredictionRequest(BaseModel):
    requests: List[SinglePredictionRequest]


class PredictionResult(BaseModel):
    customer_id: str
    churn_probability: float
    churn_prediction: int = Field(description="Binary classification prediction: 1 = Churn, 0 = Stay")


class PredictionResponse(BaseModel):
    results: List[PredictionResult]
    latency_ms: float


# --- API Routes ---

@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    """Liveness and readiness health check probe endpoint."""
    try:
        # Check environment variables
        if not PROJECT_ID or not ENDPOINT_ID:
            return {"status": "unhealthy", "reason": "Environment variables PROJECT_ID or ENDPOINT_ID not configured."}
        
        # Verify Vertex client can initialize
        get_endpoint_client()
        return {"status": "healthy"}
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"status": "unhealthy", "reason": str(e)}


@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict_single(request: SinglePredictionRequest):
    """Executes churn prediction for a single customer."""
    start_time = time.time()
    
    try:
        client = get_endpoint_client()
        
        # Convert request to instances format for Vertex (list of lists)
        feature_vector = request.features.to_list()
        
        logger.info(f"Sending prediction request for customer {request.customer_id} to Vertex AI...")
        # Vertex prediction call
        response = client.predict(instances=[feature_vector])
        
        # Parse predictions returned from Vertex AI.
        # Prebuilt containers return a dict or list structure: response.predictions
        # E.g. predictions might be a list of lists: [[0.85, 0.15]] or a list of probabilities: [0.15]
        predictions = response.predictions
        logger.info(f"Received response from Vertex AI: {predictions}")
        
        # Parse prediction score
        # For sklearn model, predictions might contain classification class or probability.
        # If model.predict_proba was returned, it would have two floats. We assume list of floats.
        pred_val = predictions[0]
        
        # Handle cases depending on standard scikit-learn container return structures:
        # If it returns class directly, or array of probabilities.
        if isinstance(pred_val, list):
            # Probability list: [prob_0, prob_1]
            churn_prob = float(pred_val[1]) if len(pred_val) > 1 else float(pred_val[0])
        else:
            churn_prob = float(pred_val)
            
        churn_pred = 1 if churn_prob >= 0.5 else 0

        latency = (time.time() - start_time) * 1000
        
        result = PredictionResult(
            customer_id=request.customer_id,
            churn_probability=churn_prob,
            churn_prediction=churn_pred
        )
        
        return PredictionResponse(results=[result], latency_ms=round(latency, 2))

    except Exception as e:
        logger.error(f"Prediction failed for customer {request.customer_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal prediction server error: {str(e)}"
        )


@app.post("/predict/batch", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict_batch(request: BatchPredictionRequest):
    """Executes churn predictions for a batch of customers."""
    start_time = time.time()
    
    if not request.requests:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Batch request list cannot be empty."
        )
        
    try:
        client = get_endpoint_client()
        
        # Prepare list of feature vectors
        instances = [req.features.to_list() for req in request.requests]
        customer_ids = [req.customer_id for req in request.requests]
        
        logger.info(f"Sending batch prediction request for {len(instances)} customers to Vertex AI...")
        response = client.predict(instances=instances)
        
        predictions = response.predictions
        logger.info(f"Received batch response from Vertex AI of length {len(predictions)}")
        
        results = []
        for idx, pred_val in enumerate(predictions):
            if isinstance(pred_val, list):
                churn_prob = float(pred_val[1]) if len(pred_val) > 1 else float(pred_val[0])
            else:
                churn_prob = float(pred_val)
                
            churn_pred = 1 if churn_prob >= 0.5 else 0
            
            results.append(PredictionResult(
                customer_id=customer_ids[idx],
                churn_probability=churn_prob,
                churn_prediction=churn_pred
            ))
            
        latency = (time.time() - start_time) * 1000
        return PredictionResponse(results=results, latency_ms=round(latency, 2))

    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal batch prediction server error: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    # Default port for Cloud Run is 8080
    port = int(os.getenv("PORT", 8080))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
