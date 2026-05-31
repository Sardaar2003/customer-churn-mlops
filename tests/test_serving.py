"""
Unit tests for the FastAPI serving proxy layer.
Verifies payload validation, error responses, and health check routes.
"""

import sys
import os
import pytest
from fastapi.testclient import TestClient

# Add src/serving to system path to import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src/serving")))

from main import app, CustomerFeatures


@pytest.fixture
def client():
    """Provides a FastAPI test client instance."""
    # Set mock environment variables for test execution
    os.environ["PROJECT_ID"] = "mock-project-id"
    os.environ["ENDPOINT_ID"] = "mock-endpoint-id"
    os.environ["REGION"] = "us-central1"
    
    with TestClient(app) as test_client:
        yield test_client


def test_health_check_unconfigured(client):
    """Verifies health check output when the GCP clients aren't connected."""
    # Since the Vertex AI Client initialization will fail or mock variables are used,
    # the health check should return unhealthy/error or handle the exception cleanly.
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    # Can be unhealthy if Vertex SDK cannot authenticate under test variables, which is correct handling.
    assert data["status"] in ["healthy", "unhealthy"]


def test_validation_missing_fields(client):
    """Verifies that requests missing fields return a 422 Unprocessable Entity error."""
    # Empty payload
    response = client.post("/predict", json={})
    assert response.status_code == 422
    
    # Missing customerID
    payload_missing_id = {
        "features": {
            "is_male": 1,
            "senior_citizen": 0,
            "has_partner": 1,
            "has_dependents": 0,
            "tenure": 12,
            "contract_month_to_month": 1,
            "contract_one_year": 0,
            "contract_two_year": 0,
            "paperless_billing_enabled": 1,
            "pay_electronic_check": 1,
            "pay_mailed_check": 0,
            "pay_bank_transfer": 0,
            "pay_credit_card": 0,
            "internet_dsl": 1,
            "internet_fiber": 0,
            "internet_none": 0,
            "phone_service_active": 1,
            "multiple_lines_active": 0,
            "online_security_active": 1,
            "online_backup_active": 0,
            "device_protection_active": 0,
            "tech_support_active": 1,
            "streaming_tv_active": 0,
            "streaming_movies_active": 0,
            "monthly_charges": 64.8,
            "total_charges": 777.6,
            "monthly_to_total_charges_ratio": 0.083,
            "total_services_count": 3
        }
    }
    response = client.post("/predict", json=payload_missing_id)
    assert response.status_code == 422


def test_validation_out_of_bounds(client):
    """Verifies that out-of-bounds inputs (e.g. negative charges) fail validation."""
    payload_invalid = {
        "customer_id": "1234-ABCD",
        "features": {
            "is_male": 1,
            "senior_citizen": 0,
            "has_partner": 1,
            "has_dependents": 0,
            "tenure": -5,  # Out of bounds: must be >= 0
            "contract_month_to_month": 1,
            "contract_one_year": 0,
            "contract_two_year": 0,
            "paperless_billing_enabled": 1,
            "pay_electronic_check": 1,
            "pay_mailed_check": 0,
            "pay_bank_transfer": 0,
            "pay_credit_card": 0,
            "internet_dsl": 1,
            "internet_fiber": 0,
            "internet_none": 0,
            "phone_service_active": 1,
            "multiple_lines_active": 0,
            "online_security_active": 1,
            "online_backup_active": 0,
            "device_protection_active": 0,
            "tech_support_active": 1,
            "streaming_tv_active": 0,
            "streaming_movies_active": 0,
            "monthly_charges": -50.0,  # Out of bounds: must be >= 0.0
            "total_charges": 100.0,
            "monthly_to_total_charges_ratio": 0.5,
            "total_services_count": 3
        }
    }
    response = client.post("/predict", json=payload_invalid)
    assert response.status_code == 422


def test_customer_features_list_conversion():
    """Verifies features convert to standard list in correct dimensional order."""
    features = CustomerFeatures(
        is_male=1,
        senior_citizen=0,
        has_partner=1,
        has_dependents=0,
        tenure=12,
        contract_month_to_month=1,
        contract_one_year=0,
        contract_two_year=0,
        paperless_billing_enabled=1,
        pay_electronic_check=1,
        pay_mailed_check=0,
        pay_bank_transfer=0,
        pay_credit_card=0,
        internet_dsl=1,
        internet_fiber=0,
        internet_none=0,
        phone_service_active=1,
        multiple_lines_active=0,
        online_security_active=1,
        online_backup_active=0,
        device_protection_active=0,
        tech_support_active=1,
        streaming_tv_active=0,
        streaming_movies_active=0,
        monthly_charges=64.8,
        total_charges=777.6,
        monthly_to_total_charges_ratio=0.083,
        total_services_count=3
    )
    
    vec = features.to_list()
    assert len(vec) == 28
    assert vec[0] == 1.0  # is_male
    assert vec[4] == 12.0  # tenure
    assert vec[24] == 64.8  # monthly_charges
    assert vec[25] == 777.6  # total_charges
    assert vec[27] == 3.0  # total_services_count
