# Production Customer Churn Prediction Platform on GCP

An enterprise-grade MLOps platform designed to predict customer churn using the IBM Telco Churn Dataset. Built entirely on Google Cloud Platform (GCP) with Terraform Infrastructure as Code (IaC), Vertex AI ML pipelines, FastAPI REST proxy endpoints, and automated CI/CD workflows.

---

## 1. System Architecture

```mermaid
graph TD
    subgraph "Data Layer"
        A[CSV Dataset] -->|ingest_churn.py| B[GCS Raw Bucket]
        B -->|BigQuery External Table| C[Raw Layer: churn_raw.telco_churn_raw]
        C -->|SQL cleanup / Cast| D[Curated Layer: churn_curated.telco_churn_validated]
        D -->|SQL one-hot & metrics| E[Feature Layer: churn_features.telco_churn_features]
    end

    subgraph "Training Pipeline (Vertex AI Pipelines)"
        E -->|extract_data| F[Train/Test Split Sets]
        F -->|train_model| G[XGBoost Hyperparameter Tuning]
        G -->|evaluate_model| H{Threshold Gate: AUC >= 0.8}
        H -->|Passes| I["Model Registry (model.bst)"]
    end

    subgraph "Serving Layer"
        I -->|deploy_to_endpoint.py| J[Vertex AI Endpoint]
        K[Client App] -->|REST Payload| L[Cloud Run FastAPI Proxy]
        L -->|Validate Pydantic & Route| J
        J -->|Prediction Probability| L
        L -->|Return JSON| K
    end

    subgraph "Monitoring Loop"
        M[Drift Detection Agent] -->|Reads| E
        M -->|Compares| L
        M -->|KS-Test: Drift Detected| N[Trigger Pipeline Retraining]
        N -->|Run Pipeline| F
    end
```

---

## 2. Directory Layout

```
.
├── .github/
│   └── workflows/
│       ├── lint-test.yml                 # CI: Code formatting, linting, unit testing
│       └── deploy.yml                    # CD: Production Terraform apply, Cloud Build & Deploy
├── terraform/
│   ├── modules/
│   │   └── core/                         # Core module (GCS, Artifact Registry, IAM SAs)
│   │       ├── main.tf
│   │       ├── variables.tf
│   │       └── outputs.tf
│   └── environments/
│       ├── dev/                          # Developer sandbox environment configuration
│       │   ├── main.tf
│       │   ├── variables.tf
│       │   ├── outputs.tf
│       │   └── terraform.tfvars
│       └── prod/                         # Production environment configuration
│           ├── main.tf
│           ├── variables.tf
│           ├── outputs.tf
│           └── terraform.tfvars
├── src/
│   ├── data_engineering/                 # BigQuery ingestion and transformation scripts
│   │   ├── ingest_churn.py
│   │   ├── features.sql
│   │   └── run_data_pipeline.py
│   ├── training/                         # Vertex AI Kubeflow Pipeline orchestration
│   │   └── pipeline.py
│   └── serving/                          # Containerized FastAPI serving proxy
│       ├── main.py
│       ├── requirements.txt
│       ├── Dockerfile
│       └── deploy_to_endpoint.py
├── monitoring/                           # Observability dashboard configs & drift agents
│   ├── dashboards.json
│   └── drift_detection.py
├── tests/                                # Unit and integration test coverage
│   └── test_serving.py
├── requirements-dev.txt                  # Python dependencies for local development
└── WA_Fn-UseC_-Telco-Customer-Churn.csv  # IBM customer dataset
```

---

## 3. Quickstart & Deployment Instructions

### Prerequisite Setup
Ensure your local terminal is authenticated to GCP:
```bash
gcloud auth login
gcloud auth application-default login
```

### Step 1: Provision Infrastructure (Terraform)
Navigate to the target environment directory and initialize/apply Terraform configurations:
```bash
cd terraform/environments/dev
terraform init
terraform plan
terraform apply -auto-approve
```
*Note: Make sure to edit the `terraform.tfvars` file to substitute your actual GCP Project ID.*

### Step 2: Set Up Local Environment & Install Dependencies
Create a virtual environment and install the development dependencies:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -r src/serving/requirements.txt
```

### Step 3: Run Data Ingestion & Transformations
Ingest the IBM Customer Churn CSV dataset to GCS and build the raw external table:
```bash
python src/data_engineering/ingest_churn.py \
  --project-id YOUR_PROJECT_ID \
  --environment dev \
  --csv-path WA_Fn-UseC_-Telco-Customer-Churn.csv
```
Run the BigQuery transformation pipeline to clean, validate, and extract features:
```bash
python src/data_engineering/run_data_pipeline.py \
  --project-id YOUR_PROJECT_ID \
  --sql-path src/data_engineering/features.sql
```

### Step 4: Compile & Run the Vertex AI Pipeline
Compile the Kubeflow Pipeline definition to a JSON payload file:
```bash
python src/training/pipeline.py
```
This generates `churn_training_pipeline.json` in the working directory, which can be uploaded to Vertex AI Pipelines or triggered using:
```bash
python -c "
from google.cloud import aiplatform
aiplatform.init(project='YOUR_PROJECT_ID', location='us-central1')
job = aiplatform.PipelineJob(
    display_name='manual-churn-run',
    template_path='churn_training_pipeline.json',
    pipeline_root='gs://churn-vertex-artifacts-dev-YOUR_PROJECT_ID/pipeline_root',
    parameter_values={
        'project_id': 'YOUR_PROJECT_ID',
        'region': 'us-central1',
        'feature_table': 'YOUR_PROJECT_ID.churn_features.telco_churn_features',
        'model_name': 'customer-churn-model'
    },
    enable_caching=False
)
job.submit(service_account='sa-churn-pipeline@YOUR_PROJECT_ID.iam.gserviceaccount.com')
"
```

### Step 5: Deploy the Model to Endpoint
Deploy the registered model from the Model Registry to a Vertex AI serving Endpoint:
```bash
python src/serving/deploy_to_endpoint.py \
  --project-id YOUR_PROJECT_ID \
  --region us-central1 \
  --model-name customer-churn-model \
  --endpoint-name customer-churn-endpoint
```

### Step 6: Serve the API Locally (FastAPI)
Run the FastAPI application locally for testing:
```bash
export PROJECT_ID="YOUR_PROJECT_ID"
export ENDPOINT_ID="YOUR_VERTEX_ENDPOINT_ID"
export REGION="us-central1"
python src/serving/main.py
```

---

## 4. API Usage Examples

The FastAPI service exposes a REST interface on port `8080`.

### Health Check Probe
Verify that the server and GCP client connections are healthy:
```bash
curl -X GET http://localhost:8080/health
```

### Run Single Customer Prediction
Send customer records to predict the likelihood of churning.

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "7590-VHVEG",
    "features": {
      "is_male": 0,
      "senior_citizen": 0,
      "has_partner": 1,
      "has_dependents": 0,
      "tenure": 1,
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
      "phone_service_active": 0,
      "multiple_lines_active": 0,
      "online_security_active": 0,
      "online_backup_active": 1,
      "device_protection_active": 0,
      "tech_support_active": 0,
      "streaming_tv_active": 0,
      "streaming_movies_active": 0,
      "monthly_charges": 29.85,
      "total_charges": 29.85,
      "monthly_to_total_charges_ratio": 1.0,
      "total_services_count": 1
    }
  }'
```

**Expected Response**:
```json
{
  "results": [
    {
      "customer_id": "7590-VHVEG",
      "churn_probability": 0.584,
      "churn_prediction": 1
    }
  ],
  "latency_ms": 23.4
}
```

### Run Batch Predictions
Execute predictions for multiple customers in a single batch call:
```bash
curl -X POST http://localhost:8080/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "requests": [
      {
        "customer_id": "5575-GNVDE",
        "features": {
          "is_male": 1, "senior_citizen": 0, "has_partner": 0, "has_dependents": 0, "tenure": 34,
          "contract_month_to_month": 0, "contract_one_year": 1, "contract_two_year": 0,
          "paperless_billing_enabled": 0, "pay_electronic_check": 0, "pay_mailed_check": 1,
          "pay_bank_transfer": 0, "pay_credit_card": 0, "internet_dsl": 1, "internet_fiber": 0,
          "internet_none": 0, "phone_service_active": 1, "multiple_lines_active": 0,
          "online_security_active": 1, "online_backup_active": 0, "device_protection_active": 1,
          "tech_support_active": 0, "streaming_tv_active": 0, "streaming_movies_active": 0,
          "monthly_charges": 56.95, "total_charges": 1889.5, "monthly_to_total_charges_ratio": 0.03,
          "total_services_count": 3
        }
      },
      {
        "customer_id": "3668-QPYBK",
        "features": {
          "is_male": 1, "senior_citizen": 0, "has_partner": 0, "has_dependents": 0, "tenure": 2,
          "contract_month_to_month": 1, "contract_one_year": 0, "contract_two_year": 0,
          "paperless_billing_enabled": 1, "pay_electronic_check": 0, "pay_mailed_check": 1,
          "pay_bank_transfer": 0, "pay_credit_card": 0, "internet_dsl": 1, "internet_fiber": 0,
          "internet_none": 0, "phone_service_active": 1, "multiple_lines_active": 0,
          "online_security_active": 1, "online_backup_active": 1, "device_protection_active": 0,
          "tech_support_active": 0, "streaming_tv_active": 0, "streaming_movies_active": 0,
          "monthly_charges": 53.85, "total_charges": 108.15, "monthly_to_total_charges_ratio": 0.49,
          "total_services_count": 3
        }
      }
    ]
  }'
```

---

## 5. CI/CD Pipeline flow

The platform enforces automated gates utilizing GitHub Actions:

1. **Pull Requests (CI)**:
   * Triggers on any push or pull request to the `dev` or `main` branches.
   * Sets up Python, installs dependencies, validates code layout formatting (`black`), checks for errors (`pylint`), and runs automated unit tests (`pytest tests/`).
2. **Merge to Main (CD)**:
   * Triggers when a pull request is approved and merged into `main`.
   * Securely authenticates with GCP using OIDC Workload Identity Federation.
   * Runs `terraform apply` to ensure the production infrastructure matches the codebase.
   * Triggers Google Cloud Build to rebuild the Docker serving image and push it to Artifact Registry.
   * Deploys the container to Cloud Run with the updated image version and restarts prediction proxy endpoints.
