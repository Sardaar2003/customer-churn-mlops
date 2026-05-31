# --- Google Cloud Service APIs ---
# Automatically enable required Google Cloud APIs to avoid "service disabled" errors.
locals {
  required_services = [
    "iam.googleapis.com",
    "storage.googleapis.com",
    "bigquery.googleapis.com",
    "artifactregistry.googleapis.com",
    "aiplatform.googleapis.com",
    "run.googleapis.com"
  ]
}

resource "google_project_service" "enabled_services" {
  for_each           = toset(local.required_services)
  project            = var.project_id
  service            = each.key
  disable_on_destroy = false
}

# --- Google Cloud Storage (GCS) Buckets ---
resource "google_storage_bucket" "raw_data" {
  name                        = "churn-raw-${var.environment}-${var.project_id}"
  location                    = var.region
  project                     = var.project_id
  force_destroy               = var.environment == "prod" ? false : true
  uniform_bucket_level_access = true

  versioning {
    enabled = true
  }

  public_access_prevention = "enforced"

  labels = merge(var.labels, {
    environment = var.environment
    purpose     = "raw-data-ingestion"
  })

  depends_on = [google_project_service.enabled_services]
}

resource "google_storage_bucket" "vertex_artifacts" {
  name                        = "churn-vertex-artifacts-${var.environment}-${var.project_id}"
  location                    = var.region
  project                     = var.project_id
  force_destroy               = var.environment == "prod" ? false : true
  uniform_bucket_level_access = true

  versioning {
    enabled = true
  }

  public_access_prevention = "enforced"

  labels = merge(var.labels, {
    environment = var.environment
    purpose     = "vertex-ai-pipeline-artifacts"
  })

  depends_on = [google_project_service.enabled_services]
}

# --- Artifact Registry Repository for Docker Images ---
resource "google_artifact_registry_repository" "serving_repo" {
  location      = var.region
  project       = var.project_id
  repository_id = "churn-serving-repo"
  description   = "Docker registry for model serving containers"
  format        = "DOCKER"

  labels = merge(var.labels, {
    environment = var.environment
  })

  depends_on = [google_project_service.enabled_services]
}

# --- Service Accounts ---

# 1. Pipeline Execution Service Account
resource "google_service_account" "pipeline_sa" {
  account_id   = "sa-churn-pipeline"
  display_name = "Churn ML Pipeline Execution SA"
  project      = var.project_id

  depends_on = [google_project_service.enabled_services]
}

# 2. Model Serving (Cloud Run) Service Account
resource "google_service_account" "serving_sa" {
  account_id   = "sa-churn-serving"
  display_name = "Churn Model Serving SA"
  project      = var.project_id

  depends_on = [google_project_service.enabled_services]
}

# 3. CI/CD Deployer Service Account (GitHub Actions runner identity)
resource "google_service_account" "cicd_sa" {
  account_id   = "sa-churn-cicd"
  display_name = "Churn CI/CD Deployer SA"
  project      = var.project_id

  depends_on = [google_project_service.enabled_services]
}

# --- IAM Least Privilege Policies ---

# BigQuery roles for Pipeline SA (needs to read raw table, create curated/feature tables)
resource "google_project_iam_member" "pipeline_bq_data_editor" {
  project = var.project_id
  role    = "roles/bigquery.dataEditor"
  member  = "serviceAccount:${google_service_account.pipeline_sa.email}"
}

resource "google_project_iam_member" "pipeline_bq_job_user" {
  project = var.project_id
  role    = "roles/bigquery.jobUser"
  member  = "serviceAccount:${google_service_account.pipeline_sa.email}"
}

# Storage access for Pipeline SA (limited to our specific buckets)
resource "google_storage_bucket_iam_member" "pipeline_raw_viewer" {
  bucket = google_storage_bucket.raw_data.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.pipeline_sa.email}"
}

resource "google_storage_bucket_iam_member" "pipeline_artifacts_admin" {
  bucket = google_storage_bucket.vertex_artifacts.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.pipeline_sa.email}"
}

# Vertex AI pipeline runner privileges
resource "google_project_iam_member" "pipeline_vertex_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.pipeline_sa.email}"
}

# Serving SA permissions (Cloud Run needs to call Vertex AI endpoint & access models)
resource "google_project_iam_member" "serving_vertex_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.serving_sa.email}"
}

resource "google_storage_bucket_iam_member" "serving_artifacts_viewer" {
  bucket = google_storage_bucket.vertex_artifacts.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.serving_sa.email}"
}

# CI/CD SA permissions (GitHub Actions deployer roles)
resource "google_project_iam_member" "cicd_artifact_writer" {
  project = var.project_id
  role    = "roles/artifactregistry.writer"
  member  = "serviceAccount:${google_service_account.cicd_sa.email}"
}

resource "google_project_iam_member" "cicd_run_developer" {
  project = var.project_id
  role    = "roles/run.developer"
  member  = "serviceAccount:${google_service_account.cicd_sa.email}"
}

resource "google_project_iam_member" "cicd_vertex_admin" {
  project = var.project_id
  role    = "roles/aiplatform.admin"
  member  = "serviceAccount:${google_service_account.cicd_sa.email}"
}

resource "google_project_iam_member" "cicd_sa_user" {
  project = var.project_id
  role    = "roles/iam.serviceAccountUser"
  member  = "serviceAccount:${google_service_account.cicd_sa.email}"
}

resource "google_project_iam_member" "cicd_storage_admin" {
  project = var.project_id
  role    = "roles/storage.admin"
  member  = "serviceAccount:${google_service_account.cicd_sa.email}"
}
