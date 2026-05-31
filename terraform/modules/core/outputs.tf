output "raw_bucket_name" {
  value       = google_storage_bucket.raw_data.name
  description = "The name of the raw data bucket"
}

output "vertex_bucket_name" {
  value       = google_storage_bucket.vertex_artifacts.name
  description = "The name of the Vertex AI pipeline artifacts bucket"
}

output "artifact_registry_repo" {
  value       = google_artifact_registry_repository.serving_repo.name
  description = "The name of the Artifact Registry repository for serving containers"
}

output "pipeline_sa_email" {
  value       = google_service_account.pipeline_sa.email
  description = "The email of the pipeline runner service account"
}

output "serving_sa_email" {
  value       = google_service_account.serving_sa.email
  description = "The email of the serving service account"
}

output "cicd_sa_email" {
  value       = google_service_account.cicd_sa.email
  description = "The email of the CI/CD deployer service account"
}
