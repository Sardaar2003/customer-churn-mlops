output "raw_bucket_name" {
  value       = module.core.raw_bucket_name
  description = "The name of the raw data bucket"
}

output "vertex_bucket_name" {
  value       = module.core.vertex_bucket_name
  description = "The name of the Vertex AI pipeline artifacts bucket"
}

output "artifact_registry_repo" {
  value       = module.core.artifact_registry_repo
  description = "The name of the Artifact Registry repository for serving containers"
}

output "pipeline_sa_email" {
  value       = module.core.pipeline_sa_email
  description = "The email of the pipeline runner service account"
}

output "serving_sa_email" {
  value       = module.core.serving_sa_email
  description = "The email of the serving service account"
}

output "cicd_sa_email" {
  value       = module.core.cicd_sa_email
  description = "The email of the CI/CD deployer service account"
}
