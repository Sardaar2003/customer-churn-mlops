provider "google" {
  project = var.project_id
  region  = var.region
}

module "core" {
  source      = "../../modules/core"
  project_id  = var.project_id
  environment = "prod"
  region      = var.region
  labels      = var.labels
}
