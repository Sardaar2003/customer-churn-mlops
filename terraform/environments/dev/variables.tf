variable "project_id" {
  type        = string
  description = "The GCP Project ID for the development environment"
}

variable "region" {
  type        = string
  default     = "us-central1"
  description = "The GCP region to deploy to"
}

variable "labels" {
  type        = map(string)
  default = {
    environment = "dev"
    platform    = "churn-prediction"
  }
  description = "Standard Labels"
}
