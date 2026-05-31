variable "project_id" {
  type        = string
  description = "The GCP Project ID where resources will be provisioned."
}

variable "environment" {
  type        = string
  description = "The deployment environment (e.g., dev, prod)."
}

variable "region" {
  type        = string
  default     = "us-central1"
  description = "The primary GCP region for resources."
}

variable "labels" {
  type        = map(string)
  default     = {}
  description = "Resource labels to apply to all resources."
}
