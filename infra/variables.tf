variable "project_id" {
  type        = string
  description = "GCP project id"
}

variable "region" {
  type        = string
  default     = "us-central1"
  description = "Cloud Run, Artifact Registry and bucket region"
}

variable "api_image" {
  type        = string
  default     = null
  description = "API image (default: <registry>/api:latest)"
}

variable "fea_image" {
  type        = string
  default     = null
  description = "FEA job image (default: <registry>/fea:latest)"
}

variable "min_instances" {
  type        = number
  default     = 0
  description = "0 = no compute cost while idle (cold start on the first request)"
}

variable "max_instances" {
  type        = number
  default     = 2
  description = "upper bound on parallel instances, and so on cost"
}

variable "concurrency" {
  type        = number
  default     = 4
  description = "requests per instance (meshing is serialised inside one instance)"
}

variable "api_cpu" {
  type    = string
  default = "1"
}

variable "invoker_members" {
  type        = list(string)
  default     = []
  description = "who may call the API, e.g. [\"user:you@example.com\"]"
}
