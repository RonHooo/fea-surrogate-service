# All cloud resources of the service. `terraform apply` creates them, `terraform destroy` deletes all
# of them (including the bucket and the images), which is the cost safety valve.

terraform {
  required_version = ">= 1.6"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0, < 8.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  apis = ["run.googleapis.com", "artifactregistry.googleapis.com", "storage.googleapis.com",
  "cloudtrace.googleapis.com", "logging.googleapis.com", "iam.googleapis.com", "cloudbuild.googleapis.com"]
  registry  = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}"
  api_image = coalesce(var.api_image, "${local.registry}/api:latest")
  fea_image = coalesce(var.fea_image, "${local.registry}/fea:latest")
}

resource "google_project_service" "apis" {
  for_each           = toset(local.apis)
  service            = each.value
  disable_on_destroy = false
}

# ---------------------------------------------------------------- images and storage

resource "google_artifact_registry_repository" "images" {
  repository_id = "fea-surrogate"
  format        = "DOCKER"
  location      = var.region
  description   = "API and FEA job images"
  cleanup_policies {
    id     = "keep-recent"
    action = "KEEP"
    most_recent_versions {
      keep_count = 5
    }
  }
  depends_on = [google_project_service.apis]
}

resource "google_storage_bucket" "store" {
  name                        = "${var.project_id}-fea-store"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true # `terraform destroy` also deletes the job results
  lifecycle_rule {
    condition { age = 30 }
    action { type = "Delete" }
  }
  depends_on = [google_project_service.apis]
}

# ---------------------------------------------------------------- identities (least privilege)

resource "google_service_account" "api" {
  account_id   = "fea-api"
  display_name = "FEA surrogate API (Cloud Run service)"
}

resource "google_service_account" "fea" {
  account_id   = "fea-job"
  display_name = "FEA job (Cloud Run job)"
}

# API: read and write objects in this one bucket (job specs, status, results)
resource "google_storage_bucket_iam_member" "api_objects" {
  bucket = google_storage_bucket.store.name
  role   = "roles/storage.objectUser"
  member = "serviceAccount:${google_service_account.api.email}"
}

# FEA job: create objects in this one bucket, nothing else (it never reads or overwrites)
resource "google_storage_bucket_iam_member" "fea_create" {
  bucket = google_storage_bucket.store.name
  role   = "roles/storage.objectCreator"
  member = "serviceAccount:${google_service_account.fea.email}"
}

# API: start this one job with overrides (JOB_ID, JOB_PARAMS) and read its executions
resource "google_cloud_run_v2_job_iam_member" "api_runs_job" {
  name     = google_cloud_run_v2_job.fea.name
  location = var.region
  role     = "roles/run.jobsExecutorWithOverrides"
  member   = "serviceAccount:${google_service_account.api.email}"
}

# API: write trace spans
resource "google_project_iam_member" "api_trace" {
  project = var.project_id
  role    = "roles/cloudtrace.agent"
  member  = "serviceAccount:${google_service_account.api.email}"
}

# ---------------------------------------------------------------- FEA job

resource "google_cloud_run_v2_job" "fea" {
  name                = "fea-job"
  location            = var.region
  deletion_protection = false
  template {
    task_count = 1
    template {
      service_account = google_service_account.fea.email
      max_retries     = 0
      timeout         = "1800s"
      containers {
        image = local.fea_image
        resources {
          limits = { cpu = "1", memory = "4Gi" }
        }
        env {
          name  = "STORE_URL"
          value = "gs://${google_storage_bucket.store.name}"
        }
        env {
          name  = "OMP_NUM_THREADS"
          value = "1"
        }
      }
    }
  }
  depends_on = [google_project_service.apis]
}

# ---------------------------------------------------------------- API service

resource "google_cloud_run_v2_service" "api" {
  name                = "fea-api"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false
  template {
    service_account                  = google_service_account.api.email
    max_instance_request_concurrency = var.concurrency
    scaling {
      min_instance_count = var.min_instances
      max_instance_count = var.max_instances
    }
    containers {
      image = local.api_image
      resources {
        limits            = { cpu = var.api_cpu, memory = "2Gi" }
        cpu_idle          = true # CPU billed only while a request is being handled
        startup_cpu_boost = true
      }
      startup_probe {
        http_get { path = "/healthz" }
        period_seconds    = 2
        failure_threshold = 60
      }
      env {
        name  = "STORE_URL"
        value = "gs://${google_storage_bucket.store.name}"
      }
      env {
        name  = "JOB_LAUNCHER"
        value = "cloudrun"
      }
      env {
        name  = "FEA_JOB_NAME"
        value = google_cloud_run_v2_job.fea.id
      }
      env {
        name  = "OTEL_EXPORTER"
        value = "gcp"
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "TORCH_NUM_THREADS"
        value = "1"
      }
    }
  }
  lifecycle {
    # CI deploys new revisions (image, tags, traffic split); Terraform owns everything else
    ignore_changes = [template[0].containers[0].image, template[0].revision, traffic, client, client_version]
  }
  depends_on = [google_project_service.apis]
}

# No allUsers binding: every request needs an ID token of one of these members.
resource "google_cloud_run_v2_service_iam_member" "invokers" {
  for_each = toset(var.invoker_members)
  name     = google_cloud_run_v2_service.api.name
  location = var.region
  role     = "roles/run.invoker"
  member   = each.value
}
