# Identity that Cloud Build uses to test, push and deploy (CI option b: builds started from the laptop
# with `gcloud builds submit`). It can deploy only this service and push only to this repository.

resource "google_service_account" "deployer" {
  account_id   = "fea-deployer"
  display_name = "CI: build, gate and deploy the FEA surrogate service"
}

resource "google_artifact_registry_repository_iam_member" "deployer_push" {
  repository = google_artifact_registry_repository.images.name
  location   = var.region
  role       = "roles/artifactregistry.writer"
  member     = "serviceAccount:${google_service_account.deployer.email}"
}

resource "google_cloud_run_v2_service_iam_member" "deployer_deploy" {
  name     = google_cloud_run_v2_service.api.name
  location = var.region
  role     = "roles/run.developer"
  member   = "serviceAccount:${google_service_account.deployer.email}"
}

resource "google_cloud_run_v2_service_iam_member" "deployer_invoke" {
  name     = google_cloud_run_v2_service.api.name
  location = var.region
  role     = "roles/run.invoker" # smoke test and synthetic canary traffic
  member   = "serviceAccount:${google_service_account.deployer.email}"
}

resource "google_cloud_run_v2_job_iam_member" "deployer_job" {
  name     = google_cloud_run_v2_job.fea.name
  location = var.region
  role     = "roles/run.developer" # update the job image
  member   = "serviceAccount:${google_service_account.deployer.email}"
}

# deploying a revision that runs as the API / job identity
resource "google_service_account_iam_member" "deployer_acts_as_api" {
  service_account_id = google_service_account.api.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.deployer.email}"
}

resource "google_service_account_iam_member" "deployer_acts_as_fea" {
  service_account_id = google_service_account.fea.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.deployer.email}"
}

resource "google_project_iam_member" "deployer_logs" {
  project = var.project_id
  role    = "roles/logging.logWriter" # Cloud Build writes its step logs as this identity
  member  = "serviceAccount:${google_service_account.deployer.email}"
}

output "deployer_service_account" {
  value = google_service_account.deployer.id
}
