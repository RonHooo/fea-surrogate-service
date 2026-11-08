# FEA surrogate service with a fallback to real FEA

An inference service for the attention surrogate of
[`gnn-fea-surrogate`](https://github.com/RonHooo/gnn-fea-surrogate). A bracket design comes in as
parameters. The service meshes it, predicts the stress field, f1, fatigue life and peak stress with
three seed models, and computes an uncertainty score. Below a threshold it answers with the surrogate.
Above it, it still answers, marked low confidence, and starts a real gmsh + CalculiX job
([`bracket-fea`](https://github.com/RonHooo/bracket-fea)) whose result is stored and can be fetched
later.

**Status (2026-11-08):** stages 1 and 2 are done: the evaluation on the laptop and the full flow in
Docker (API container + FEA container). The GCP deployment (Terraform, Cloud Build pipeline with the
evaluation gate, tracing, load test, cost) is written and validated locally but **not deployed yet**.

## Results in short

* **The gate did not work on the shifted family.** The score chosen on val + OOD (embedding distance,
  AUROC 0.97 there) is close to chance on the final set (AUROC 0.61). The gated service sent 7 of 90
  designs to FEA and still answered 25 of the 27 large-error designs with the surrogate.
* One score did see the shift: the disagreement of the three seed models (AUROC 0.78 on the final set,
  0.94 inside the shifted family). But it was not chosen, and with its own val threshold it would still
  have missed 19 of 27. On shifted designs the three seeds mostly agree with each other and are all wrong.
* **Deployment consistency:** gmsh meshes the same design differently on x86-64 and on the arm64
  laptop, so cloud and laptop outputs differ by up to 0.6 % (life). This is the same size as a
  mesh-only control on the laptop. Inside one platform the container is bit-for-bit reproducible, and
  the evaluation gate catches a wrong model file.
* CalculiX 2.20 in the container and 2.23 on the laptop give identical results on the same mesh (to the
  6 digits ccx writes). The differences in the full FEA runs (peak stress up to 2.3 %, life up to 31 %)
  come from the different gmsh mesh.

## Architecture

![architecture](results/figures/architecture.png)

```
POST /predict (6 design variables, optional family W/H/z_mount/x_bolt/L_b)
   │
   ▼
API (FastAPI; Cloud Run service on GCP, a container locally)
   ├─ coarse mesh (gmsh) -> graph -> 3 seed models -> f1, life, peak stress, von Mises field
   ├─ uncertainty score (S2, chosen on val + OOD)
   ├─ score <= threshold ──> answer "surrogate"
   └─ score  > threshold ──> answer "low_confidence" + FEA job id
                               │  (Cloud Run Job on GCP, a polling worker container locally)
                               ▼
                 bracket-fea: gmsh + CalculiX static and modal, random vibration, fatigue
                               │
                               ▼
                 bucket: jobs/<id>/{spec, started, result, finished}.json, dataset/<id>.npz
GET /jobs/<id>  -> queued / running / succeeded / failed (+ result)
```

The inference path reuses the existing code unchanged: `screen_designs.mesh_candidate` ->
`data.graph_from_mesh` -> `evaluate.predict`, and `doe.run_one` for the FEA job (it also writes the
result in the training-data format). The only change in `gnn-fea-surrogate` is a new method
`SliceTransformer.pooled_embedding` (same weights, `forward` unchanged, tested against a hook on the
pooling layer).

## Questions, predictions and results

The questions, definitions, decision rules and predictions were committed before the first scoring
run ([docs/plan.md](docs/plan.md), commit `b76ec71`). The score and threshold were chosen and committed
(`658df9e`) before the test set and the shifted family were scored, once.

| | prediction | result |
|---|---|---|
| chosen score | S3 (seed disagreement) | **S2** (embedding distance), wrong |
| S1, S4 on the final set | near chance | S1 0.50, S4 0.66 |
| S2, S3 on the final set | can find the shift | S2 0.61 (no), S3 0.78 (partly) |
| final set sent to FEA | about 35 % | 7.8 % |
| missed large errors | at most 5 of about 25 | **25 of 27** |
| cost vs FEA-only | about 35 % | 14 % |
| cloud vs local outputs | < 1e-4 if same mesh, about 1 % if not | meshes differ; at most 0.6 % |
| CalculiX container vs laptop | f1 0.1 %, stress 1 %, life 5 % | f1 0.003 %, stress 2.3 %, life 31 % (mesh, not solver) |

### Q1. Which uncertainty score finds the designs with a large error?

"Large error" = von Mises field error above 15 % (relative L2, the `evaluate.py` metric), for the mean
of the three seed models. The mean is what the service returns: 5.9 % on test (single seeds 7.0 %).

| score | how it is computed | AUROC, val + OOD (100, 11 large) | AUROC, test + shifted (90, 27 large) |
|---|---|---|---|
| S1 parameter distance | z-scored 6 variables, nearest training design | 0.74 [0.57, 0.89] | 0.50 [0.38, 0.64] |
| S2 embedding distance | pooled embedding, mean of 5 nearest training designs | **0.97** [0.93, 1.00] | 0.61 [0.48, 0.72] |
| S3 seed disagreement | std of the 3 seed fields / mean field | 0.89 [0.79, 0.97] | **0.78** [0.67, 0.87] |
| S4 GP std | GP for log f1 on the 6 variables | 0.91 [0.84, 0.96] | 0.66 [0.54, 0.78] |

(Brackets: bootstrap 95 % intervals, 2,000 resamples.)

![roc](results/figures/roc.png)

![error vs score](results/figures/error_vs_score.png)

* All 11 large errors in the selection set are OOD designs (one or two variables outside the training
  range). The val designs have at most 10.1 % error. So the selection set only tests "parameter
  novelty", and S2 is very good at that.
* The shifted family changes the width, height and hole positions, which are not model inputs. Its
  median S2 is 3.25, almost the same as val (3.18), while its errors are about four times larger.
  The pooled embedding seems to mostly encode the design variables, which are all inside the training
  range here.
* In the S3 panel the training family and the OOD designs lie on one rising band, while the shifted
  designs sit far above it. The seeds disagree a little more on shifted designs (median 0.045 vs 0.039),
  but not in proportion to the error. I think this is because all three seeds share the same inputs,
  Fourier features and training data, so they make the same mistake.

### Q2. How close does the gated strategy get to FEA-only, and at what cost?

Final set, 90 designs. Cost and latency here are measured on the M3 laptop CPU: the service path for
the surrogate (median 0.59 s, 1 PyTorch thread) and the DOE time per design for FE (median 66 s,
1 thread, 4 jobs in parallel). A design sent to FEA gets the FE reference, so its error is counted as 0.

| strategy | mean error | p90 error | missed large errors | sent to FEA | CPU-s per design | vs FEA-only | latency p50 / p95 |
|---|---|---|---|---|---|---|---|
| surrogate only | 12.7 % | 31.5 % | 27 of 27 | 0 % | 0.54 | 0.5 % | 0.58 s / 0.74 s |
| FEA only | 0 | 0 | 0 | 100 % | 104 | 100 % | 66 s / 299 s |
| **gated (S2)** | 11.6 % | 31.2 % | **25 of 27** | 7.8 % | 14.2 | 14 % | 0.58 s / 71 s |
| oracle | 4.3 % | 7.5 % | 0 | 30 % | 45.7 | 44 % | 0.63 s / 185 s |

So the method failed in this case. The gate sent 5 of 60 test designs to FEA (as intended, about 10 %)
but only 2 of 30 shifted designs. Post hoc, each score with its own val threshold would have missed
25 (S1), 25 (S2), 19 (S3) and 20 (S4) of the 27; these rows are in
`results/strategies_posthoc_all_scores.csv` and did not change the choice.

![missed vs FEA fraction](results/figures/missed_vs_fea_fraction.png)

The oracle shows the upside if a score could find the shift: no misses at 44 % of the FEA-only cost.

### Q3. Did the deployment break anything?

| check | result |
|---|---|
| API path (from parameters) vs `evaluate.predict` on the stored graph | relative difference < 1e-5 (tests); the service mesh is node for node the stored graph for all 190 designs |
| control on the laptop: same design, parameters rounded by about 1e-8 | 9 of 10 meshes change; outputs move by up to 0.10 % (f1), 0.49 % (life), 0.09 % (peak stress), 0.87 % (S3) |
| container (linux/amd64) vs laptop, 10 gate designs | 0 of 10 meshes identical; up to 0.09 % (f1), 0.56 % (life), 0.12 % (peak stress), 0.43 % (S3); same routing decision for 10 of 10 |
| container vs container, fresh start | bit-for-bit identical |
| container with a wrong model file (seed 0 mounted as seed 1) | gate fails (largest relative difference 1.9) |
| FEA container (CalculiX 2.20, Debian 12, x86-64) vs laptop (CalculiX 2.23, FreeCAD, arm64), 3 designs | f1 within 0.003 %, peak stress -1.3 % to +2.3 %, life -0.7 % to +31 %; FE meshes differ (e.g. 57,903 vs 58,124 nodes) |
| same, but only the solver swapped (laptop mesh and deck) | identical to the 6 digits CalculiX writes |
| laptop rerun vs the original DOE | identical |

* gmsh does not give the same mesh on x86-64 as on arm64. So the evaluation gate in CI compares the
  container with a reference made by the linux/amd64 container (tolerance 1e-4), and the
  laptop-vs-container difference is reported against the mesh-only control.
* The x86-64 runs so far are emulated on the M3 (Rosetta). Whether native x86-64 on Cloud Run gives
  the same mesh as the emulated one is still open; the first Cloud Build run will show it.
* Fatigue life is very sensitive to the FE mesh (life ~ stress^-7.65). The same geometry meshed from
  float32 instead of float64 parameters changed the FE peak stress by up to 4.2 % and the life by up
  to 18 % on the laptop. So "FEA = 0 error" in Q2 means "the same FE pipeline", not the true answer.

## Latency (laptop, CPU)

Service path per design, median over 190 designs on the M3 (1 PyTorch thread; another project was
running at the same time): mesh 438 ms, graph 30 ms, three models with embeddings 110 ms, scores
0.5 ms, total 585 ms (p95 752 ms). Meshing is most of it. The 5.6 ms of the model on the M3 GPU in
`gnn-fea-surrogate` is the model alone and is not the API latency. Cloud Run numbers come in stage 3.

## Why there is no vector database

S2 compares one 384-number vector per seed with 280 training vectors. That is 3 x 280 x 384 numbers
(1.3 MB as float32) kept in memory. All four scores together take 0.5 ms per design (median), next to
585 ms for the whole path. A vector database would add a service, a network call and cost, and it
would not be faster at this size.

## Run it

Clone this repository, `gnn-fea-surrogate` and `bracket-fea` into the same folder.

```bash
# laptop (Python 3.12, PyTorch 2.14.1; the FE dataset of gnn-fea-surrogate is needed for scripts/)
python -m pytest tests                                  # 31 tests
python scripts/build_reference.py                       # embeddings, GP (training designs only)
python scripts/score_designs.py --group selection
python scripts/select_score.py                          # writes artifacts/gate.json
python scripts/score_designs.py --group final           # refuses to run before gate.json is committed
python scripts/strategies.py && python scripts/make_figures.py

# Docker (linux/amd64; gmsh has no linux/arm64 wheel, so an arm64 Mac runs it emulated)
docker compose -f docker/docker-compose.yml up -d --build
python scripts/e2e_flow.py --url http://localhost:8080
python scripts/eval_gate.py check --ref amd64 --url http://localhost:8080
```

### GCP (prepared, not deployed yet)

```bash
cd infra
terraform init
terraform apply -var project_id=<id> -var 'invoker_members=["user:<you>"]' \
    -target=google_project_service.apis -target=google_artifact_registry_repository.images
cd .. && scripts/stage_context.sh build/ctx
gcloud builds submit build/ctx --config build/ctx/fea-surrogate-service/cloudbuild.yaml \
    --service-account=<deployer from terraform output> --substitutions=_SHA=$(git rev-parse --short HEAD)
cd infra && terraform apply -var project_id=<id> -var 'invoker_members=["user:<you>"]'
```

* The API is not public: Cloud Run checks an ID token, and only `invoker_members` may call it.
* Cost limits: `min_instances = 0` (no compute cost while idle), `max_instances = 2`, CPU billed only
  during requests, the FEA job has `max_retries = 0` and a 30 min timeout, bucket objects are deleted
  after 30 days.
* **`terraform destroy` deletes everything** (service, job, images, bucket with all results). It is the
  safety valve if the bill grows.
* Identities: the API can read and write objects in the one bucket, start the one FEA job and write
  traces. The FEA job can only create objects in the bucket (it never reads or overwrites one). The CI
  identity can push images to the one repository and deploy the one service and job.

## Limitations

* One bracket family. The result says that these scores, chosen on parameter-OOD designs, did not catch
  a geometry shift. It does not say anything about other kinds of shift.
* The selection set had no large errors among the val designs, and only 11 OOD ones. The AUROC there
  mostly measures how well a score separates OOD from val.
* "Large error" is one threshold (15 %) on one field metric.
* FEA is counted as exact, but it has its own mesh noise (see Q3).
* The x86-64 checks so far are emulated.

## Choices I made

| choice | what I did | why |
|---|---|---|
| service prediction | mean of the 3 seed models | S3 needs all three anyway; the mean is a little more accurate (5.9 % vs 7.0 % on test) |
| S2 details | k = 5, no per-dimension scaling, mean over seeds | pooled vectors are averages of LayerNorm outputs, so the dimensions have the same scale |
| S4 GP | fitted on the 280 training designs only | `baselines.py` uses train + val; a GP std at its own training points is near zero |
| design parameters for evaluation | the float32 values stored with each graph | gmsh gives another mesh for the float64 values; with float32 the service mesh is node for node the stored graph |
| FEA job code | `doe.run_one` instead of `screen_designs.fe_check` | same `run_design` call, but it also writes the result in the training-data format; and the FEA image does not need PyTorch |
| FEA image base | `python:3.12-slim-bookworm` (Debian 12) | Debian 13 has no `calculix-ccx` package; Debian 12 has CalculiX 2.20 |
| gate reference | made by the linux/amd64 container | gmsh meshes differently on arm64 and x86-64 |
| job status | write-once objects (`started`, `result`, `finished`) | the FEA identity then only needs "create object" |
| meshing in the API | one at a time per instance (lock), gmsh initialised once | gmsh is not thread safe and must be initialised in the main thread |
| region | `us-central1` | every service used here is available there; prices are checked on the official page in stage 3 |
| CI | Cloud Build started from the laptop (option b) for now | needs no push to GitHub; GitHub Actions with Workload Identity Federation is the alternative |

## License

MIT. See [LICENSE](LICENSE).
