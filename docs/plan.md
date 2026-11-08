# Plan and predictions (written before any score was computed)

This file fixes the questions, definitions, decision rules and my predictions before I look at any
result. It is committed before the first scoring run. Changes after that point are added at the end
as dated addenda, never edited in place.

## Data, split and model (reused, not changed)

* Dataset and split from `gnn-fea-surrogate`: `split_dataset(seed=0)` gives train 280, val 60,
  test 60; extrapolation sets OOD 40 and shifted family 30. No re-split.
* Model: the three main attention runs `results/runs/transformer_s0..s2/model.pt`, loaded with
  `evaluate.load_model`. No retraining.
* Inference path for a design given by its parameters, all existing code:
  `screen_designs.mesh_candidate` -> `data.graph_from_mesh` -> `evaluate.predict`.
* All service inference runs on CPU.

Two groups of designs, with different jobs:

| group | designs | used for |
|---|---|---|
| selection set | val 60 + OOD 40 | choosing the score and the threshold |
| final set | test 60 + shifted 30 | evaluated once, after the choice is committed |

The shifted family is not looked at before the choice is committed.

## Definitions

**Service prediction.** The mean over the three seed models of the outputs of `evaluate.predict`:
the node fields (u_x, u_y, u_z, von Mises) are averaged node by node; the graph outputs
(log f1, log10 life, log peak stress) are averaged in log space.

**Error.** `vm_rel_l2` from `evaluate.graph_metrics` (relative L2 error of the von Mises field over
all graph nodes) of the service prediction, against the FE field on the same coarse graph.

**Large error.** `vm_rel_l2 > 0.15`. The main model has 7.0 % mean error on test (single seeds),
so 15 % is about twice that, and a field that is 15 % off would change design decisions. The val
distribution of the error is reported next to this threshold.

**Uncertainty scores** (higher = less confident):

| score | definition |
|---|---|
| S1 parameter distance | the 6 design variables, z-scored with the mean and std of the 280 training designs; Euclidean distance to the nearest training design |
| S2 embedding distance | per seed: the attention-pooling output (the input of the global head, 4 x 96 = 384 numbers), from a new `embed()` method; mean Euclidean distance to the 5 nearest training designs; S2 = mean over the 3 seeds. No per-dimension scaling: the pooled vectors are averages of LayerNorm outputs, so the dimensions are on the same scale |
| S3 seed disagreement | per node, the standard deviation (ddof = 0) of the von Mises field over the 3 seeds; S3 = L2 norm of that std field / L2 norm of the mean field |
| S4 GP uncertainty | the GP of `gnnsurrogate.baselines` (same features, kernel and seed) fitted to log f1 on the **280 training designs only**; S4 = predictive standard deviation |

The GP in `baselines.py` is fitted on train + val. For S4 it is fitted on train only, because a GP's
standard deviation at its own training points is near zero, which would make the val threshold
meaningless.

**Choice of score.** The score with the highest AUROC on the 100 selection designs, with
"large error" as the positive class.

**Threshold.** On the 60 val designs only: t = the 7th-highest val score of the chosen score; a design
is sent to FEA when its score is > t. So at most 6 of 60 val designs (10 %) go to FEA.

**Strategies on the final set (90 designs):**

| strategy | rule |
|---|---|
| surrogate only | every design gets the service prediction |
| FEA only | every design is run in FE |
| gated | FE when the chosen score > t, else the service prediction |
| oracle | FE exactly for the designs with a large error (upper bound for any score) |

A design that goes to FEA gets the FE answer, so its error against the FE reference is counted as 0.
For each strategy: mean and p90 of the von Mises field error, number of large-error designs that
were answered by the surrogate ("missed"; the silent-wrong count of `fea-agent`), fraction sent to
FEA, cost per design and p50 / p95 latency of the final answer.

The four scores also get an AUROC (with a bootstrap 95 % interval, 2,000 resamples) and precision /
recall at their val threshold on the final set. These numbers are reported only; they cannot change
the choice.

**Cost before the cloud (stage 1).** CPU-seconds on the M3 laptop: the measured service path for
the surrogate; `t_total` in `bracket-fea/results/doe/doe_results.csv` for FE (one thread, measured
during the DOE with 4 jobs in parallel). Stage 3 replaces these with Cloud Run times and prices.

## Questions and predictions

**Q1. Which uncertainty score best finds the designs with a large error?**

What I already know: all 30 shifted designs have their 6 design variables inside the training
ranges. The shift is in the width, height and hole positions, which are not model inputs.

* Prediction: on the final set, S1 and S4 are close to chance (AUROC about 0.5) because they cannot
  see the shift; only S2 and S3, which see the mesh, can find it.
* On the selection set, S1 and S4 should still work on the OOD designs (one or two variables outside
  the training range), so they may look fine there (AUROC about 0.7).
* I expect S3 to have the highest AUROC on the selection set (about 0.8) and to be chosen, with S2
  second.
* If S1 or S4 is chosen, I expect the gated strategy to miss most of the shifted designs with a large
  error. The selection set has no shifted designs, so this risk is built into the setup on purpose.

**Q2. With a threshold set on val only, how close does the gated strategy get to FEA-only accuracy,
and at what fraction of the FEA-only cost?**

* Prediction (if S3 is chosen): about 35 % of the final set goes to FEA (about 6 of 60 test designs
  and 25 of 30 shifted designs).
* Missed large-error designs: at most 5, versus about 25 for surrogate-only.
* Mean von Mises field error: about 13 % for surrogate-only, about 6 % gated.
* Cost: about 35 % of FEA-only, because one FE run (about 80 CPU-s) costs about 100 times one
  surrogate call.

**Q3. Did the deployment break anything?**

* Cloud prediction vs local prediction for 10 val designs: I expect a maximum relative difference
  below 1e-4 if the mesh is the same. I am not sure gmsh gives the same mesh on x86-64 as on the
  arm64 laptop: in this dataset, rounding the parameters to float32 (a relative change of about 1e-8)
  already changes the coarse mesh, by up to about 0.7 % of its nodes. If the mesh differs, I expect differences around 1 % in the outputs.
* As a control, I measure how much the local prediction changes when only the mesh changes (the same
  10 designs with float32 vs float64 parameters). This control exists only to know how large a
  "mesh-only" difference is, so a cloud difference can be read against it.
* CalculiX in the container vs the FreeCAD ccx on the laptop, 3 designs: f1 within 0.1 %, peak
  stress within 1 %, fatigue life within 5 % (life ~ stress^-7.65 amplifies small stress
  differences). The ccx versions may differ and are recorded. Differences are reported as measured.

**System numbers (rough guesses, to compare with the measurements later).**

* Warm API call on Cloud Run CPU: about 1 s in total, mostly meshing (0.5-0.6 s on the laptop);
  the three models together about 0.1-0.3 s.
* Cold start (first request after scaling to zero): 10-20 s (container start, importing torch and
  gmsh, loading three models).
* One FEA job: 1.5-3 min, of which a few tens of seconds are job start-up.
