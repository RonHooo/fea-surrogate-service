# FEA surrogate service with a fallback to real FEA

A cloud inference service for the attention surrogate of
[`gnn-fea-surrogate`](https://github.com/RonHooo/gnn-fea-surrogate). A design comes in as parameters;
the service meshes it, predicts the stress field, f1, fatigue life and peak stress with three seed
models, and computes an uncertainty score. Below a threshold it answers with the surrogate. Above
it, it still answers, marked low confidence, and starts a real gmsh + CalculiX job
([`bracket-fea`](https://github.com/RonHooo/bracket-fea)) whose result is stored and can be fetched
later.

Status: work in progress. Results are added after they are measured.

## Questions and predictions (committed before the first run)

The full definitions, decision rules and predictions are in [docs/plan.md](docs/plan.md).

1. **Which uncertainty score best finds the designs with a large error?** Candidates: distance in the
   6 design variables (S1), distance in the model's pooled embedding (S2), disagreement of 3 seed
   models (S3), GP standard deviation (S4). "Large error" = von Mises field error above 15 %.
   *Prediction:* S3 is chosen. S1 and S4 are near chance on the shifted family, because its 6 design
   variables are all inside the training ranges; the shift is in the width, height and hole
   positions, which the model does not take as inputs.
2. **With a threshold set on val only (at most 10 % of val designs go to FEA), how close does the
   gated strategy get to FEA-only accuracy, and at what cost?** *Prediction:* about 35 % of the final
   set goes to FEA, at most 5 large-error designs are missed (about 25 for surrogate-only), at about
   35 % of the FEA-only cost.
3. **Did the deployment break anything?** *Prediction:* cloud and local predictions agree to 1e-4 if
   gmsh gives the same mesh on x86-64; I am not sure it does. CalculiX in the container and on the
   laptop agree on f1 within 0.1 %, peak stress within 1 % and life within 5 %.

The score and the threshold are chosen on val + OOD only. The test set and the shifted family are
evaluated once, after the choice is committed.

## License

MIT. See [LICENSE](LICENSE).
