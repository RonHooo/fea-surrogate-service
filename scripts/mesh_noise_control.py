"""Control for question 3: how much does the local prediction change when only the mesh changes?

The 10 gate designs are meshed twice on the laptop: from the float32 parameters stored with the
graphs, and from the same values rounded to 3 decimals (as written in the DOE table; a relative change
of about 1e-8). gmsh gives a slightly different mesh for the two. The model and everything else are
the same, so the difference in the outputs is a "mesh-only" difference. It is the size of change to
expect if the container's gmsh meshed differently, and nothing more.
"""

import json

import numpy as np
import pandas as pd

from common import RESULTS, design_params, load_sets
from service.inference import Surrogate, init_gmsh
from service.pipeline import evaluate_design
from service.scores import Reference


def main():
    init_gmsh()
    sur, ref = Surrogate(), Reference.load()
    rows = []
    for g in load_sets()["val"][:10]:
        p32 = design_params(g)
        p64 = {k: round(v, 3) for k, v in p32.items()}
        a, b = evaluate_design(sur, ref, p32), evaluate_design(sur, ref, p64)
        sa, sb = a.out.scalars(), b.out.scalars()
        row = dict(name=g.meta["name"], n_nodes_f32=len(a.mesh.nodes), n_nodes_rounded=len(b.mesh.nodes))
        for k in sa:
            row[k] = abs(sb[k] / sa[k] - 1)
        row["vm_field_max"] = abs(b.out.vm.max() / a.out.vm.max() - 1)
        for k in a.scores:
            row[k] = abs(b.scores[k] / a.scores[k] - 1)
        rows.append(row)
    df = pd.DataFrame(rows)
    out = RESULTS / "consistency"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "mesh_noise_control.csv", index=False)
    cols = [c for c in df.columns if c not in ("name", "n_nodes_f32", "n_nodes_rounded")]
    summ = dict(n_designs=len(df), n_mesh_changed=int((df.n_nodes_f32 != df.n_nodes_rounded).sum()),
                max_abs_rel_diff={c: float(df[c].max()) for c in cols},
                median_abs_rel_diff={c: float(df[c].median()) for c in cols})
    (out / "mesh_noise_control.json").write_text(json.dumps(summ, indent=1))
    print(df.to_string(float_format=lambda x: f"{x:.2e}"))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
