"""One design through the service path: mesh -> graph -> 3 models -> scores -> routing decision.

The API and the evaluation scripts both call evaluate_design, so the numbers in results/ come from
the same code that answers requests.
"""

from __future__ import annotations

from dataclasses import dataclass

from .gate import Gate
from .inference import EnsembleOutput, Mesh, Surrogate
from .scores import Reference, all_scores
from .telemetry import stage


@dataclass
class DesignResult:
    params: dict
    mesh: Mesh
    graph: object
    out: EnsembleOutput
    scores: dict
    route_to_fea: bool | None
    timing_ms: dict


def evaluate_design(sur: Surrogate, ref: Reference, params: dict, gate: Gate | None = None,
                    name: str = "request") -> DesignResult:
    timing: dict = {}
    with stage("mesh", timing):
        mesh = sur.mesh(params)
    with stage("graph", timing, n_nodes=int(len(mesh.nodes))):
        graph = sur.graph(mesh, params, name=name)
    with stage("model", timing, n_seeds=len(sur.models)):
        out = sur.run_models(graph)
    with stage("score", timing):
        scores = all_scores(params, graph, out, ref)
    route = gate.route_to_fea(scores) if gate is not None else None
    timing["total_path"] = sum(timing[k] for k in ("mesh", "graph", "model", "score"))
    return DesignResult(params, mesh, graph, out, scores, route, timing)
