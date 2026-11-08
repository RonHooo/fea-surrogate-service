"""HTTP API.

    POST /predict     design parameters -> surrogate prediction, uncertainty score, FEA job if needed
    GET  /jobs/{id}   status and result of an FEA job
    GET  /healthz     liveness

Authentication is done by Cloud Run (IAM, ID token) before a request reaches this code.
"""

from __future__ import annotations

import hashlib
import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import jobs
from .config import MODEL_VERSION, add_companion_paths
from .telemetry import log_event, setup_logging, setup_tracing, stage, tracer

add_companion_paths()

STATE: dict = {}
T_IMPORT = time.perf_counter()


class Family(BaseModel):
    """Geometry that is fixed in the training data (defaults = training family)."""
    model_config = ConfigDict(extra="forbid")
    W: float = Field(70.0, ge=55, le=90, description="width (mm)")
    H: float = Field(100.0, ge=80, le=120, description="overall height (mm)")
    z_mount: float | None = Field(None, ge=55, le=105, description="mounting hole height; default H - 22")
    x_bolt: float = Field(80.0, ge=65, le=95, description="bolt hole x position (mm)")
    L_b: float | None = Field(None, ge=75, le=120, description="base length; default x_bolt + 20")


class Design(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t_b: float = Field(ge=2, le=20, description="base plate thickness (mm)")
    t_w: float = Field(ge=2, le=16, description="upright thickness (mm)")
    r_f: float = Field(ge=1, le=15, description="inner fillet radius (mm)")
    L_g: float = Field(0.0, ge=0, le=60, description="gusset leg length (mm), 0 = no gussets")
    t_g: float = Field(5.0, ge=2, le=12, description="gusset thickness (mm)")
    d_h: float = Field(0.0, ge=0, le=30, description="lightening hole diameter (mm), 0 = no hole")
    family: Family | None = None
    fea: Literal["auto", "never", "always"] = "auto"
    return_field: bool = False

    def params(self) -> dict:
        p = {k: getattr(self, k) for k in ("t_b", "t_w", "r_f", "L_g", "t_g", "d_h")}
        if self.family is not None:
            f = self.family
            p.update(W=f.W, H=f.H, x_bolt=f.x_bolt,
                     z_mount=f.z_mount if f.z_mount is not None else f.H - 22.0,
                     L_b=f.L_b if f.L_b is not None else f.x_bolt + 20.0)
        return p

    @model_validator(mode="after")
    def geometry_is_valid(self):
        from bracketfea.geometry import BracketParams
        if 0 < self.L_g < 10:
            raise ValueError("L_g must be 0 (no gussets) or at least 10 mm")
        if 0 < self.d_h < 4:
            raise ValueError("d_h must be 0 (no hole) or at least 4 mm")
        p = self.params()
        if p.get("L_b", 100.0) < p.get("x_bolt", 80.0) + 12:
            raise ValueError("L_b must leave at least 12 mm beyond the bolt holes")
        if p.get("z_mount", 78.0) > p.get("H", 100.0) - 12:
            raise ValueError("z_mount must be at least 12 mm below the top")
        BracketParams(**p).check()                      # raises ValueError with the reason
        return self


def mesh_hash(mesh) -> str:
    """Fingerprint of the coarse mesh: the same node count does not mean the same mesh."""
    h = hashlib.sha256(np.ascontiguousarray(mesh.nodes, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(mesh.tets, dtype=np.int32).tobytes())
    return h.hexdigest()[:16]


@asynccontextmanager
async def lifespan(app: FastAPI):
    from .gate import Gate
    from .inference import Surrogate, init_gmsh
    from .scores import Reference
    from .store import make_store
    import torch
    t0 = time.perf_counter()
    torch.set_num_threads(int(os.environ.get("TORCH_NUM_THREADS", "1")))
    STATE["exporter"] = setup_tracing()
    STATE["log"] = setup_logging()
    init_gmsh()                                          # main thread (gmsh installs a signal handler)
    STATE["sur"] = Surrogate()
    STATE["ref"] = Reference.load()
    STATE["gate"] = Gate.load()
    STATE["store"] = make_store()
    STATE["launcher"] = jobs.make_launcher()
    STATE["startup_s"] = time.perf_counter() - t0
    STATE["import_to_ready_s"] = time.perf_counter() - T_IMPORT
    log_event(STATE["log"], "ready", startup_s=STATE["startup_s"], import_to_ready_s=STATE["import_to_ready_s"],
              launcher=STATE["launcher"].name, exporter=STATE["exporter"], gate=STATE["gate"].__dict__)
    yield


app = FastAPI(title="FEA surrogate service", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def version_header(request, call_next):
    """Every response, errors included, says which model and build answered (canary analysis)."""
    response = await call_next(request)
    response.headers["x-model-version"] = MODEL_VERSION
    return response


@app.get("/healthz")
def healthz():
    return {"ok": True, "model_version": MODEL_VERSION, "startup_s": STATE.get("startup_s")}


@app.post("/predict")
def predict(design: Design):
    from .pipeline import evaluate_design
    t0 = time.perf_counter()
    sur, ref, gate = STATE["sur"], STATE["ref"], STATE["gate"]
    params = design.params()
    with tracer().start_as_current_span("predict") as span:
        try:
            r = evaluate_design(sur, ref, params, gate)
        except Exception as e:                           # gmsh / geometry failures
            log_event(STATE["log"], "predict_failed", error=repr(e), params=params)
            raise HTTPException(status_code=422, detail=f"could not mesh or predict this design: {e}")
        timing = dict(r.timing_ms)
        send = r.route_to_fea if design.fea == "auto" else design.fea == "always"
        job = None
        if send:
            with stage("enqueue_fea", timing):
                job_id = jobs.submit(STATE["store"], STATE["launcher"], params,
                                     reason="score above threshold" if r.route_to_fea else "requested")
            job = {"id": job_id, "status_url": f"/jobs/{job_id}"}
        timing["total"] = 1000.0 * (time.perf_counter() - t0)
        span.set_attribute("route_to_fea", bool(r.route_to_fea))
        span.set_attribute(f"score_{gate.score}", float(r.scores[gate.score]))
    out = dict(
        status="low_confidence" if r.route_to_fea else "surrogate",
        prediction=dict(**r.out.scalars(), mass_kg=r.mesh.mass_kg,
                        vm_field_max_mpa=float(r.out.vm[r.graph.region.numpy()].max())),
        uncertainty=dict(score=gate.score, value=r.scores[gate.score], threshold=gate.threshold,
                         all=r.scores),
        fea_job=job, mesh_nodes=int(len(r.mesh.nodes)), mesh_hash=mesh_hash(r.mesh), model_version=MODEL_VERSION,
        timing_ms={k: round(v, 2) for k, v in timing.items()})
    if design.return_field:
        out["vm_field"] = np.round(r.out.vm.astype(float), 6).tolist()
    log_event(STATE["log"], "predict", status=out["status"], score=r.scores[gate.score],
              job_id=job["id"] if job else None, timing_ms=out["timing_ms"], n_nodes=out["mesh_nodes"])
    return out


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    j = jobs.get(STATE["store"], STATE["launcher"], job_id)
    if j is None:
        raise HTTPException(status_code=404, detail="no such job")
    return j
