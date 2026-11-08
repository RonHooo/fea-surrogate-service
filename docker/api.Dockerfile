# syntax=docker/dockerfile:1.7
# API image: FastAPI + gmsh + CPU PyTorch + the three seed models.
# Build with the two companion repositories as named contexts (no code is copied into this repo):
#   docker buildx build -f docker/api.Dockerfile --build-context gnn=../gnn-fea-surrogate \
#       --build-context bracket=../bracket-fea -t fea-api .
FROM python:3.12-slim AS api
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY docker/requirements-api.txt /tmp/requirements.txt
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /tmp/requirements.txt
COPY --from=gnn gnnsurrogate/*.py /opt/gnn-fea-surrogate/gnnsurrogate/
COPY --from=gnn scripts/screen_designs.py /opt/gnn-fea-surrogate/scripts/
COPY --from=gnn results/runs/transformer_s0/model.pt /opt/models/transformer_s0/
COPY --from=gnn results/runs/transformer_s1/model.pt /opt/models/transformer_s1/
COPY --from=gnn results/runs/transformer_s2/model.pt /opt/models/transformer_s2/
COPY --from=bracket bracketfea/*.py /opt/bracket-fea/bracketfea/
COPY --from=bracket studies/doe.py /opt/bracket-fea/studies/
WORKDIR /app
COPY service/ service/
COPY artifacts/reference.npz artifacts/gp_s4.pkl artifacts/gate.json artifacts/
ENV GNN_ROOT=/opt/gnn-fea-surrogate BRACKET_ROOT=/opt/bracket-fea MODEL_DIR=/opt/models \
    ARTIFACTS_DIR=/app/artifacts OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PORT=8080
ARG MODEL_VERSION=transformer_s0-s2
ARG GIT_SHA=unknown
ENV MODEL_VERSION=${MODEL_VERSION}@${GIT_SHA}
EXPOSE 8080
CMD ["sh", "-c", "exec uvicorn service.app:app --host 0.0.0.0 --port ${PORT} --no-access-log"]

# Unit tests inside the same image (CI step 1): docker buildx build --target test ...
FROM api AS test
RUN pip install --no-cache-dir pytest==9.2.0
COPY tests/ tests/
COPY fea_job/ fea_job/
COPY scripts/ scripts/
RUN python -m pytest -q tests
