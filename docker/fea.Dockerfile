# syntax=docker/dockerfile:1.7
# FEA job image: gmsh + CalculiX (Debian package) + bracket-fea. No PyTorch.
#   docker buildx build -f docker/fea.Dockerfile --build-context bracket=../bracket-fea -t fea-job .
# Debian 13 (python:3.12-slim) has no calculix-ccx package; Debian 12 has CalculiX 2.20.
FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends \
        calculix-ccx libgl1 libglu1-mesa libxrender1 libxcursor1 libxft2 libxinerama1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY docker/requirements-fea.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY --from=bracket bracketfea/*.py /opt/bracket-fea/bracketfea/
COPY --from=bracket studies/doe.py /opt/bracket-fea/studies/
WORKDIR /app
COPY service/__init__.py service/config.py service/jobs.py service/store.py service/
COPY fea_job/ fea_job/
ENV BRACKET_ROOT=/opt/bracket-fea CCX_PATH=/usr/bin/ccx OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
CMD ["python", "-m", "fea_job.main"]
