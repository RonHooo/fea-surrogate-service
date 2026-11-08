"""Job specs, status and results: a local folder (tests, docker compose) or a Cloud Storage bucket.

    STORE_URL=gs://<bucket>   -> GCSStore
    STORE_URL=<path>          -> LocalStore (default: ./store)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .config import REPO


class LocalStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put_json(self, key: str, obj) -> None:
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(obj, indent=1, default=float))
        os.replace(tmp, p)                                   # readers never see a half-written file

    def get_json(self, key: str):
        p = self.root / key
        return json.loads(p.read_text()) if p.exists() else None

    def put_file(self, key: str, path: str | Path) -> None:
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(Path(path).read_bytes())

    def list_keys(self, prefix: str) -> list[str]:
        base = self.root / prefix
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file())


class GCSStore:
    def __init__(self, bucket: str):
        from google.cloud import storage
        self.bucket = storage.Client().bucket(bucket)

    def put_json(self, key: str, obj) -> None:
        self.bucket.blob(key).upload_from_string(json.dumps(obj, indent=1, default=float),
                                                 content_type="application/json")

    def get_json(self, key: str):
        blob = self.bucket.blob(key)
        try:
            return json.loads(blob.download_as_bytes())
        except Exception as e:                               # google.api_core.exceptions.NotFound
            if type(e).__name__ == "NotFound":
                return None
            raise

    def put_file(self, key: str, path: str | Path) -> None:
        self.bucket.blob(key).upload_from_filename(str(path))

    def list_keys(self, prefix: str) -> list[str]:
        return sorted(b.name for b in self.bucket.list_blobs(prefix=prefix))


def make_store(url: str | None = None):
    url = url or os.environ.get("STORE_URL", str(REPO / "store"))
    if url.startswith("gs://"):
        return GCSStore(url[5:].strip("/"))
    return LocalStore(url)
