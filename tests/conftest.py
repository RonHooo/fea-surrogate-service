import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))


@pytest.fixture(scope="session")
def store_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("store")


@pytest.fixture(scope="session")
def client(store_dir):
    os.environ["STORE_URL"] = str(store_dir)
    os.environ["JOB_LAUNCHER"] = "none"
    from fastapi.testclient import TestClient
    from service.app import app
    with TestClient(app) as c:
        yield c
