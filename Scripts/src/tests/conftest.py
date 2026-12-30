"""重いフィクスチャはセッションスコープにして1回に抑える。"""

from __future__ import annotations

import pytest

from src.schemas.common import InferParams

TEST_PORT = 5595
TEST_THREADS = 4


@pytest.fixture(scope="session")
def paths():
    from src.model.network import resolve_paths

    try:
        resolved = resolve_paths()
        resolved.check()
    except (RuntimeError, FileNotFoundError) as error:
        pytest.skip(f"model-server と GGUF が用意されていない: {error}")
    return resolved


@pytest.fixture(scope="session")
def episode():
    """Liftをスクリプトの行動で動かした1エピソード。robosuiteがなければ飛ばす。"""
    pytest.importorskip("robosuite")
    from src.dataset.simulator import scripted_episode

    return scripted_episode("lift", 0)


@pytest.fixture(scope="session")
def observation(episode):
    return episode.observations[0]


@pytest.fixture(scope="session")
def model_server(paths):
    """チェックポイントの読み込みはセッション中1回だけ。"""
    from src.model.network import ModelServer

    server = ModelServer(paths=paths, params=InferParams(threads=TEST_THREADS), port=TEST_PORT)
    server.start()
    yield server
    server.stop()


@pytest.fixture(scope="session")
def pipeline(paths, model_server):
    from src.model.pipeline import BitVlaPipeline

    return BitVlaPipeline(client_module_dir=paths.client_module_dir, port=TEST_PORT)


@pytest.fixture(scope="session")
def api_client(paths, pipeline):
    """推論器を渡したAPIクライアント。lifespanは渡された推論器を使う。"""
    from fastapi.testclient import TestClient

    from src.api import deps
    from src.api.app import create_app

    runtime = deps.Runtime(
        predictor=pipeline,
        params=InferParams(threads=TEST_THREADS),
        weight_bytes=paths.weight_bytes(),
    )
    with TestClient(create_app(runtime=runtime)) as client:
        yield client


@pytest.fixture(scope="session")
def api_client_without_model(monkeypatch_session):
    """モデルを読み込まないAPIクライアント。モデルを使わないエンドポイントのテストに使う。"""
    from fastapi.testclient import TestClient

    from src.api.app import create_app

    monkeypatch_session.setenv("BITVLA_SKIP_MODEL", "1")
    with TestClient(create_app()) as client:
        yield client


@pytest.fixture(scope="session")
def monkeypatch_session():
    from _pytest.monkeypatch import MonkeyPatch

    patch = MonkeyPatch()
    yield patch
    patch.undo()
