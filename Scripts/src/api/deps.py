"""APIの依存。実体を知るのはこのファイルだけにする。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from fastapi import FastAPI, Request

from src.schemas.common import ActionPredictor, InferParams


@dataclass
class Runtime:
    """推論器と、その周辺情報。アプリ1つにつき1つ持つ。"""

    predictor: ActionPredictor
    params: InferParams = field(default_factory=InferParams)
    dataset_name: str = "libero_spatial_no_noops"
    weight_bytes: dict[str, int] = field(default_factory=dict)
    owns_server: bool = False
    server: object | None = None

    def stop(self) -> None:
        if self.owns_server and self.server is not None:
            self.server.stop()  # type: ignore[attr-defined]
            self.server = None


def set_runtime(app: FastAPI, runtime: Runtime | None) -> None:
    """推論器をアプリに渡す。テストや実験側から使う。"""
    app.state.runtime = runtime


def find_runtime(app: FastAPI) -> Runtime | None:
    return getattr(app.state, "runtime", None)


def get_runtime(request: Request) -> Runtime:
    runtime = find_runtime(request.app)
    if runtime is None:
        raise RuntimeError("推論器が用意されていない")
    return runtime


def build_pipeline(params: InferParams | None = None) -> Runtime:
    """model-serverを起動して推論器を作る。別モデルに差し替えるならここを書き換える。"""
    from src.model.network import ModelServer, resolve_paths
    from src.model.pipeline import BitVlaPipeline

    paths = resolve_paths()
    params = params or InferParams(threads=int(os.environ.get("BITVLA_THREADS", "4")))
    port = int(os.environ.get("BITVLA_PORT", "5555"))
    server = ModelServer(paths=paths, params=params, port=port).start()
    return Runtime(
        predictor=BitVlaPipeline(client_module_dir=paths.client_module_dir, port=port),
        params=params,
        weight_bytes=paths.weight_bytes(),
        owns_server=True,
        server=server,
    )
