"""APIの組み立てとライフサイクル。エンドポイントはrouters/ に置く。"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api import deps
from src.api.routers import health, infer, normalize, preprocess, visualize


@asynccontextmanager
async def lifespan(app: FastAPI):
    """モデルは起動時に1回だけ読む。渡されたモデルがあれば、それを使う。"""
    created = False
    if deps.find_runtime(app) is None and os.environ.get("BITVLA_SKIP_MODEL") != "1":
        deps.set_runtime(app, deps.build_pipeline())
        created = True
    try:
        yield
    finally:
        if created:
            runtime = deps.find_runtime(app)
            if runtime is not None:
                runtime.stop()
            deps.set_runtime(app, None)


def create_app(runtime: deps.Runtime | None = None) -> FastAPI:
    app = FastAPI(title="BitVLA on CPU", version="1.0.0", lifespan=lifespan)
    deps.set_runtime(app, runtime)
    app.include_router(health.router)
    app.include_router(normalize.router)
    app.include_router(preprocess.router)
    app.include_router(infer.router)
    app.include_router(visualize.router)
    return app


app = create_app()
