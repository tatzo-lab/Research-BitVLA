"""推論。観測をmodel-serverに渡し、行動チャンクを受け取る。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.model.network import load_model_client
from src.model.preprocess import preprocess_observation
from src.schemas.common import ActionChunk, Observation


@dataclass
class BitVlaPipeline:
    """ActionPredictorの実体。接続は1回だけ作り、続けて使う。"""

    client_module_dir: Path
    host: str = "127.0.0.1"
    port: int = 5555
    preprocess: bool = False
    _client: object | None = field(default=None, init=False, repr=False)

    def client(self):
        if self._client is None:
            model_client_cls = load_model_client(self.client_module_dir)
            self._client = model_client_cls(host=self.host, port=self.port)
        return self._client

    def predict(self, observation: Observation, num_images: int = 2) -> ActionChunk:
        source = preprocess_observation(observation) if self.preprocess else observation
        payload = {
            "images": [
                {"name": name, "image": image}
                for name, image in source.ordered_images(num_images=num_images)
            ],
            "state": np.asarray(source.state, dtype=np.float32),
            "prompt": source.instruction,
        }
        response = self.client().predict(payload)
        actions = np.asarray(response.actions, dtype=np.float32)
        return ActionChunk(actions=actions, timings_ms=dict(response.timings))
