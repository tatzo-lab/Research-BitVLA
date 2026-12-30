"""重みの取得。Hugging FaceからGGUFをリビジョンを固定してダウンロードする。"""

from __future__ import annotations

import urllib.request
from pathlib import Path

from src.model.network import GGUF_FILES

BASE_URL = "https://huggingface.co/robotcpp/bitvla-libero-spatial-i2s/resolve/d6c861890c458871f0b54827891f93d985bc9560"


def download_weights(directory: Path) -> list[Path]:
    """まだないGGUFだけをダウンロードする。途中で止まったファイルは残さない。"""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in GGUF_FILES.values():
        path = directory / name
        if not path.is_file():
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{BASE_URL}/{name}", partial)
            partial.rename(path)
        paths.append(path)
    return paths
