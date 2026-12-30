#!/usr/bin/env python3
"""重み（言語、視覚、手先の状態、行動のGGUF、計1.44GB）を取得する。"""

from src.model.network import default_gguf_dir
from src.model.weights import download_weights

if __name__ == "__main__":
    for path in download_weights(default_gguf_dir()):
        print(path, path.stat().st_size)
