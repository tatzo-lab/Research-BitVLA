"""重みの構築とプロセスのライフサイクル。

BitVLAの推論本体はrobot.cppのmodel-serverである。ここではGGUFの場所を解決し、
サーバーを起動して待ち受けるところまでを持つ。どの入力で何を測定するかは実験コード側が決める。
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.schemas.common import InferParams

#: robot.cppの4つのモジュール（LIBEROチェックポイント）
GGUF_FILES: dict[str, str] = {
    "llm": "bitvla-llm-i2s.gguf",
    "mmproj": "bitvla-vision-i2s.gguf",
    "state_proj": "bitvla-proprio-i2s.gguf",
    "action_expert": "bitvla-action-i2s.gguf",
}

#: 既定のビルドディレクトリ名
BUILD_DIR_NAME = "build_mac_cpu" if sys.platform == "darwin" else "build_linux_cpu"


@dataclass(frozen=True)
class Paths:
    """model-serverを動かすのに必要な場所。"""

    robot_cpp_root: Path
    gguf_dir: Path
    server_binary: Path

    @property
    def client_module_dir(self) -> Path:
        return self.robot_cpp_root / "robot_client" / "python"

    def gguf(self, name: str) -> Path:
        return self.gguf_dir / GGUF_FILES[name]

    def weight_bytes(self) -> dict[str, int]:
        """モジュールごとのGGUFサイズ。メモリ量の根拠に使う。"""
        return {name: self.gguf(name).stat().st_size for name in GGUF_FILES}

    def check(self) -> None:
        missing = [str(self.gguf(name)) for name in GGUF_FILES if not self.gguf(name).is_file()]
        if not self.server_binary.is_file():
            missing.append(str(self.server_binary))
        if missing:
            raise FileNotFoundError("見つからない: " + ", ".join(missing))


def default_robot_cpp_root() -> Path:
    """robot.cppの場所。省略時は、このリポジトリの直下にクローンしたもの。"""
    root = os.environ.get("ROBOT_CPP_ROOT")
    return Path(root).resolve() if root else Path(__file__).resolve().parents[3] / "robot.cpp"


def default_gguf_dir() -> Path:
    """GGUFの場所。省略時はrobot.cppのckpt/ の下。"""
    directory = os.environ.get("BITVLA_GGUF_DIR")
    return Path(directory).resolve() if directory else default_robot_cpp_root() / "ckpt" / "bitvla-libero-spatial-i2s"


def resolve_paths() -> Paths:
    """場所を解決する。環境変数を読むのは、ここと上の2つの関数だけ。

    ROBOT_CPP_ROOT  robot.cppのルート（省略時はリポジトリの直下のrobot.cpp）
    BITVLA_GGUF_DIR GGUF 4ファイルのあるディレクトリ（省略時はrobot.cppのckpt/ の下）
    MODEL_SERVER_BIN model-serverのパス（省略時はROBOT_CPP_ROOT内のビルド結果）
    """
    root = default_robot_cpp_root()
    binary = os.environ.get("MODEL_SERVER_BIN") or root / BUILD_DIR_NAME / "bin" / "model-server"
    return Paths(robot_cpp_root=root, gguf_dir=default_gguf_dir(), server_binary=Path(binary))


def _port_open(host: str, port: int, timeout: float = 0.3) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex((host, port)) == 0


@dataclass
class ModelServer:
    """model-serverプロセス。起動時に1回だけ重みを読み、続けて使う。"""

    paths: Paths
    params: InferParams = field(default_factory=InferParams)
    host: str = "127.0.0.1"
    port: int = 5555
    log_path: Path | None = None
    process: subprocess.Popen | None = field(default=None, init=False, repr=False)
    final_peak_rss: int = field(default=0, init=False, repr=False)

    def command(self) -> list[str]:
        return [
            str(self.paths.server_binary),
            "--model-type", "bitvla",
            "--llm", str(self.paths.gguf("llm")),
            "--mmproj", str(self.paths.gguf("mmproj")),
            "--state-proj", str(self.paths.gguf("state_proj")),
            "--action-expert", str(self.paths.gguf("action_expert")),
            "--threads", str(self.params.threads),
            "--n-batch", str(self.params.n_batch),
            "--n-ctx", str(self.params.n_ctx),
            "--noise-seed", str(self.params.noise_seed),
            "--host", self.host,
            "--port", str(self.port),
        ]

    def start(self, timeout_s: float = 300.0) -> "ModelServer":
        self.paths.check()
        if _port_open(self.host, self.port):
            raise RuntimeError(f"{self.host}:{self.port} は使用中")
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "w") if self.log_path else subprocess.DEVNULL
        self.process = subprocess.Popen(self.command(), stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"model-server が終了した（exit={self.process.returncode}）")
            if _port_open(self.host, self.port):
                return self
            time.sleep(0.5)
        self.stop()
        raise TimeoutError(f"model-server が {timeout_s}s で待ち受けに入らなかった")

    def stop(self) -> None:
        if self.process is None:
            return
        self.process.terminate()
        deadline = time.monotonic() + 30
        # poll()はrusageを返さないので、wait4で終了を待つ
        while self.process.returncode is None and time.monotonic() < deadline:
            self.final_peak_rss = max(self.final_peak_rss, self._reap())
            time.sleep(0.1)
        if self.process.returncode is None:
            self.process.kill()
            self.final_peak_rss = max(self.final_peak_rss, self._reap(block=True))
        self.process = None

    def _reap(self, block: bool = False) -> int:
        """子プロセスを回収し、そのru_maxrssをバイトで返す。終了していなければ0。"""
        assert self.process is not None
        try:
            pid, status, usage = os.wait4(self.process.pid, 0 if block else os.WNOHANG)
        except ChildProcessError:
            return 0
        if pid == 0:
            return 0
        self.process.returncode = os.waitstatus_to_exitcode(status)
        # macOSのru_maxrssはバイト、LinuxはKiB
        return int(usage.ru_maxrss) * (1 if sys.platform == "darwin" else 1024)

    def peak_rss_bytes(self) -> int:
        """サーバープロセスのピークRSS。

        Linuxでは動作中に/procから読む。macOSでは停止時に回収した値を返すので、
        withブロックを抜けたあとに呼ぶ。
        """
        if self.process is not None:
            try:
                status = Path(f"/proc/{self.process.pid}/status").read_text()
            except OSError:
                return self.final_peak_rss
            for line in status.splitlines():
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        return self.final_peak_rss

    def __enter__(self) -> "ModelServer":
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()


def load_model_client(client_module_dir: Path):
    """robot.cppのPythonクライアントを読み込む。protocolの正はrobot.cpp側に置く。"""
    directory = str(client_module_dir)
    if directory not in sys.path:
        sys.path.insert(0, directory)
    from model_client import ModelClient  # type: ignore[import-not-found]

    return ModelClient
