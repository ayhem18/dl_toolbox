"""GPU busy samples from `nvidia-smi -lms`, stamped on the host clock.

utilization.gpu = percent of the driver's sample window during which at least one kernel ran.
It says whether the GPU was idle, not whether its kernels were efficient. No stream sync, no
Python dependency: nvidia-smi ships with the driver. Unavailable -> no samples, never an error.
"""

from __future__ import annotations

import atexit
import shutil
import subprocess
import threading
import time

import numpy as np

PERIOD_MS = 100


class GpuUtilizationSampler:
    def __init__(self, *, device_uuid: str) -> None:
        if not isinstance(device_uuid, str) or not device_uuid:
            raise ValueError(f"device_uuid must be a non-empty str, got {device_uuid!r}")
        self._uuid = device_uuid if device_uuid.startswith("GPU-") else f"GPU-{device_uuid}"
        self._process: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._stamps: list[int] = []
        self._percent: list[int] = []
        self.unavailable_reason: str | None = None

    def start(self) -> None:
        executable = shutil.which("nvidia-smi")
        if executable is None:
            self.unavailable_reason = "nvidia-smi not found on PATH"
            return
        command = [
            executable,
            f"--id={self._uuid}",
            "--query-gpu=utilization.gpu",
            "--format=csv,noheader,nounits",
            f"-lms={PERIOD_MS}",
        ]
        try:
            self._process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
            )
        except OSError as exc:
            self.unavailable_reason = f"nvidia-smi failed to start: {exc!r}"
            return
        self._thread = threading.Thread(target=self._read, name="step-timing-nvidia-smi", daemon=True)
        self._thread.start()
        atexit.register(self.stop)

    def _read(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            stamp = time.perf_counter_ns()
            text = line.strip()
            if not text.isdigit():
                continue
            with self._lock:
                self._stamps.append(stamp)
                self._percent.append(int(text))

    def window(self, *, start_ns: int, end_ns: int) -> tuple[np.ndarray, np.ndarray]:
        """Samples stamped in [start_ns, end_ns] (absolute perf_counter_ns)."""
        with self._lock:
            stamps = np.asarray(self._stamps, dtype=np.int64)
            percent = np.asarray(self._percent, dtype=np.int16)
        keep = (stamps >= start_ns) & (stamps <= end_ns)
        return stamps[keep], percent[keep]

    def stop(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._process = None
