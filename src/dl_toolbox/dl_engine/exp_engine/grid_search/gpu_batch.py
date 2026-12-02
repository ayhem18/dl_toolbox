"""Run one train process per free GPU. The parent does not train."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from dl_toolbox.dl_engine.dl_engine_utils.visible_gpus import VisibleGpus

PopenFn = Callable[..., subprocess.Popen]
QueryFreeFn = Callable[[], tuple[int, ...]]


class GpuBatch:
    """Child-log conventions for run_recipes_on_free_gpus."""

    LOG_TAIL_LINES = 40


def run_recipes_on_free_gpus(
    *,
    recipes: Sequence[Path],
    train_script: Path,
    force: bool,
    tracking_backend: str | None,
    python: str,
    query_free: QueryFreeFn,
    popen: PopenFn,
) -> None:
    """Batch recipes onto currently free GPUs, wait, then re-query.

    Each child is ``train_script`` with ``CUDA_VISIBLE_DEVICES`` set to one
    physical index. The parent never calls ``engine.train``. GPUs already
    claimed in the current batch are not reused even if nvidia-smi has not
    yet shown the allocation. A child that exits non-zero does not skip
    later recipes; failures are raised after every recipe has been launched.
    """
    
    n_recipes = len(recipes)
    
    if n_recipes == 0:
        return
    
    failures: list[str] = []
    
    executed_recipes = 0

    while executed_recipes < n_recipes:
    
        free_gpu_indices = query_free()

        num_free_gpus = len(free_gpu_indices)
    
        if num_free_gpus == 0:
            raise RuntimeError(
                "no GPU with enough free memory to start a grid recipe"
            )
    
        remaining_recipes = n_recipes - executed_recipes

        # the idea is simple: at each time we check the number of free gpus (it seems to that the algorithm encodes the assumption that each script requires a single gpu...)
        batch_size = num_free_gpus if num_free_gpus < remaining_recipes else remaining_recipes
    
        procs: list[tuple[Path, Path, TextIO, subprocess.Popen]] = []
    
        claimed: dict[int, None] = {}
    
        for i in range(batch_size):
            gpu = _next_unclaimed(free_gpu_indices, claimed)
            recipe = recipes[executed_recipes + i]

            procs.append(
                _launch_train(
                    python=python, # python here seems to me like the python command 
                    train_script=train_script, 
                    recipe=recipe,
                    gpu_index=gpu,
                    force=force,
                    tracking_backend=tracking_backend,
                    popen=popen, 
                )
            )
            claimed[gpu] = None

        failures.extend(_wait_batch(procs))
        executed_recipes += batch_size

    if len(failures) > 0:
        listed = "; ".join(failures)
        raise RuntimeError(f"grid train process failed: {listed}")


def _next_unclaimed(free_gpu_indices: tuple[int, ...], claimed: dict[int, None]) -> int:
    num_free_gpu_indices = len(free_gpu_indices)

    for i in range(num_free_gpu_indices):
        gpu_index = free_gpu_indices[i]

        if gpu_index not in claimed:
            return gpu_index

    raise RuntimeError("batch is larger than the free GPU list")


def _launch_train(
    *,
    python: str,
    train_script: Path,
    recipe: Path,
    gpu_index: int,
    force: bool,
    tracking_backend: str | None, # why is tracking_backend set to None as default 
    popen: PopenFn) -> tuple[Path, Path, TextIO, subprocess.Popen]:

    # this detail is interesting here. 
    # once again it assumes that a script requires a single gpu...
    env = os.environ.copy()
    env[VisibleGpus.CUDA_VISIBLE_DEVICES] = str(gpu_index)
    env["PYTHONUNBUFFERED"] = "1"
    
    cmd: list[str] = [python, str(train_script), str(recipe)]

    if force:
        cmd.append("--force")

    if tracking_backend is not None:
        cmd.append("--tracking-backend")
        cmd.append(tracking_backend)

    # this is a terrible choice; why would I flood the recipes file with .log files ...  this must not be decided here 
    # TODO: make the log file a parameter of the function

    log_path = recipe.with_suffix(".log")
    log_file = log_path.open("w", encoding="utf-8")
    log_file.write(f"gpu={gpu_index} cmd={' '.join(cmd)}\n")
    log_file.flush()
    print(f"grid child gpu={gpu_index} recipe={recipe.name} log={log_path}", flush=True)

    try:
        proc = popen(
            cmd, 
            env=env, 
            stdout=log_file, 
            stderr=subprocess.STDOUT
        )

    except BaseException:
        log_file.close()
        raise

    return recipe, log_path, log_file, proc


def _wait_batch(
    processes: list[tuple[Path, Path, TextIO, subprocess.Popen]]) -> list[str]:
    failures: list[str] = []

    num_processes = len(processes)

    for i in range(num_processes):
        recipe, log_path, log_file, process = processes[i]
        try:
            code = process.wait()
        finally:
            log_file.close()
        if code != 0:
            tail = _log_tail(log_path, num_lines=GpuBatch.LOG_TAIL_LINES)
            failures.append(
                f"{recipe} (exit {code}; log {log_path})\n{tail}".rstrip()
            )
    return failures


def _log_tail(path: Path, *, num_lines: int) -> str:
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    num_lines = len(lines)
    start = 0 if num_lines <= num_lines else num_lines - num_lines
    return "\n".join(lines[start:num_lines])
