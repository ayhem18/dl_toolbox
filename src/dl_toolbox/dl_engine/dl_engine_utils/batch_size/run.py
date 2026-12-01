"""Orchestrate one batch-size resolution: cache -> search -> cache.

Pure given an injected ``measure`` callable, so it is testable without CUDA.
"""

from __future__ import annotations

from collections.abc import Callable

from dl_toolbox.base.file_management.directory import Directory
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.cache import (
    BatchSizeRecord,
    read_batch_size,
    write_batch_size,
)
from dl_toolbox.dl_engine.dl_engine_utils.batch_size.search import (
    DEFAULT_MARGIN,
    MeasureOutcome,
    search_max_batch_size,
)

_BYTES_PER_GIB = 2**30


def run_batch_size_search(
    *,
    index: Directory,
    fingerprint: str,
    budget_gb: float,
    device_name: str,
    measure: Callable[[int], MeasureOutcome],
    margin: float = DEFAULT_MARGIN,
    force: bool = False,
) -> BatchSizeRecord:
    """Return the cached record, or search for the largest fitting batch and store it.

    ``measure`` decides fit against the budget; this function only orchestrates the
    cache and the search driver.
    """
    existing = read_batch_size(index=index, fingerprint=fingerprint)
    if existing is not None and not force:
        return existing
    result = search_max_batch_size(measure=measure)
    peak_gib = (
        round(result.peak_bytes / _BYTES_PER_GIB, 3)
        if result.peak_bytes is not None
        else None
    )
    record = BatchSizeRecord(
        batch_size=result.batch_size,
        measured_peak_gib=peak_gib,
        budget_gb=float(budget_gb),
        margin=float(margin),
        device_name=device_name,
    )
    write_batch_size(index=index, fingerprint=fingerprint, record=record)
    return record
