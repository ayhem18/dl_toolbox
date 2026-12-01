"""Power-then-binary search for the largest micro-batch that fits.

The driver is pure: it calls ``measure(n) -> MeasureOutcome`` and never touches
CUDA, so it is unit-testable with a synthetic memory function. ``cuda_measure``
builds the real, budget-aware trial and is a server tool (it allocates the
largest tensors that fit).
"""

from __future__ import annotations

from collections.abc import Callable

DEFAULT_MARGIN = 0.9
DEFAULT_MAX_TRIALS = 40


class BatchSizeSearchError(RuntimeError):
    """The budget cannot hold even the smallest trial batch."""


class MeasureOutcome:
    def __init__(self, *, fits: bool, peak_bytes: int | None) -> None:
        if not isinstance(fits, bool):
            raise TypeError(f"fits must be bool, got {type(fits)!r}")
        if peak_bytes is not None and (
            isinstance(peak_bytes, bool)
            or not isinstance(peak_bytes, int)
            or peak_bytes < 0
        ):
            raise ValueError(f"peak_bytes must be None or an int >= 0, got {peak_bytes!r}")
        self.fits = fits
        self.peak_bytes = peak_bytes


class SearchResult:
    def __init__(self, *, batch_size: int, peak_bytes: int | None, trials: int) -> None:
        self.batch_size = batch_size
        self.peak_bytes = peak_bytes
        self.trials = trials


def search_max_batch_size(
    *,
    measure: Callable[[int], MeasureOutcome],
    init: int = 1,
    max_batch: int | None = None,
    max_trials: int = DEFAULT_MAX_TRIALS,
) -> SearchResult:
    """Largest ``n`` (``init <= n <= max_batch``) whose trial fits.

    Doubles from ``init`` until a trial fails or the cap is reached, then binary
    searches the boundary. Raises if ``init`` itself does not fit.
    """
    if isinstance(init, bool) or not isinstance(init, int) or init < 1:
        raise ValueError(f"init must be an int >= 1, got {init!r}")
    if max_batch is not None and (
        isinstance(max_batch, bool) or not isinstance(max_batch, int) or max_batch < init
    ):
        raise ValueError(f"max_batch must be None or an int >= init ({init}), got {max_batch!r}")
    if isinstance(max_trials, bool) or not isinstance(max_trials, int) or max_trials < 2:
        raise ValueError(f"max_trials must be an int >= 2, got {max_trials!r}")

    state = {"trials": 0}

    def m(n: int) -> MeasureOutcome:
        out = measure(n)
        if not isinstance(out, MeasureOutcome):
            raise TypeError(f"measure must return MeasureOutcome, got {type(out)!r}")
        state["trials"] += 1
        return out

    first = m(init)
    if not first.fits:
        raise BatchSizeSearchError(
            f"batch size {init} does not fit the budget; lower the model size or "
            "precision, or raise the budget"
        )
    best = init
    best_peak = first.peak_bytes

    # Power phase: grow until a failing size `hi`, or settle at the cap.
    hi: int | None = None
    n = init
    while state["trials"] < max_trials:
        nxt = n * 2
        if max_batch is not None and nxt >= max_batch:
            if best == max_batch:
                break
            out = m(max_batch)
            if out.fits:
                return SearchResult(
                    batch_size=max_batch, peak_bytes=out.peak_bytes, trials=state["trials"]
                )
            hi = max_batch
            break
        out = m(nxt)
        if out.fits:
            best, best_peak, n = nxt, out.peak_bytes, nxt
        else:
            hi = nxt
            break

    if hi is None:
        # No failing size found (trials exhausted or capped while fitting).
        return SearchResult(batch_size=best, peak_bytes=best_peak, trials=state["trials"])

    # Binary phase: boundary between `best` (fits) and `hi` (fails).
    lo = best
    while hi - lo > 1 and state["trials"] < max_trials:
        mid = (lo + hi) // 2
        out = m(mid)
        if out.fits:
            lo, best_peak = mid, out.peak_bytes
        else:
            hi = mid
    return SearchResult(batch_size=lo, peak_bytes=best_peak, trials=state["trials"])


def cuda_measure(
    *,
    run_step: Callable[[int], None],
    device: object,
    budget_bytes: int,
    margin: float = DEFAULT_MARGIN,
    warmup_steps: int = 1,
) -> Callable[[int], MeasureOutcome]:
    """A measure() that runs real train steps and reads peak CUDA memory.

    Server tool. ``run_step(n)`` must build a worst-case micro-batch of size ``n``
    and do forward -> backward -> optimizer.step, so optimizer state (allocated on
    the first step) is counted. ``fits`` is peak <= ``budget_bytes * margin``; an
    out-of-memory trial reports ``fits=False``.
    """
    import torch

    from lightning.pytorch.tuner.batch_size_scaling import is_oom_error

    if not (0.0 < margin <= 1.0):
        raise ValueError(f"margin must be in (0, 1], got {margin}")
    if isinstance(budget_bytes, bool) or not isinstance(budget_bytes, int) or budget_bytes <= 0:
        raise ValueError(f"budget_bytes must be an int > 0, got {budget_bytes!r}")
    if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
        raise ValueError(f"warmup_steps must be an int >= 0, got {warmup_steps!r}")
    limit = int(budget_bytes * margin)

    def measure(n: int) -> MeasureOutcome:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            for _ in range(warmup_steps + 1):
                run_step(n)
            torch.cuda.synchronize(device)
            peak = int(torch.cuda.max_memory_allocated(device))
        except RuntimeError as exc:
            if is_oom_error(exc):
                torch.cuda.empty_cache()
                return MeasureOutcome(fits=False, peak_bytes=None)
            raise
        finally:
            torch.cuda.empty_cache()
        return MeasureOutcome(fits=peak <= limit, peak_bytes=peak)

    return measure
