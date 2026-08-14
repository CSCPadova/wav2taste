"""Bounded-concurrency, order-preserving prefetch for I/O-bound producers.

The encoder-cache builders (:mod:`fma_cache`, :mod:`mtgjamendo_cache`) decode
audio with a blocking ``ffmpeg`` subprocess and then run the GPU encoder. Done
serially, the GPU idles during every decode and the decoder idles during every
GPU flush. This helper runs the decodes in a thread pool a bounded window ahead
of the consumer, so decoding overlaps GPU inference. ``ffmpeg`` runs in a
subprocess and the decode threads block in ``subprocess.run`` with the GIL
released, so the threads genuinely parallelise.

Results are yielded in the original item order, each with any *expected*
exception attached rather than raised, so callers keep their existing per-item
failure accounting. Unexpected exceptions still propagate (a real bug should
crash the shard, not be silently logged as a "failed chunk").
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def prefetch_ordered(
    items: Iterable[T],
    work: Callable[[T], R],
    *,
    workers: int,
    prefetch: int | None = None,
    expected: tuple[type[BaseException], ...] = (Exception,),
) -> Iterator[tuple[T, R | None, BaseException | None]]:
    """Yield ``(item, result, None)`` or ``(item, None, exc)`` in item order.

    Up to ``prefetch`` work items are kept in flight across ``workers`` threads.
    ``workers <= 0`` runs fully synchronously (no threads) — handy for
    deterministic profiling and for matching the old serial behaviour exactly.
    Only exceptions in ``expected`` are captured into the tuple; anything else
    re-raises out of the iterator.
    """
    if prefetch is None:
        prefetch = max(2 * max(workers, 1), 4)
    prefetch = max(prefetch, 1)

    if workers <= 0:
        for item in items:
            try:
                yield item, work(item), None
            except expected as exc:
                yield item, None, exc
        return

    src = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        inflight: deque[tuple[T, Future]] = deque()
        for _ in range(prefetch):
            try:
                nxt = next(src)
            except StopIteration:
                break
            inflight.append((nxt, pool.submit(work, nxt)))
        while inflight:
            item, fut = inflight.popleft()
            try:  # keep the window full before we block on the oldest result
                nxt = next(src)
            except StopIteration:
                pass
            else:
                inflight.append((nxt, pool.submit(work, nxt)))
            try:
                yield item, fut.result(), None
            except expected as exc:
                yield item, None, exc
