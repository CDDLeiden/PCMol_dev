"""Parallel apply over a pandas Series or DataFrame column."""

from __future__ import annotations

import math
from collections.abc import Callable
from multiprocessing import Pool

from tqdm import tqdm

__all__ = ["parallel_apply"]


def parallel_apply(
    function: Callable,
    dataframe,
    column: str | None = None,
    n_jobs: int = 16,
    chunk_size: int = 32,
    **kwargs,
) -> list:
    """Apply ``function`` to each element, in chunks, across ``n_jobs`` processes.

    1.0 called ``pool.terminate()`` and ``pool.join()`` after the ``with`` block
    had already closed the pool, and left ``pool`` bound to the ``Pool`` class
    itself if the pool was never created.
    """
    out: list = []
    n_chunks = max(math.ceil(len(dataframe) / chunk_size), 1)

    try:
        with Pool(n_jobs) as pool:
            chunks = (
                dataframe.iloc[i * chunk_size : (i + 1) * chunk_size] for i in range(n_chunks)
            )
            for chunk in tqdm(chunks, total=n_chunks, unit="chunk"):
                values = chunk.tolist() if column is None else chunk[column].tolist()
                out.extend(pool.map(function, values))
    except KeyboardInterrupt:
        print("Interrupted by user.")
    return out
