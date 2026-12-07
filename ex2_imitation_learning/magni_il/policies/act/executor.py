"""Task 3 - executing action chunks.

The model predicts ``K`` future actions at once; the :class:`ChunkExecutor`
decides how many of them are executed and how predictions are combined.
Steps are counted from :meth:`ChunkExecutor.reset` (``t = 0, 1, 2, ...``), one
per call of :meth:`ChunkExecutor.step`.

``open_loop``
    Predict a chunk, execute all ``K`` actions, predict again (one prediction
    every ``K`` steps).
``receding``
    Predict a chunk, execute its first ``n_exec`` actions, predict again
    (receding horizon). ``open_loop`` is ``receding`` with ``n_exec = K``.
``temporal_ensemble``
    Predict a chunk on **every** step. The action at step ``t`` is the
    weighted average of what all chunks that cover ``t`` predicted for ``t``::

        a_t = sum_i w_i * c_i[t - s_i] / sum_i w_i,     w_i = exp(-m * i)

    over the chunks ``c_i`` predicted at steps ``s_i`` with ``s_i <= t < s_i + K``,
    numbered ``i = 0, 1, ...`` from the **oldest** to the newest. Chunks that can no longer
    contribute are dropped.
"""
from __future__ import annotations

from typing import Callable
from collections import deque

import numpy as np

MODES = ("open_loop", "receding", "temporal_ensemble")


class ChunkExecutor:
    """Turns chunk predictions into one action per control step.

    Parameters: ``chunk_size`` ``K >= 1``; ``mode`` one of :data:`MODES`;
    ``n_exec`` (``receding`` only) in ``[1, K]``; ``m >= 0`` (``temporal_ensemble``
    only).  Invalid values raise ``ValueError``; arguments a mode does not use
    are not checked.

    :meth:`step` receives a zero-argument callable ``predict`` returning a chunk
    ``(K, A)`` and calls it **only on steps that need a new prediction**
    (rendering the camera image and running the network are the expensive
    parts).  It returns the action of the current step as a ``float64`` array of
    shape ``(A,)``.  A chunk of another shape raises ``ValueError``.
    :attr:`queries` counts the calls of ``predict`` since the last :meth:`reset`.
    """

    def __init__(self, chunk_size: int, mode: str = "temporal_ensemble", n_exec: int = 10,
                 m: float = 0.01) -> None:
        #validate and store, then reset
        self.chunk_size = int(chunk_size)
        self.mode = mode
        self.n_exec = int(n_exec)
        self.m = float(m)

        if self.chunk_size < 1 or self.mode not in MODES:
            raise ValueError("invalid chunk_size or execution mode")
        if self.mode == "receding" and not (1 <= self.n_exec <= self.chunk_size):
            raise ValueError("n_exec must be in [1, chunk_size] for receding mode")
        if self.mode == "temporal_ensemble" and self.m < 0.0:
            raise ValueError("m must be >= 0 for temporal_ensemble mode")

        self.reset()
    def reset(self) -> None:
        """Start a new episode: forget every stored prediction; ``t = 0``, ``queries = 0``."""
        #clear the state
        self._t = 0
        self._queries = 0
        self._current_chunk: np.ndarray | None = None
        self._history: deque[tuple[int, np.ndarray]] = deque()
    @property
    def queries(self) -> int:
        # number of predictions
        return self._queries

    def _query(self, predict: Callable[[], np.ndarray]) -> np.ndarray:
        chunk = np.asarray(predict(), dtype=np.float64)
        if chunk.ndim != 2 or chunk.shape[0] != self.chunk_size or chunk.shape[1] < 1:
            raise ValueError(f"expected chunk of shape ({self.chunk_size}, A), got {chunk.shape}")
        self._queries += 1
        return chunk

    def step(self, predict: Callable[[], np.ndarray]) -> np.ndarray:
        """The action for the current step (then advance to the next step)."""
        # predict when needed, select / ensemble, advance
        t = self._t
        if self.mode in ("open_loop", "receding"):
            horizon = self.chunk_size if self.mode == "open_loop" else self.n_exec
            offset = t % horizon
            if offset == 0 or self._current_chunk is None:
                self._current_chunk = self._query(predict)
            action = self._current_chunk[offset].copy()
        else:
            chunk = self._query(predict)
            while self._history and t - self._history[0][0] >= self.chunk_size:
                self._history.popleft()
            self._history.append((t, chunk))

            preds = np.stack([c[t - s] for s, c in self._history], axis=0)  # (N, A)
            weights = np.exp(-self.m * np.arange(len(self._history), dtype=np.float64))
            weights /= weights.sum()
            action = (weights[:, None] * preds).sum(axis=0)

        self._t += 1
        return np.asarray(action, dtype=np.float64)