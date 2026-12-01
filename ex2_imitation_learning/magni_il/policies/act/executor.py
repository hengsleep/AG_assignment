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
        # TODO(student): validate and store, then reset
        raise NotImplementedError("TODO(student): validate and store, then reset")

    def reset(self) -> None:
        """Start a new episode: forget every stored prediction; ``t = 0``, ``queries = 0``."""
        # TODO(student): clear the state
        raise NotImplementedError("TODO(student): clear the state")

    @property
    def queries(self) -> int:
        # TODO(student): number of predictions
        raise NotImplementedError("TODO(student): number of predictions")

    def step(self, predict: Callable[[], np.ndarray]) -> np.ndarray:
        """The action for the current step (then advance to the next step)."""
        # TODO(student): predict when needed, select / ensemble, advance
        raise NotImplementedError("TODO(student): predict when needed, select / ensemble, advance")
