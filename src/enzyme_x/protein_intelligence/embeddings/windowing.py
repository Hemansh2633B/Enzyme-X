"""Long-sequence windowing (Phase 2 §5.4).

Long proteins are covered by overlapping windows — never silently
truncated. Overlapping residues are averaged across windows when
reconstructed (no double-counting), and every window boundary is recorded.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def compute_windows(length: int, *, max_residues: int, overlap: int) -> list[tuple[int, int]]:
    """Return ``[start, end)`` residue windows covering ``[0, length)``."""
    if length <= 0:
        return []
    if max_residues <= 0:
        raise ValueError("max_residues must be positive")
    if overlap < 0 or overlap >= max_residues:
        raise ValueError("overlap must satisfy 0 <= overlap < max_residues")
    if length <= max_residues:
        return [(0, length)]
    step = max_residues - overlap
    windows: list[tuple[int, int]] = []
    start = 0
    while start < length:
        end = min(start + max_residues, length)
        if windows and end <= windows[-1][1]:
            break
        windows.append((start, end))
        if end == length:
            break
        start += step
    return windows


class ResidueAccumulator:
    """Streaming per-residue reconstruction without double-counting overlaps.

    Each window contributes its residue vectors; a residue covered by
    multiple windows receives the *mean* of those contributions.
    """

    def __init__(self, length: int, dimension: int) -> None:
        import numpy as np

        self.length = length
        self.dimension = dimension
        self._sums = np.zeros((length, dimension), dtype=np.float64)
        self._counts = np.zeros((length,), dtype=np.int64)

    def add(self, start: int, vectors: np.ndarray) -> None:
        import numpy as np

        arr = np.asarray(vectors, dtype=np.float64)
        end = start + arr.shape[0]
        if start < 0 or end > self.length or arr.ndim != 2 or arr.shape[1] != self.dimension:
            raise ValueError(
                f"window [{start},{end}) with shape {arr.shape} does not fit "
                f"length={self.length} dimension={self.dimension}"
            )
        self._sums[start:end] += arr
        self._counts[start:end] += 1

    def finalize(self) -> np.ndarray:
        import numpy as np

        if self.length == 0:
            return np.zeros((0, self.dimension), dtype=np.float32)
        counts = self._counts.copy()
        counts[counts == 0] = 1  # uncovered residues stay zero; coverage is audited by callers
        return (self._sums / counts[:, None]).astype(np.float32)

    @property
    def covered(self) -> int:
        return int((self._counts > 0).sum())
