"""Measure the stacked bars in Razminia (2021), Fig. 3.36, printed p. 67.

The embedded bitmap is a resampled raster. Fit a monotone stack of discrete
colours before resampling, allowing layers of zero thickness. Counts measure
the drawing. A missing pixel does not establish that a cost was exactly zero.
"""

import numpy as np

# Top to bottom. The shade numbers identify colours, not verified pair IDs.
NAMES = ("constraint", "M3", "I3", "M2", "I2", "I1", "M1", "P3", "P2", "P1")
PALETTE = np.array(
    [
        (238, 173, 14),
        (39, 64, 139),
        (104, 131, 139),
        (53, 87, 188),
        (141, 177, 188),
        (178, 223, 238),
        (67, 110, 238),
        (139, 26, 26),
        (188, 35, 35),
        (238, 44, 44),
    ],
    dtype=float,
)
ROWS = 169
WINDOW = 5


def _weights():
    """Map the inferred original rows onto the embedded image rows 584…733."""
    # Red transition centroids fall on a lattice with period ~0.886 px.
    # Fitting the edge and spacing to RGB transitions refines that estimate.
    source = 583.699 + 0.886155 * (np.arange(-3, ROWS + 3) + 0.5)
    d = np.abs(np.arange(584, 734)[:, None] - source)
    # Catmull–Rom cubic kernel, radius two displayed pixels. Include white
    # padding during normalization. At most five source rows affect one pixel.
    w = np.where(d < 1, 1 - 2.5 * d**2 + 1.5 * d**3, -0.5 * (d - 1) * (d - 2) ** 2)
    w[d >= 2] = 0
    w /= w.sum(axis=1, keepdims=True)
    return w[:, 3:-3]


def _transitions():
    """List all nondecreasing five-colour windows and their four-colour overlaps."""
    n = len(PALETTE)
    candidates = np.indices((n,) * WINDOW).reshape(WINDOW, -1).T
    paths = candidates[(np.diff(candidates, axis=1) >= 0).all(axis=1)]
    # Prefix and suffix share the same lexicographic indexing of four colours.
    prefix = np.unique(paths[:, :-1], axis=0, return_inverse=True)[1].ravel()
    suffix = np.unique(paths[:, 1:], axis=0, return_inverse=True)[1].ravel()
    # Group paths by their ending state. Impossible predecessor slots will
    # index an extra column of infinite costs.
    incoming = np.full((suffix.max() + 1, n), len(paths))
    incoming[suffix, paths[:, 0]] = np.arange(len(paths))
    return paths, prefix, incoming


def read_bars(rgb):
    """Return integer row counts, shape (42, 10), in NAMES order.

    Pass the full 776 by 923 RGB image in 0–255 units. Each stack spans
    169 drawn rows for about 168 tick intervals. Adjacent colour boundaries
    round separately. At iteration 1 one mixed pixel fits I3 only loosely.
    """
    rgb = np.asarray(rgb, dtype=float)
    if rgb.shape != (776, 923, 3) or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 255:
        raise ValueError("Expected the 776 × 923 RGB panel in 0–255 units")
    x = np.rint(535.35 + 8.832 * np.arange(42)).astype(int)
    strips = rgb[584:734, x[:, None] + np.arange(-1, 2), :]
    pixels = np.median(strips, axis=2).transpose(1, 0, 2)
    w = _weights()
    background = (1 - w.sum(axis=1)) * 255
    last = np.max(np.where(w != 0, np.arange(ROWS), -1), axis=1)
    padded = np.pad(w, ((0, 0), (WINDOW - 1, 0)))
    paths, prefix, incoming = _transitions()
    colours = PALETTE[paths]

    # Dynamic programming. Score a displayed pixel as soon as its final
    # contributing source row is known. Retain the cheapest path into each
    # suffix state, independently for every bar.
    cost = np.full((len(x), len(incoming)), np.inf)
    cost[:, 0] = 0
    back = []
    for row in range(ROWS):
        score = cost[:, prefix]
        for y in np.flatnonzero(last == row):
            weight = padded[y, row : row + WINDOW]
            predicted = background[y] + np.einsum("i,nic->nc", weight, colours)
            error = pixels[:, y, None, :] - np.clip(predicted, 0, 255)
            score += np.sum(error**2, axis=2)
        score = np.pad(score, ((0, 0), (0, 1)), constant_values=np.inf)
        grouped = score[:, incoming]
        winner = grouped.argmin(axis=2)
        cost = grouped.min(axis=2)
        back.append(incoming[np.arange(len(incoming)), winner])

    counts = np.zeros((len(x), len(NAMES)), dtype=int)
    state = cost.argmin(axis=1)
    bars = np.arange(len(x))
    for choices in reversed(back):
        path = choices[bars, state]
        counts[bars, paths[path, -1]] += 1
        state = prefix[path]
    return counts
