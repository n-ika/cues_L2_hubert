"""Step 3: average frames inside a segment so every token has the same shape."""
import numpy as np

from encoder import frame_centers


def pool_segment(hidden, start_s, end_s):
    """Mean over frames whose centres fall in [start_s, end_s).

    hidden : (n_layers + 1, n_frames, dim)
    returns: (n_layers + 1, dim) vector, and the number of frames actually inside
             the window (0 means we fell back to the single nearest frame).
    """
    centers = frame_centers(hidden.shape[1])
    idx = np.where((centers >= start_s) & (centers < end_s))[0]
    n_inside = len(idx)
    if n_inside == 0:
        idx = [int(np.argmin(np.abs(centers - (start_s + end_s) / 2)))]
    return hidden[:, idx, :].mean(axis=1), n_inside
