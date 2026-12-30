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


def segment_frames(hidden, start_s, end_s):
    """The frames themselves (not their mean), chosen exactly as pool_segment chooses them.

    returns: (n_layers + 1, k, dim) with k >= 1, and the number of frames inside the window
             (0 = the single nearest frame was used).
    """
    centers = frame_centers(hidden.shape[1])
    idx = np.where((centers >= start_s) & (centers < end_s))[0]
    n_inside = len(idx)
    if n_inside == 0:
        idx = np.array([int(np.argmin(np.abs(centers - (start_s + end_s) / 2)))])
    return hidden[:, idx, :], n_inside
