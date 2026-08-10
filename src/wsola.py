"""WSOLA (Waveform Similarity Overlap-Add) baseline for time-scale modification."""

import numpy as np


def _hann_window(length: int) -> np.ndarray:
    return np.hanning(length).astype(np.float64)


def _extract_frame(
    x: np.ndarray,
    start: int,
    frame_length: int,
    win: np.ndarray,
) -> np.ndarray:
    """
    Extract a windowed frame from *x*, zero-padding at the end if needed.

    When *start* is near the file end, the last valid full-length region is
    used so synthesis still covers the full target duration.
    """
    n_input = len(x)
    if start + frame_length <= n_input:
        segment = x[start : start + frame_length]
    else:
        # Clamp to the last in-bounds start and pad trailing samples.
        start = max(0, n_input - frame_length)
        segment = np.zeros(frame_length, dtype=np.float64)
        available = x[start:n_input]
        segment[: len(available)] = available

    return segment * win


def wsola_tsm(
    x: np.ndarray,
    sr: int,
    alpha: float,
    frame_length: int = 1024,
    analysis_hop: int = 256,
    tolerance: int = 128,
) -> np.ndarray:
    """
    Time-scale modification using a simple WSOLA algorithm.

    Output position drives synthesis; the nominal input position is
    ``output_pos / alpha`` so the full input maps to the full target length.
    Normalized cross-correlation search is limited to a window around that
    nominal position (not an unconstrained cumulative pointer), which avoids
    stopping after only part of the input when ``alpha < 1``.

    Parameters
    ----------
    x : np.ndarray
        Input waveform.
    sr : int
        Sample rate (unused, kept for API consistency).
    alpha : float
        Time-stretch factor. ``alpha > 1`` slows down; ``alpha < 1`` speeds up.
    frame_length : int
        Frame length in samples.
    analysis_hop : int
        Nominal analysis hop. The synthesis hop is derived from it as
        ``round(alpha * analysis_hop)``; input positions are found by search
        rather than by a fixed analysis stride.
    tolerance : int
        Search radius (samples) for best overlap alignment.

    Returns
    -------
    y : np.ndarray
        Time-scaled waveform.
    """
    del sr

    if alpha <= 0:
        raise ValueError("alpha must be positive.")

    x = np.asarray(x, dtype=np.float64)
    win = _hann_window(frame_length)
    synthesis_hop = max(1, int(round(alpha * analysis_hop)))

    overlap = frame_length - synthesis_hop
    if overlap <= 0:
        raise ValueError("frame_length must be larger than synthesis_hop.")

    n_input = len(x)
    target_len = max(1, int(round(n_input * alpha)))

    # Allocate enough room for the last frame tail beyond target_len.
    buf_len = target_len + frame_length
    y = np.zeros(buf_len, dtype=np.float64)
    win_sum = np.zeros(buf_len, dtype=np.float64)

    output_pos = 0
    prev_tail = np.zeros(overlap, dtype=np.float64)

    # Fill output until the target duration is covered (not until a fixed
    # pre-sized buffer fills while input is barely consumed).
    while output_pos + frame_length <= target_len:
        # Map output time back to input: when output_pos == target_len, nominal ~ n_input.
        nominal_input_pos = int(round(output_pos / alpha))
        nominal_input_pos = min(max(0, nominal_input_pos), max(0, n_input - frame_length))

        if output_pos == 0:
            best_start = 0
        else:
            search_start = max(0, nominal_input_pos - tolerance)
            search_end = min(max(0, n_input - frame_length), nominal_input_pos + tolerance)

            best_corr = -np.inf
            best_start = nominal_input_pos

            for candidate in range(search_start, search_end + 1):
                candidate_frame = x[candidate : candidate + frame_length]
                candidate_overlap = candidate_frame[:overlap] * win[:overlap]
                denom = (
                    np.linalg.norm(candidate_overlap) * np.linalg.norm(prev_tail) + 1e-12
                )
                corr = float(np.dot(candidate_overlap, prev_tail) / denom)
                if corr > best_corr:
                    best_corr = corr
                    best_start = candidate

        frame = _extract_frame(x, best_start, frame_length, win)
        y[output_pos : output_pos + frame_length] += frame
        win_sum[output_pos : output_pos + frame_length] += win ** 2

        prev_tail = frame[-overlap:] if overlap > 0 else np.array([], dtype=np.float64)
        output_pos += synthesis_hop

    # Relative window-sum floor (see istft_synthesis): an absolute threshold
    # lets the near-zero window sum in the boundary ramp regions amplify the
    # edge samples into large spikes. Flooring at a fraction of the peak avoids
    # this without affecting the steady-state region.
    floor = 1e-2 * np.max(win_sum) if win_sum.size else 0.0
    nonzero = win_sum > floor
    y[nonzero] /= win_sum[nonzero]

    return y[:target_len].astype(np.float32)
