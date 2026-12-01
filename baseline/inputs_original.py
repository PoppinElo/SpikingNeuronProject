"""
inputs.py
---------
Generates the afferent spike trains used to drive the SRM neuron.

Design
------
The notebook generates spikes one afferent at a time inside a Python
loop (O(N×T) Python iterations).  Here we vectorise the Poisson dynamics
across ALL afferents simultaneously using NumPy, which is O(T) Python
iterations regardless of N.

Mathematical fidelity
---------------------
The dynamics are identical to `my_poisson` in the notebook:

    rate_derivative[i] += 16 * λ * (rand1[i] - 0.5)
    rate_derivative[i]  = clip(rate_derivative[i], -40λ, +40λ)
    rate[i]            += rate_derivative[i] / 1000
    rate[i]             = clip(rate[i], 0, 2λ)
    spike[i]            = 1  if  rate[i]/1000 > rand2[i]  OR  silence[i] >= 49

The pattern is a 50-ms slice of already-generated Poisson spikes
copy-pasted at regular intervals onto the first `pattern_size` afferents
(same copy-paste strategy as the notebook).
"""

import numpy as np
from config import SimulationConfig


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _evolve_rates(
    rate: np.ndarray,
    rate_deriv: np.ndarray,
    rand1: np.ndarray,
    p_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Advance the smooth random firing-rate process by one timestep.

    Each afferent's firing rate follows a random-walk-like SDE discretised
    at dt=1 ms.  The rate itself is bounded in [0, 2λ] and its derivative
    in [-40λ, +40λ].

    Parameters
    ----------
    rate       : current rate  (Hz),  shape (N,)
    rate_deriv : current d(rate)/dt,  shape (N,)
    rand1      : uniform(0,1) draw,   shape (N,)
    p_lambda   : base rate parameter  (Hz)

    Returns
    -------
    Updated (rate, rate_deriv), both shape (N,).
    """
    rate_deriv = rate_deriv + 16.0 * p_lambda * (rand1 - 0.5)
    rate_deriv = np.clip(rate_deriv, -40.0 * p_lambda, 40.0 * p_lambda)

    rate = rate + rate_deriv / 1000.0
    rate = np.clip(rate, 0.0, 2.0 * p_lambda)

    return rate, rate_deriv


def _generate_raw_poisson(
    n_afferents: int,
    n_steps: int,
    p_lambda: float,
    max_silence: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a raw Poisson spike matrix of shape (n_afferents, n_steps).

    The loop runs over time (T iterations) and inside each step all N
    afferents are updated simultaneously with NumPy vector operations.
    """
    spike_matrix  = np.zeros((n_afferents, n_steps), dtype=np.float32)
    rate          = np.zeros(n_afferents)
    rate_deriv    = np.zeros(n_afferents)
    silence_count = np.zeros(n_afferents, dtype=np.int32)

    for t in range(n_steps):
        rand1 = rng.random(n_afferents)
        rand2 = rng.random(n_afferents)

        rate, rate_deriv = _evolve_rates(rate, rate_deriv, rand1, p_lambda)

        # Spike if Poisson threshold crossed OR silence limit reached
        fired = (rate / 1000.0 > rand2) | (silence_count >= max_silence)

        spike_matrix[:, t] = fired.astype(np.float32)

        # Update silence counters
        silence_count[fired]  = 0
        silence_count[~fired] += 1

    return spike_matrix


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_inputs(cfg: SimulationConfig) -> dict:
    """
    Build the full input spike matrix with an embedded repeating pattern.

    Returns a dict with keys:
        'spikes'          : float32 array (input_size, total_time)
                            full input (distractor + pattern merged)
        'pattern_mask'    : bool array (total_time,)
                            True at timesteps that belong to a pattern window
        'pattern_spikes'  : float32 array (input_size, total_time)
                            only the spikes that are part of the pattern
                            (zeros elsewhere), useful for raster colouring
        'pattern'         : float32 array (pattern_size, pattern_length)
                            the raw 50-ms pattern template
        'pattern_onsets'  : list[int]
                            start timestep of each pattern presentation
    """
    rng = np.random.default_rng(cfg.seed)

    # ── 1. Generate raw Poisson trains (extra buffer at start, discarded later)
    # The notebook prepends `pattern_interval` extra steps then discards them
    # to avoid boundary effects — we replicate that here.
    buffer     = cfg.pattern_interval
    total_raw  = cfg.total_time + buffer

    raw = _generate_raw_poisson(
        n_afferents = cfg.input_size,
        n_steps     = total_raw,
        p_lambda    = cfg.p_lambda,
        max_silence = cfg.max_silence,
        rng         = rng,
    )

    # ── 2. Extract the pattern template
    # Take the last `pattern_length` columns of the raw matrix restricted to
    # the first `pattern_size` afferents — identical to the notebook.
    pattern = raw[:cfg.pattern_size, -cfg.pattern_length:].copy()

    # ── 3. Copy-paste the pattern at regular intervals
    # Add a small random jitter to each onset (Gaussian, σ = pattern_length/4)
    # clipped to [0, total_raw], then round to nearest ms — same as notebook.
    spikes         = raw.copy()
    pattern_mask   = np.zeros(total_raw, dtype=bool)
    pattern_onsets_raw: list[int] = []

    t = 0
    while t < total_raw:
        jitter = int(np.round(rng.normal(0, cfg.pattern_length / 4)))
        onset  = int(np.clip(t + jitter, 0, total_raw - cfg.pattern_length))
        end    = onset + cfg.pattern_length

        # Only the first `pattern_size` afferents receive the pattern
        spikes[:cfg.pattern_size, onset:end] = pattern
        pattern_mask[onset:end] = True
        pattern_onsets_raw.append(onset)

        t += cfg.pattern_interval

    # ── 4. Discard the leading buffer (mirror of notebook's trim step)
    spikes       = spikes[:, buffer:]
    pattern_mask = pattern_mask[buffer:]

    # Shift onset indices to match trimmed timeline
    pattern_onsets = [
        o - buffer for o in pattern_onsets_raw
        if (o - buffer) >= 0 and (o - buffer + cfg.pattern_length) <= cfg.total_time
    ]

    # ── 5. Build pattern-only spike matrix (for raster colour coding)
    pattern_spikes = np.zeros_like(spikes)
    for onset in pattern_onsets:
        end = min(onset + cfg.pattern_length, cfg.total_time)
        pattern_spikes[:cfg.pattern_size, onset:end] = spikes[:cfg.pattern_size, onset:end]

    return {
        "spikes"         : spikes,
        "pattern_mask"   : pattern_mask,
        "pattern_spikes" : pattern_spikes,
        "pattern"        : pattern,
        "pattern_onsets" : pattern_onsets,
    }
