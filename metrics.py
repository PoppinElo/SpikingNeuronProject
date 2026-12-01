"""
metrics.py
----------
Records all signals produced during the simulation loop and computes
the four performance metrics requested:

    1. Hit rate / False alarm rate  (per discharge, cumulative)
    2. Postsynaptic spike latency   (ms from pattern onset, per discharge)
    3. Synaptic weight distribution (snapshots every K ms)
    4. Signal-to-noise ratio        (peak potential: pattern vs distractor)

Everything is stored in plain Python lists / NumPy arrays so that the
Visualizer and Animator can consume them without any further coupling to
the simulation loop.
"""

import numpy as np
from config import SimulationConfig


class MetricsTracker:
    """
    Collects raw signals and computes derived metrics on the fly.

    Call `record(t, spike, u, pattern_mask, pattern_onsets, weights)` once
    per timestep inside the simulation loop.  After the loop, use the
    property accessors to retrieve ready-to-plot arrays.

    Parameters
    ----------
    cfg : SimulationConfig
    pattern_onsets : list[int]
        Start timestep of each pattern presentation (needed to compute latency).
    """

    def __init__(self, cfg: SimulationConfig, pattern_onsets: list[int]) -> None:
        self.cfg = cfg
        self.pattern_onsets = np.array(pattern_onsets, dtype=np.int32)

        T = cfg.total_time

        # ── Raw timeseries (one entry per ms) ─────────────────────────────────
        self.u_series      = np.zeros(T, dtype=np.float32)   # membrane potential
        self.spike_series  = np.zeros(T, dtype=np.float32)   # 0/1 output spikes
        self.pattern_series= np.zeros(T, dtype=bool)         # pattern mask

        # ── Per-discharge records ──────────────────────────────────────────────
        # Timestep of each discharge
        self.discharge_times: list[int] = []
        # Latency (ms from pattern onset).  NaN = false alarm (outside pattern)
        self.latencies: list[float] = []
        # Cumulative hit rate and false-alarm rate at each discharge
        self.hit_rates: list[float] = []
        self.fa_rates:  list[float] = []

        # Running counters for hit/FA
        self._n_hits = 0
        self._n_fas  = 0

        # ── Weight snapshots ───────────────────────────────────────────────────
        # List of (timestep, weight_array) tuples
        self.weight_snapshots: list[tuple[int, np.ndarray]] = []
        self._snapshot_interval = cfg.weight_snapshot_interval

        # ── SNR tracking ───────────────────────────────────────────────────────
        # Peak |u| inside pattern windows vs outside, sampled every ms
        self._peak_in_pattern:  list[float] = []
        self._peak_in_distract: list[float] = []
        # Smoothed SNR series (one point per snapshot interval)
        self.snr_times:  list[int]   = []
        self.snr_values: list[float] = []
        self._window_peak_pat = -np.inf
        self._window_peak_dis = -np.inf

    # ─────────────────────────────────────────────────────────────────────────
    # Main recording call (once per ms)
    # ─────────────────────────────────────────────────────────────────────────

    def record(
        self,
        t: int,
        spike: float,
        u: float,
        in_pattern: bool,
        weights: np.ndarray,
    ) -> None:
        """
        Record one timestep.

        Parameters
        ----------
        t          : current timestep index
        spike      : 1.0 if neuron fired, else 0.0
        u          : membrane potential
        in_pattern : True if t falls inside a pattern window
        weights    : current weight vector (only copied on snapshot steps)
        """
        # ── Raw series ────────────────────────────────────────────────────────
        self.u_series[t]       = u
        self.spike_series[t]   = spike
        self.pattern_series[t] = in_pattern

        # ── SNR accumulation ──────────────────────────────────────────────────
        if in_pattern:
            self._window_peak_pat = max(self._window_peak_pat, u)
        else:
            self._window_peak_dis = max(self._window_peak_dis, u)

        # ── Per-discharge metrics ─────────────────────────────────────────────
        if spike == 1.0:
            self.discharge_times.append(t)
            n_total = len(self.discharge_times)

            if in_pattern:
                # Compute latency: distance from the most recent pattern onset
                onset = self._find_pattern_onset(t)
                latency = float(t - onset) if onset is not None else np.nan
                self._n_hits += 1
            else:
                latency = np.nan   # convention: NaN = false alarm
                self._n_fas += 1

            self.latencies.append(latency)
            self.hit_rates.append(self._n_hits / n_total)
            self.fa_rates.append(self._n_fas  / n_total)

        # ── Weight snapshots ──────────────────────────────────────────────────
        if t % self._snapshot_interval == 0:
            if self.cfg.save_weight_snapshots:
                self.weight_snapshots.append((t, weights.copy()))

            # Flush SNR window
            if self._window_peak_pat > -np.inf and self._window_peak_dis > 0:
                snr = self._window_peak_pat / self._window_peak_dis
            else:
                snr = 1.0
            self.snr_times.append(t)
            self.snr_values.append(snr)
            self._window_peak_pat = -np.inf
            self._window_peak_dis = -np.inf

    # ─────────────────────────────────────────────────────────────────────────
    # Derived properties (ready for plotting)
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def n_discharges(self) -> int:
        return len(self.discharge_times)

    @property
    def discharge_indices(self) -> np.ndarray:
        """Index of each discharge in the sequence (0, 1, 2, …)."""
        return np.arange(self.n_discharges)

    @property
    def latency_array(self) -> np.ndarray:
        """Latency per discharge.  NaN = false alarm."""
        return np.array(self.latencies, dtype=np.float32)

    @property
    def hit_rate_array(self) -> np.ndarray:
        return np.array(self.hit_rates, dtype=np.float32)

    @property
    def fa_rate_array(self) -> np.ndarray:
        return np.array(self.fa_rates, dtype=np.float32)

    @property
    def weight_snapshot_times(self) -> np.ndarray:
        return np.array([t for t, _ in self.weight_snapshots])

    @property
    def weight_snapshot_arrays(self) -> list[np.ndarray]:
        return [w for _, w in self.weight_snapshots]

    # ─────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _find_pattern_onset(self, t: int) -> int | None:
        """
        Return the onset of the pattern presentation that contains timestep t.
        """
        pl = self.cfg.pattern_length
        # Find onsets whose window [onset, onset+pattern_length) contains t
        candidates = self.pattern_onsets[
            (self.pattern_onsets <= t) & (self.pattern_onsets + pl > t)
        ]
        return int(candidates[-1]) if len(candidates) > 0 else None
