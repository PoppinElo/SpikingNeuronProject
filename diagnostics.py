"""
diagnostics.py
--------------
Observational diagnostics for the SRM-STDP simulation.

This module does not modify the simulation or its mathematical operations.

Responsibilities
----------------
1. Record neuronal dynamics.
2. Record STDP statistics.
3. Analyze presynaptic input activity.
4. Export diagnostic datasets in compressed NPZ format.
"""

from pathlib import Path

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostic tracker
# ─────────────────────────────────────────────────────────────────────────────

class DiagnosticsTracker:
    """
    Collects observational data independently of MetricsTracker.

    Neuronal dynamics and STDP statistics have independent recording schedules.
    """

    DYNAMICS_FIELDS = (
        "weighted_input",
        "u_new",
        "u_m_pre_reset",
        "u_s_pre_reset",
        "u_m_post_reset",
        "u_s_post_reset",
        "u_current",
        "spike",
    )

    STDP_FIELDS = (
        "ltp_total",
        "ltp_n_changed",
        "ltp_max",
        "ltd_total",
        "ltd_n_changed",
        "ltd_max",
        "dW_p_mean",
        "dW_p_max",
        "dW_p_active",
        "dW_d_mean",
        "dW_d_max",
        "dW_d_active",
    )

    def __init__(self, cfg):
        self.cfg = cfg

        self.dynamics_times = []
        self.dynamics = {
            field: [] for field in self.DYNAMICS_FIELDS
        }

        self.stdp_times = []
        self.stdp = {
            field: [] for field in self.STDP_FIELDS
        }

        # Final synaptic state and weight snapshots
        self.final_synaptic_state = {}
        self.weight_snapshot_times = np.array([], dtype=np.int32)
        self.weight_snapshots = np.empty((0, 0), dtype=np.float32)

    def record_dynamics(self, t: int, info: dict) -> None:
        """Record neuronal dynamics at timestep t."""

        self.dynamics_times.append(t)

        for field in self.DYNAMICS_FIELDS:
            self.dynamics[field].append(info[field])

    def record_stdp(self, t: int, info: dict) -> None:
        """Record STDP statistics at timestep t."""

        self.stdp_times.append(t)

        for field in self.STDP_FIELDS:
            self.stdp[field].append(info[field])

    def record_synaptic_state(self, neuron, metrics) -> None:
        """
        Capture the final synaptic state and previously recorded weight snapshots.

        This operation is observational: it only copies existing values.
        """

        self.final_synaptic_state = {
            "final_weights": neuron.W.detach().cpu().numpy().copy(),
            "final_dW_p": neuron.dW_p.detach().cpu().numpy().copy(),
            "final_dW_d": neuron.dW_d.detach().cpu().numpy().copy(),
        }

        self.weight_snapshot_times = metrics.weight_snapshot_times.copy()

        snapshots = metrics.weight_snapshot_arrays

        if snapshots:
            self.weight_snapshots = np.stack(snapshots).copy()
        else:
            self.weight_snapshots = np.empty(
                (0, neuron.W.numel()),
                dtype=np.float32,
            )

    def save(self, output_dir: str | Path) -> None:
        """Save neuronal dynamics and STDP statistics."""

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        dynamics_data = {
            "times_ms": np.asarray(
                self.dynamics_times, dtype=np.int32
            )
        }

        for field, values in self.dynamics.items():
            dynamics_data[field] = np.asarray(values)

        np.savez_compressed(
            output_dir / "neuron_dynamics.npz",
            **dynamics_data,
        )

        stdp_data = {
            "times_ms": np.asarray(
                self.stdp_times, dtype=np.int32
            )
        }

        for field, values in self.stdp.items():
            stdp_data[field] = np.asarray(values)

        np.savez_compressed(
            output_dir / "stdp_statistics.npz",
            **stdp_data,
        )

        print(
            f"[diagnostics] Neuronal dynamics: "
            f"{len(self.dynamics_times)} observations"
        )

        print(
            f"[diagnostics] STDP statistics: "
            f"{len(self.stdp_times)} observations"
        )

        # Save final synaptic state and weight snapshots
        synaptic_data = {
            **self.final_synaptic_state,
            "weight_snapshot_times": self.weight_snapshot_times,
            "weight_snapshots": self.weight_snapshots,
        }

        np.savez_compressed(
            output_dir / "synaptic_state.npz",
            **synaptic_data,
        )

        print(
            f"[diagnostics] Synaptic state saved "
            f"| {len(self.weight_snapshot_times)} weight snapshots"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Input activity analysis
# ─────────────────────────────────────────────────────────────────────────────

def _isi_statistics(spikes: np.ndarray) -> tuple[np.ndarray, ...]:
    """
    Calculate inter-spike interval statistics for every afferent.

    ISIs are measured in milliseconds.

    Returns
    -------
    isi_count, isi_mean, isi_median, isi_std, isi_cv
    """

    n_afferents = spikes.shape[0]

    isi_count = np.zeros(n_afferents, dtype=np.int32)
    isi_mean = np.full(n_afferents, np.nan, dtype=np.float64)
    isi_median = np.full(n_afferents, np.nan, dtype=np.float64)
    isi_std = np.full(n_afferents, np.nan, dtype=np.float64)
    isi_cv = np.full(n_afferents, np.nan, dtype=np.float64)

    for i in range(n_afferents):

        spike_times = np.flatnonzero(spikes[i] > 0)

        if len(spike_times) < 2:
            continue

        isi = np.diff(spike_times).astype(np.float64)

        isi_count[i] = len(isi)
        isi_mean[i] = np.mean(isi)
        isi_median[i] = np.median(isi)
        isi_std[i] = np.std(isi)

        if isi_mean[i] > 0:
            isi_cv[i] = isi_std[i] / isi_mean[i]

    return (
        isi_count,
        isi_mean,
        isi_median,
        isi_std,
        isi_cv,
    )


def analyze_input_activity(data: dict, cfg) -> dict:
    """
    Analyze presynaptic activity without modifying the input data.

    Afferent groups
    ---------------
    pattern_associated:
        First cfg.pattern_size afferents.

    distractor:
        Remaining afferents.

    Temporal contexts
    -----------------
    pattern:
        Timesteps where pattern_mask is True.

    outside_pattern:
        Timesteps where pattern_mask is False.

    Note
    ----
    Group membership does not imply that an afferent only fires
    inside pattern windows.
    """

    spikes = data["spikes"]
    pattern_mask = data["pattern_mask"].astype(bool)

    n_afferents, total_time = spikes.shape

    n_pattern = cfg.pattern_size

    if not 0 <= n_pattern <= n_afferents:
        raise ValueError(
            "cfg.pattern_size must be between 0 and input_size."
        )

    # ── Per-afferent activity ─────────────────────────────────────────────

    spike_counts = np.count_nonzero(spikes > 0, axis=1)

    firing_rates_hz = (
        spike_counts / total_time * 1000.0
    )

    (
        isi_count,
        isi_mean,
        isi_median,
        isi_std,
        isi_cv,
    ) = _isi_statistics(spikes)

    # ── Temporal contexts ─────────────────────────────────────────────────

    n_pattern_ms = int(pattern_mask.sum())
    n_outside_ms = total_time - n_pattern_ms

    # Count spikes inside pattern windows.
    # This creates a temporary subset, but does not modify spikes.
    pattern_counts = np.count_nonzero(
        spikes[:, pattern_mask] > 0,
        axis=1,
    )

    outside_counts = spike_counts - pattern_counts

    # ── Group summaries ───────────────────────────────────────────────────

    groups = {
        "pattern_associated": np.arange(0, n_pattern),
        "distractor": np.arange(n_pattern, n_afferents),
    }

    results = {
        "spike_counts": spike_counts,
        "firing_rates_hz": firing_rates_hz,
        "isi_count": isi_count,
        "isi_mean_ms": isi_mean,
        "isi_median_ms": isi_median,
        "isi_std_ms": isi_std,
        "isi_cv": isi_cv,
        "pattern_spike_counts": pattern_counts,
        "outside_pattern_spike_counts": outside_counts,
    }

    for group_name, indices in groups.items():

        group_size = len(indices)

        group_total = int(spike_counts[indices].sum())
        group_pattern = int(pattern_counts[indices].sum())
        group_outside = int(outside_counts[indices].sum())

        results[f"{group_name}_n_afferents"] = group_size

        results[f"{group_name}_total_spikes"] = group_total

        results[f"{group_name}_rate_hz"] = (
            group_total / (group_size * total_time) * 1000.0
            if group_size > 0 else np.nan
        )

        results[f"{group_name}_pattern_spikes"] = group_pattern

        results[f"{group_name}_outside_pattern_spikes"] = group_outside

        results[f"{group_name}_pattern_rate_hz"] = (
            group_pattern / (group_size * n_pattern_ms) * 1000.0
            if group_size > 0 and n_pattern_ms > 0 else np.nan
        )

        results[f"{group_name}_outside_pattern_rate_hz"] = (
            group_outside / (group_size * n_outside_ms) * 1000.0
            if group_size > 0 and n_outside_ms > 0 else np.nan
        )

    # ── Global temporal summaries ─────────────────────────────────────────

    total_spikes = int(spike_counts.sum())
    total_pattern_spikes = int(pattern_counts.sum())
    total_outside_spikes = int(outside_counts.sum())

    results.update({
        "total_time_ms": total_time,
        "n_afferents": n_afferents,
        "pattern_duration_ms": n_pattern_ms,
        "outside_pattern_duration_ms": n_outside_ms,
        "total_spikes": total_spikes,
        "total_pattern_spikes": total_pattern_spikes,
        "total_outside_pattern_spikes": total_outside_spikes,
        "global_rate_hz": (
            total_spikes / (n_afferents * total_time) * 1000.0
        ),
        "global_pattern_rate_hz": (
            total_pattern_spikes / (n_afferents * n_pattern_ms) * 1000.0
            if n_pattern_ms > 0 else np.nan
        ),
        "global_outside_pattern_rate_hz": (
            total_outside_spikes / (n_afferents * n_outside_ms) * 1000.0
            if n_outside_ms > 0 else np.nan
        ),
    })

    return results


def save_input_statistics(
    statistics: dict,
    output_dir: str | Path,
) -> None:
    """Save input activity statistics in compressed NPZ format."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_dir / "input_statistics.npz",
        **statistics,
    )

    print("[diagnostics] Input statistics saved.")

def save_input_data(data: dict, output_dir: str | Path) -> None:
    """
    Save the original input data for subsequent analysis.

    No transformations are applied to the input arrays.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fields = (
        "spikes",
        "pattern_spikes",
        "pattern_mask",
        "pattern_onsets",
        "pattern",
    )

    input_data = {
        key: data[key]
        for key in fields
        if key in data
    }

    np.savez_compressed(
        output_dir / "input_spikes.npz",
        **input_data,
    )

    print("[diagnostics] Original input data saved.")