"""
generate_experimental_figures.py
---------------------------------
Generates publication-style experimental figures from saved simulation data.

Figures:
    1. Synaptic weight evolution during STDP learning.
    2. Final synaptic weight distributions.
    3. Postsynaptic neuronal activity.

Visual style follows visualization.py.
No simulation calculations or recorded data are modified.
"""

from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt


# ============================================================
# Paths and configuration
# ============================================================

ROOT = Path(__file__).resolve().parent

DIAGNOSTICS_DIR = ROOT / "output" / "diagnostics"
BASELINE_FILE = ROOT / "baseline" / "reference_original.npz"
ASSETS_DIR = ROOT / "assets"

PATTERN_SIZE = 1000

ASSETS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Aesthetic constants
# Shared with visualization.py
# ============================================================

BG     = "#0d1117"
FG     = "#e6edf3"
GRID   = "#21262d"
CYAN   = "#58a6ff"
AMBER  = "#f0a050"
CORAL  = "#ff7b72"
MINT   = "#3fb950"
PURPLE = "#bc8cff"
GREY   = "#484f58"


matplotlib.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "axes.edgecolor": GRID,
    "axes.labelcolor": FG,
    "xtick.color": FG,
    "ytick.color": FG,
    "text.color": FG,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "axes.grid": True,
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "savefig.facecolor": BG,
})


# ============================================================
# Shared plotting utilities
# ============================================================

def style_axis(ax):
    """Apply the project's dark visual identity to an axis."""

    ax.set_facecolor(BG)

    for spine in ax.spines.values():
        spine.set_color(GRID)

    ax.tick_params(colors=FG)

    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.title.set_color(FG)

    ax.grid(
        True,
        color=GRID,
        linewidth=0.5,
        alpha=0.8
    )


def style_legend(ax, **kwargs):
    """Apply consistent legend styling."""

    legend = ax.legend(
        framealpha=0.2,
        edgecolor=GRID,
        **kwargs
    )

    if legend is not None:
        for text in legend.get_texts():
            text.set_color(FG)


def find_active_intervals(mask):
    """Return start/end indices of contiguous active intervals."""

    padded = np.concatenate(([False], mask, [False]))
    transitions = np.diff(padded.astype(int))

    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)

    return zip(starts, ends)


def shade_pattern_windows(ax, mask):
    """Highlight pattern presentation windows using amber shading."""

    for start, end in find_active_intervals(mask):
        ax.axvspan(
            start,
            end,
            color=AMBER,
            alpha=0.08,
            linewidth=0,
            zorder=0
        )


# ============================================================
# Load experimental data
# ============================================================

synaptic_data = np.load(
    DIAGNOSTICS_DIR / "synaptic_state.npz"
)

baseline_data = np.load(BASELINE_FILE)

weights = synaptic_data["final_weights"]
snapshots = synaptic_data["weight_snapshots"]
snapshot_times = synaptic_data["weight_snapshot_times"]

membrane_potential = baseline_data["membrane_potential"]
neuron_spikes = baseline_data["neuron_spikes"].astype(bool)
pattern_mask = baseline_data["pattern_mask"].astype(bool)


assert weights.shape[0] == 2000
assert snapshots.shape[1] == 2000
assert membrane_potential.shape == neuron_spikes.shape
assert neuron_spikes.shape == pattern_mask.shape


# ============================================================
# Figure 1: Synaptic weight evolution
# ============================================================

pattern_weights = snapshots[:, :PATTERN_SIZE]
distractor_weights = snapshots[:, PATTERN_SIZE:]

pattern_means = pattern_weights.mean(axis=1)
distractor_means = distractor_weights.mean(axis=1)
global_means = snapshots.mean(axis=1)


fig, ax = plt.subplots(figsize=(12, 6))

fig.patch.set_facecolor(BG)

ax.plot(
    snapshot_times,
    pattern_means,
    color=CYAN,
    linewidth=2.5,
    label="Pattern-associated afferents",
    zorder=3
)

ax.plot(
    snapshot_times,
    distractor_means,
    color=PURPLE,
    linewidth=2.5,
    label="Distractor afferents",
    zorder=3
)

ax.plot(
    snapshot_times,
    global_means,
    color=AMBER,
    linestyle="--",
    linewidth=1.5,
    alpha=0.9,
    label="All synapses",
    zorder=2
)

ax.set_title(
    "Evolution of Synaptic Weights During STDP Learning",
    fontsize=13,
    pad=15
)

ax.set_xlabel("Simulation time (ms)")
ax.set_ylabel("Mean synaptic weight")

ax.set_xlim(snapshot_times[0], snapshot_times[-1])
ax.set_ylim(0, 1)

style_axis(ax)
style_legend(ax)

fig.tight_layout()

fig.savefig(
    ASSETS_DIR / "synaptic_weight_evolution.png",
    dpi=300,
    facecolor=BG,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# Figure 2: Final synaptic weight distributions
# ============================================================

pattern_final = weights[:PATTERN_SIZE]
distractor_final = weights[PATTERN_SIZE:]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5.5),
    facecolor=BG
)

ax_hist, ax_ecdf = axes

bins = np.linspace(0, 1, 41)


# ------------------------------------------------------------
# Left panel: normalized histograms
# ------------------------------------------------------------

ax_hist.hist(
    pattern_final,
    bins=bins,
    density=True,
    color=CYAN,
    alpha=0.65,
    label="Pattern-associated"
)

ax_hist.hist(
    distractor_final,
    bins=bins,
    density=True,
    color=PURPLE,
    alpha=0.65,
    label="Distractor"
)

ax_hist.axvline(
    pattern_final.mean(),
    color=CYAN,
    linestyle="--",
    linewidth=1.8,
    label=f"Pattern mean = {pattern_final.mean():.3f}"
)

ax_hist.axvline(
    distractor_final.mean(),
    color=PURPLE,
    linestyle=":",
    linewidth=1.8,
    label=f"Distractor mean = {distractor_final.mean():.3f}"
)

ax_hist.set_title("Final Weight Distributions")
ax_hist.set_xlabel("Synaptic weight")
ax_hist.set_ylabel("Probability density")

ax_hist.set_xlim(0, 1)

style_axis(ax_hist)
style_legend(ax_hist, fontsize=8)


# ------------------------------------------------------------
# Right panel: empirical cumulative distributions
# ------------------------------------------------------------

for values, color, label in [
    (pattern_final, CYAN, "Pattern-associated"),
    (distractor_final, PURPLE, "Distractor")
]:

    sorted_values = np.sort(values)

    cumulative = (
        np.arange(1, len(sorted_values) + 1)
        / len(sorted_values)
    )

    ax_ecdf.plot(
        sorted_values,
        cumulative,
        color=color,
        linewidth=2.2,
        label=label
    )

ax_ecdf.set_title("Empirical Cumulative Distribution")
ax_ecdf.set_xlabel("Synaptic weight")
ax_ecdf.set_ylabel("Cumulative proportion")

ax_ecdf.set_xlim(0, 1)
ax_ecdf.set_ylim(0, 1)

style_axis(ax_ecdf)
style_legend(ax_ecdf)

fig.suptitle(
    "Synaptic Weight Selectivity After STDP Learning",
    fontsize=14,
    fontweight="bold",
    color=FG,
    y=1.02
)

fig.tight_layout()

fig.savefig(
    ASSETS_DIR / "weight_distribution.png",
    dpi=300,
    facecolor=BG,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# Figure 3: Postsynaptic neuronal activity
# ============================================================

time = np.arange(len(membrane_potential))
spike_times = np.flatnonzero(neuron_spikes)

inside_pattern = pattern_mask[spike_times]
outside_pattern = ~inside_pattern

inside_spike_times = spike_times[inside_pattern]
outside_spike_times = spike_times[outside_pattern]


fig, axes = plt.subplots(
    2,
    1,
    figsize=(14, 7),
    sharex=True,
    facecolor=BG,
    gridspec_kw={
        "height_ratios": [3, 1],
        "hspace": 0.18
    }
)

ax_potential, ax_spikes = axes


# ------------------------------------------------------------
# Top panel: membrane potential
# ------------------------------------------------------------

shade_pattern_windows(ax_potential, pattern_mask)

ax_potential.plot(
    time,
    membrane_potential,
    color=CYAN,
    linewidth=0.75,
    label="Recorded membrane potential",
    zorder=3
)

# Threshold from the simulation configuration.
from config import SimulationConfig

cfg = SimulationConfig()
threshold = cfg.threshold_factor * cfg.input_size

ax_potential.axhline(
    threshold,
    color=AMBER,
    linestyle="--",
    linewidth=1.0,
    label="Threshold",
    zorder=2
)

ax_potential.set_title(
    "Postsynaptic Neuronal Activity",
    fontsize=13,
    pad=12
)

ax_potential.set_ylabel("Potential (a.u.)")

ax_potential.set_xlim(0, len(time) - 1)

style_axis(ax_potential)
style_legend(ax_potential)


# ------------------------------------------------------------
# Bottom panel: postsynaptic spike train
# ------------------------------------------------------------

shade_pattern_windows(ax_spikes, pattern_mask)

ax_spikes.vlines(
    inside_spike_times,
    ymin=0,
    ymax=1,
    color=MINT,
    linewidth=1.0,
    label="Inside pattern windows",
    zorder=3
)

ax_spikes.vlines(
    outside_spike_times,
    ymin=0,
    ymax=1,
    color=CORAL,
    linewidth=1.0,
    label="Outside pattern windows",
    zorder=3
)

ax_spikes.set_ylim(0, 1.2)
ax_spikes.set_yticks([])

ax_spikes.set_ylabel("Spikes")
ax_spikes.set_xlabel("Simulation time (ms)")

style_axis(ax_spikes)
style_legend(ax_spikes, fontsize=9)

fig.tight_layout()

fig.savefig(
    ASSETS_DIR / "neuronal_activity.png",
    dpi=300,
    facecolor=BG,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# Summary
# ============================================================

print("\nEXPERIMENTAL FIGURES GENERATED")
print("=" * 60)

for filename in [
    "synaptic_weight_evolution.png",
    "weight_distribution.png",
    "neuronal_activity.png"
]:

    path = ASSETS_DIR / filename

    print(
        f"{filename:38s} "
        f"{path.stat().st_size / 1024:.1f} KB"
    )

print("\nAll figures saved in:", ASSETS_DIR)
