"""
generate_additional_figures.py
------------------------------
Generates six experimental figures from previously exported NPZ files.

This script is strictly observational:
- It does not run the simulation.
- It does not modify any simulation data.
- It does not change neuronal or STDP calculations.
"""

from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from config import SimulationConfig


# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent
DIAG = ROOT / "output" / "diagnostics"
BASELINE = ROOT / "baseline" / "reference_original.npz"
ASSETS = ROOT / "assets"

ASSETS.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Visual style — consistent with visualization.py
# ─────────────────────────────────────────────────────────────────────────────

BG = "#0d1117"
FG = "#e6edf3"
GRID = "#21262d"
CYAN = "#58a6ff"
AMBER = "#f0a050"
CORAL = "#ff7b72"
MINT = "#3fb950"
PURPLE = "#bc8cff"
GREY = "#484f58"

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
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "legend.facecolor": BG,
    "legend.edgecolor": GRID,
    "savefig.facecolor": BG,
})

WEIGHT_CMAP = LinearSegmentedColormap.from_list(
    "weight_cmap",
    [GREY, CYAN],
)


def save_figure(fig, filename):
    """Save and close a figure."""
    path = ASSETS / filename
    fig.savefig(
        path,
        dpi=220,
        bbox_inches="tight",
        facecolor=BG,
    )
    plt.close(fig)
    print(f"[saved] {path.relative_to(ROOT)}")


def moving_average(values, window):
    """
    Centered moving average using only complete windows.

    This is a visualization transform. Original observations are unchanged.
    """
    values = np.asarray(values, dtype=np.float64)

    if len(values) < window:
        raise ValueError("Moving-average window exceeds data length.")

    kernel = np.ones(window, dtype=np.float64) / window
    smoothed = np.convolve(values, kernel, mode="valid")

    return smoothed


# ─────────────────────────────────────────────────────────────────────────────
# Load exported data
# ─────────────────────────────────────────────────────────────────────────────

required_files = [
    DIAG / "synaptic_state.npz",
    DIAG / "stdp_statistics.npz",
    DIAG / "input_statistics.npz",
    DIAG / "stdp_events.npz",
    BASELINE,
]

for path in required_files:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

with (
    np.load(DIAG / "synaptic_state.npz") as syn,
    np.load(DIAG / "stdp_statistics.npz") as stdp,
    np.load(DIAG / "input_statistics.npz") as inputs,
    np.load(DIAG / "stdp_events.npz") as events,
    np.load(BASELINE) as ref,
):
    # Synaptic state
    weight_snapshots = syn["weight_snapshots"].copy()
    snapshot_times = syn["weight_snapshot_times"].copy()
    final_weights = syn["final_weights"].copy()

    # STDP statistics
    stdp_times = stdp["times_ms"].copy()
    ltp_total = stdp["ltp_total"].copy()
    ltd_total = stdp["ltd_total"].copy()

    dW_p_mean = stdp["dW_p_mean"].copy()
    dW_d_mean = stdp["dW_d_mean"].copy()
    dW_p_active = stdp["dW_p_active"].copy()
    dW_d_active = stdp["dW_d_active"].copy()

    # Input statistics
    firing_rates = inputs["firing_rates_hz"].copy()

    # Original reference data
    neuron_spikes = ref["neuron_spikes"].copy()
    pattern_onsets = ref["pattern_onsets"].copy()

    # Individual STDP events
    event_type = events["event_type"].copy()
    event_delta_t = events["delta_t_ms"].copy()
    event_dw_requested = events["delta_w_requested"].copy()
    event_dw_effective = events["delta_w_effective"].copy()

# ─────────────────────────────────────────────────────────────────────────────
# Structural validation
# ─────────────────────────────────────────────────────────────────────────────

if weight_snapshots.ndim != 2:
    raise ValueError("weight_snapshots must be a 2D array.")

if weight_snapshots.shape[0] != len(snapshot_times):
    raise ValueError("Snapshot times and weight snapshots do not match.")

if weight_snapshots.shape[1] != len(firing_rates):
    raise ValueError("Number of synapses and afferent rates do not match.")

if len(firing_rates) % 2 != 0:
    raise ValueError(
        "This figure script expects two equally sized afferent groups."
    )

if not (
    len(stdp_times)
    == len(ltp_total)
    == len(ltd_total)
    == len(dW_p_mean)
    == len(dW_d_mean)
    == len(dW_p_active)
    == len(dW_d_active)
):
    raise ValueError("STDP arrays have inconsistent lengths.")

if not (
    len(event_type)
    == len(event_delta_t)
    == len(event_dw_requested)
    == len(event_dw_effective)
):
    raise ValueError("STDP event arrays have inconsistent lengths.")

if not np.all(np.isin(event_type, [-1, 1])):
    raise ValueError("Unexpected STDP event types.")

if not np.all(np.isfinite(event_dw_requested)) or not np.all(
    np.isfinite(event_dw_effective)
):
    raise ValueError("STDP event archive contains non-finite values.")

if np.any(event_delta_t[event_type == 1] <= 0):
    raise ValueError("LTP events must have positive delta_t.")

if np.any(event_delta_t[event_type == -1] > 0):
    raise ValueError("LTD events must have non-positive delta_t.")

if len(neuron_spikes) == 0 or len(pattern_onsets) == 0:
    raise ValueError("Reference neuronal response data is empty.")

n_afferents = len(firing_rates)
n_pattern = n_afferents // 2
pattern_length_ms = 50

if weight_snapshots.shape[1] != n_afferents:
    raise ValueError("Unexpected synaptic snapshot dimensions.")

print("\n========== FIGURE GENERATION ==========")
print(f"Afferents:             {n_afferents}")
print(f"Pattern-associated:    {n_pattern}")
print(f"Distractors:           {n_afferents - n_pattern}")
print(f"Weight snapshots:      {len(snapshot_times)}")
print(f"STDP observations:     {len(stdp_times)}")
print(f"Pattern presentations: {len(pattern_onsets)}")

# ─────────────────────────────────────────────────────────────────────────────
# STDP learning window — theoretical learning rule
# ─────────────────────────────────────────────────────────────────────────────

cfg = SimulationConfig()

A_p = cfg.A_p
A_d = cfg.A_d
tau_p = cfg.tau_p
tau_d = cfg.tau_d

# Time difference: postsynaptic spike time - presynaptic spike time.
delta_t = np.linspace(-100, 100, 2001)

stdp_window = np.zeros_like(delta_t)

# LTD: postsynaptic spike precedes presynaptic spike.
ltd_mask = delta_t < 0

stdp_window[ltd_mask] = (
    -A_d * np.exp(delta_t[ltd_mask] / tau_d)
)

# LTP: presynaptic spike precedes postsynaptic spike.
ltp_mask = delta_t > 0

stdp_window[ltp_mask] = (
    A_p * np.exp(-delta_t[ltp_mask] / tau_p)
)

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    delta_t,
    stdp_window,
    color=CYAN,
    linewidth=2.5,
    label="STDP learning window",
)

ax.fill_between(
    delta_t,
    0,
    stdp_window,
    where=delta_t < 0,
    color=CORAL,
    alpha=0.25,
    label="LTD",
)

ax.fill_between(
    delta_t,
    0,
    stdp_window,
    where=delta_t > 0,
    color=MINT,
    alpha=0.25,
    label="LTP",
)

ax.axhline(
    0,
    color=FG,
    linewidth=0.8,
    alpha=0.7,
)

ax.axvline(
    0,
    color=AMBER,
    linestyle="--",
    linewidth=1.2,
    alpha=0.9,
)

ax.set_xlabel(
    r"Spike-time difference $\Delta t = t_{post} - t_{pre}$ (ms)"
)

ax.set_ylabel(r"Synaptic weight change $\Delta w$")

ax.set_title("Spike-Timing-Dependent Plasticity Learning Window")

ax.text(
    -65,
    -A_d * 0.65,
    "LTD\nPost before pre",
    color=CORAL,
    ha="center",
    fontsize=10,
    fontweight="bold",
)

ax.text(
    45,
    A_p * 0.65,
    "LTP\nPre before post",
    color=MINT,
    ha="center",
    fontsize=10,
    fontweight="bold",
)

ax.legend(framealpha=0.25)

ax.set_xlim(-100, 100)

ax.set_ylim(
    -A_d * 1.15,
    A_p * 1.15,
)

fig.tight_layout()

save_figure(fig, "stdp_learning_window.png")

print("\n========== STDP LEARNING WINDOW ==========")
print(f"A_p:       {A_p}")
print(f"A_d:       {A_d}")
print(f"tau_p:     {tau_p} ms")
print(f"tau_d:     {tau_d} ms")

# ─────────────────────────────────────────────────────────────────────────────
# 1. Synaptic weight evolution heatmap
# ─────────────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(15, 8))

image = ax.imshow(
    weight_snapshots.T,
    origin="lower",
    aspect="auto",
    interpolation="nearest",
    cmap=WEIGHT_CMAP,
    vmin=0,
    vmax=1,
    extent=[
        snapshot_times[0],
        snapshot_times[-1],
        0,
        n_afferents,
    ],
)

ax.axhline(
    n_pattern,
    color=AMBER,
    linestyle="--",
    linewidth=1.2,
    alpha=0.9,
)

ax.set_yticks([
    n_pattern / 2,
    n_pattern + (n_afferents - n_pattern) / 2,
])

ax.set_yticklabels([
    f"Pattern-associated\n(0–{n_pattern - 1})",
    f"Distractors\n({n_pattern}–{n_afferents - 1})",
])

ax.set_xlabel("Simulation time (ms)")
ax.set_ylabel("Afferent / synapse index")
ax.set_title("Synaptic Weight Evolution — All Afferents")

cbar = fig.colorbar(image, ax=ax, pad=0.02)
cbar.set_label("Synaptic weight")

ax.grid(False)

save_figure(fig, "synaptic_weight_heatmap.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Long-term potentiation vs. long-term depression
# ─────────────────────────────────────────────────────────────────────────────

window_ms = 250

ltp_smooth = moving_average(ltp_total, window_ms)
ltd_smooth = moving_average(ltd_total, window_ms)

smooth_times = (
    stdp_times[:len(ltp_smooth)]
    + (window_ms - 1) / 2
)

fig, ax = plt.subplots(figsize=(15, 6))

ax.plot(
    stdp_times,
    ltp_total,
    color=MINT,
    alpha=0.12,
    linewidth=0.5,
    label="LTP — per timestep",
)

ax.plot(
    stdp_times,
    ltd_total,
    color=CORAL,
    alpha=0.12,
    linewidth=0.5,
    label="LTD — per timestep",
)

ax.plot(
    smooth_times,
    ltp_smooth,
    color=MINT,
    linewidth=2,
    label=f"LTP — {window_ms} ms moving average",
)

ax.plot(
    smooth_times,
    ltd_smooth,
    color=CORAL,
    linewidth=2,
    label=f"LTD — {window_ms} ms moving average",
)

ax.set_xlabel("Simulation time (ms)")
ax.set_ylabel("Total weight change per timestep")
ax.set_title("Long-Term Potentiation vs. Long-Term Depression")
ax.legend(ncol=2, framealpha=0.25)

save_figure(fig, "stdp_ltp_ltd_dynamics.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Synaptic trace dynamics
# ─────────────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(
    2,
    1,
    figsize=(15, 10),
    sharex=True,
)

# Mean trace amplitudes
axes[0].plot(
    stdp_times,
    dW_p_mean,
    color=MINT,
    linewidth=1.1,
    label=r"Mean potentiation trace ($dW_p$)",
)

axes[0].plot(
    stdp_times,
    dW_d_mean,
    color=CORAL,
    linewidth=1.1,
    label=r"Mean depression trace ($dW_d$)",
)

axes[0].set_ylabel("Mean trace amplitude")
axes[0].set_title("Mean Synaptic Trace Amplitudes")
axes[0].legend(framealpha=0.25)

# Number of active traces
axes[1].plot(
    stdp_times,
    dW_p_active,
    color=MINT,
    linewidth=1.0,
    label=r"Active potentiation traces ($dW_p$)",
)

axes[1].plot(
    stdp_times,
    dW_d_active,
    color=CORAL,
    linewidth=1.0,
    label=r"Active depression traces ($dW_d$)",
)

axes[1].set_xlabel("Simulation time (ms)")
axes[1].set_ylabel("Number of active traces")
axes[1].set_title("Active Synaptic Traces")
axes[1].legend(framealpha=0.25)

fig.suptitle(
    "STDP Trace Dynamics",
    fontsize=14,
    fontweight="bold",
)

fig.tight_layout(rect=[0, 0, 1, 0.96])

save_figure(fig, "stdp_trace_dynamics.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Postsynaptic latency distribution
# ─────────────────────────────────────────────────────────────────────────────

first_spike_latencies = []
missed_presentations = []

for presentation_idx, onset in enumerate(pattern_onsets):
    start = int(onset)
    end = min(start + pattern_length_ms, len(neuron_spikes))

    response = np.flatnonzero(neuron_spikes[start:end] > 0)

    if len(response) == 0:
        missed_presentations.append(presentation_idx)
    else:
        first_spike_latencies.append(int(response[0]))

latencies = np.asarray(first_spike_latencies, dtype=np.int32)

if len(latencies) == 0:
    raise ValueError("No postsynaptic responses found in pattern windows.")

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 5.5),
)

# Histogram
bins = np.arange(-0.5, pattern_length_ms + 1.5, 2)

axes[0].hist(
    latencies,
    bins=bins,
    color=CYAN,
    alpha=0.8,
    edgecolor=BG,
)

axes[0].axvline(
    np.mean(latencies),
    color=AMBER,
    linestyle="--",
    linewidth=1.5,
    label=f"Mean = {np.mean(latencies):.2f} ms",
)

axes[0].axvline(
    np.median(latencies),
    color=PURPLE,
    linestyle=":",
    linewidth=1.5,
    label=f"Median = {np.median(latencies):.2f} ms",
)

axes[0].set_xlabel("First-spike latency (ms)")
axes[0].set_ylabel("Number of presentations")
axes[0].set_title("Latency Histogram")
axes[0].legend(framealpha=0.25)

# Empirical cumulative distribution
sorted_latencies = np.sort(latencies)
cumulative = np.arange(1, len(sorted_latencies) + 1) / len(sorted_latencies)

axes[1].step(
    sorted_latencies,
    cumulative * 100,
    where="post",
    color=CYAN,
    linewidth=2,
)

axes[1].axvline(
    np.mean(latencies),
    color=AMBER,
    linestyle="--",
    linewidth=1.2,
)

axes[1].set_xlim(0, pattern_length_ms)
axes[1].set_ylim(0, 105)
axes[1].set_xlabel("First-spike latency (ms)")
axes[1].set_ylabel("Presentations (%)")
axes[1].set_title("Empirical Cumulative Distribution")

fig.suptitle(
    "Postsynaptic Latency Distribution",
    fontsize=14,
    fontweight="bold",
)

fig.tight_layout(rect=[0, 0, 1, 0.94])

save_figure(fig, "postsynaptic_latency_distribution.png")

print(
    f"[latency] Detected presentations: {len(latencies)}/{len(pattern_onsets)}"
)
print(f"[latency] Missed presentations: {len(missed_presentations)}")
print(f"[latency] Mean: {np.mean(latencies):.3f} ms")
print(f"[latency] Median: {np.median(latencies):.3f} ms")
print(f"[latency] Std: {np.std(latencies):.3f} ms")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Pattern-aligned neuronal response
# ─────────────────────────────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(14, 8))

for presentation_idx, onset in enumerate(pattern_onsets):
    start = int(onset)
    end = min(start + pattern_length_ms, len(neuron_spikes))

    relative_spikes = (
        np.flatnonzero(neuron_spikes[start:end] > 0)
    )

    if len(relative_spikes):
        ax.scatter(
            relative_spikes,
            np.full(len(relative_spikes), presentation_idx),
            color=CYAN,
            s=9,
            linewidths=0,
            alpha=0.85,
            rasterized=True,
        )

ax.axvline(
    0,
    color=AMBER,
    linestyle="--",
    linewidth=1.5,
    label="Pattern onset",
)

if len(latencies):
    ax.axvline(
        np.mean(latencies),
        color=MINT,
        linestyle=":",
        linewidth=1.5,
        label=f"Mean first-spike latency = {np.mean(latencies):.2f} ms",
    )

ax.set_xlim(0, pattern_length_ms)
ax.set_ylim(-1, len(pattern_onsets))
ax.set_xlabel("Time relative to pattern onset (ms)")
ax.set_ylabel("Pattern presentation")
ax.set_title(
    "Pattern-Aligned Postsynaptic Response"
    f" — {len(pattern_onsets)} Presentations"
)
ax.legend(framealpha=0.25)

save_figure(fig, "pattern_aligned_response.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Input firing-rate distributions
# ─────────────────────────────────────────────────────────────────────────────

pattern_rates = firing_rates[:n_pattern]
distractor_rates = firing_rates[n_pattern:]

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 5.5),
    gridspec_kw={"width_ratios": [2, 1]},
)

# Overlaid distributions
bins = np.linspace(
    min(firing_rates.min(), 0),
    firing_rates.max() * 1.02,
    45,
)

axes[0].hist(
    pattern_rates,
    bins=bins,
    density=True,
    color=CYAN,
    alpha=0.45,
    label="Pattern-associated",
)

axes[0].hist(
    distractor_rates,
    bins=bins,
    density=True,
    color=PURPLE,
    alpha=0.45,
    label="Distractors",
)

axes[0].axvline(
    np.mean(pattern_rates),
    color=CYAN,
    linestyle="--",
    linewidth=1.5,
    label=f"Pattern mean = {np.mean(pattern_rates):.2f} Hz",
)

axes[0].axvline(
    np.mean(distractor_rates),
    color=PURPLE,
    linestyle=":",
    linewidth=1.5,
    label=f"Distractor mean = {np.mean(distractor_rates):.2f} Hz",
)

axes[0].set_xlabel("Mean firing rate (Hz)")
axes[0].set_ylabel("Probability density")
axes[0].set_title("Afferent Firing-Rate Distributions")
axes[0].legend(framealpha=0.25)

# Boxplots
box = axes[1].boxplot(
    [pattern_rates, distractor_rates],
    labels=["Pattern-\nassociated", "Distractors"],
    patch_artist=True,
    showfliers=False,
    medianprops={"color": FG, "linewidth": 1.5},
)

box["boxes"][0].set_facecolor(CYAN)
box["boxes"][1].set_facecolor(PURPLE)

for patch in box["boxes"]:
    patch.set_alpha(0.65)

axes[1].set_ylabel("Mean firing rate (Hz)")
axes[1].set_title("Rate Comparison")

fig.suptitle(
    "Input Firing-Rate Distributions",
    fontsize=14,
    fontweight="bold",
)

fig.tight_layout(rect=[0, 0, 1, 0.94])

save_figure(fig, "input_firing_rate_distribution.png")



# ─────────────────────────────────────────────────────────────────────────────
# 7. Empirical STDP event response
# ─────────────────────────────────────────────────────────────────────────────

def summarize_stdp_events(event_mask):
    """
    Aggregate individual STDP events by integer spike-time difference.

    Returns event counts, mean requested/effective weight changes,
    and population standard deviation of effective changes.
    """
    dt = event_delta_t[event_mask]
    requested = event_dw_requested[event_mask]
    effective = event_dw_effective[event_mask]

    if len(dt) == 0:
        raise ValueError("No STDP events available for one event category.")

    unique_dt, inverse, counts = np.unique(
        dt,
        return_inverse=True,
        return_counts=True,
    )

    requested_mean = (
        np.bincount(inverse, weights=requested) / counts
    )
    effective_mean = (
        np.bincount(inverse, weights=effective) / counts
    )

    effective_squared_mean = (
        np.bincount(inverse, weights=effective ** 2) / counts
    )

    effective_variance = np.maximum(
        effective_squared_mean - effective_mean ** 2,
        0.0,
    )
    effective_std = np.sqrt(effective_variance)

    return (
        unique_dt,
        counts,
        requested_mean,
        effective_mean,
        effective_std,
    )


ltp_events = event_type == 1
ltd_events = event_type == -1

ltp_summary = summarize_stdp_events(ltp_events)
ltd_summary = summarize_stdp_events(ltd_events)


fig, ax = plt.subplots(figsize=(13, 7.5))

# Both STDP branches share one coordinate system.
series = [
    (
        "LTP",
        ltp_summary,
        MINT,
        lambda dt: A_p * np.exp(-(dt - 1) / tau_p),
    ),
    (
        "LTD",
        ltd_summary,
        CORAL,
        lambda dt: -A_d * np.exp((dt - 1) / tau_d),
    ),
]

all_y_values = []

for category, summary, color, theoretical in series:
    dt, counts, requested_mean, effective_mean, effective_std = summary

    theoretical_mean = theoretical(dt)

    lower = effective_mean - effective_std
    upper = effective_mean + effective_std

    all_y_values.extend([
        theoretical_mean,
        requested_mean,
        effective_mean,
        lower,
        upper,
    ])

    # Event-level dispersion.
    ax.fill_between(
        dt,
        lower,
        upper,
        color=color,
        alpha=0.18,
        label=f"{category} effective ± 1 SD",
        zorder=2,
    )

    # Theoretical discrete-time trace response.
    ax.plot(
        dt,
        theoretical_mean,
        color=AMBER,
        linestyle="--",
        linewidth=2,
        label=f"{category} theoretical trace",
        zorder=4,
    )

    # Mean requested weight change.
    ax.plot(
        dt,
        requested_mean,
        color=CYAN,
        linestyle=":",
        linewidth=2,
        marker=".",
        markersize=4,
        label=f"{category} mean requested Δw",
        zorder=5,
    )

    # Mean effective weight change.
    ax.plot(
        dt,
        effective_mean,
        color=color,
        linewidth=2,
        marker="o",
        markersize=3,
        label=f"{category} mean effective Δw",
        zorder=6,
    )

# Shared axis limits, including the dispersion bands.
all_y_values = np.concatenate(all_y_values)
y_max = np.max(np.abs(all_y_values)) * 1.12

all_dt = np.concatenate([
    ltp_summary[0],
    ltd_summary[0],
])

x_min = all_dt.min()
x_max = all_dt.max()
x_padding = (x_max - x_min) * 0.04

ax.set_xlim(x_min - x_padding, x_max + x_padding)
ax.set_ylim(-y_max, y_max)

# Cartesian axes crossing at the origin.
ax.spines["left"].set_position(("data", 0))
ax.spines["bottom"].set_position(("data", 0))

ax.spines["left"].set_color(FG)
ax.spines["bottom"].set_color(FG)
ax.spines["left"].set_linewidth(1.1)
ax.spines["bottom"].set_linewidth(1.1)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.tick_params(axis="both", colors=FG)
ax.grid(
    True,
    color=GRID,
    linewidth=0.7,
    alpha=0.8,
)
ax.set_axisbelow(True)

ax.set_xlabel(
    r"Spike-time difference $\Delta t = t_{post} - t_{pre}$ (ms)"
)
ax.set_ylabel(r"Synaptic weight change $\Delta w$")

ax.xaxis.set_label_coords(0.5, -0.09)
ax.yaxis.set_label_coords(-0.09, 0.5)

# Identify the two learning branches in their respective quadrants.
ltp_dt, ltp_counts, *_ = ltp_summary
ltd_dt, ltd_counts, *_ = ltd_summary

ax.text(
    0.97,
    0.95,
    f"LTP\n{int(np.sum(ltp_counts)):,} events | "
    f"{len(ltp_dt)} Δt bins",
    transform=ax.transAxes,
    color=MINT,
    fontsize=9,
    fontweight="bold",
    ha="right",
    va="top",
)

ax.text(
    0.03,
    0.05,
    f"LTD\n{int(np.sum(ltd_counts)):,} events | "
    f"{len(ltd_dt)} Δt bins",
    transform=ax.transAxes,
    color=CORAL,
    fontsize=9,
    fontweight="bold",
    ha="left",
    va="bottom",
)

fig.suptitle(
    "Empirical STDP Event Response",
    fontsize=14,
    fontweight="bold",
)

ax.legend(
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    framealpha=0.25,
    fontsize=8,
)

fig.subplots_adjust(
    left=0.12,
    right=0.76,
    bottom=0.16,
    top=0.88,
)

save_figure(fig, "stdp_empirical_analysis.png")


print("\\n========== EMPIRICAL STDP EVENT ANALYSIS ==========")

for category, event_mask, summary in [
    ("LTP", ltp_events, ltp_summary),
    ("LTD", ltd_events, ltd_summary),
]:
    dt, counts, requested_mean, effective_mean, effective_std = summary

    category_requested = event_dw_requested[event_mask]
    category_effective = event_dw_effective[event_mask]

    print(f"\\n{category}")
    print(f"Events:                 {int(np.sum(counts)):,}")
    print(f"Δt range:               {dt.min()} to {dt.max()} ms")
    print(
        f"Mean requested |Δw|:    "
        f"{np.mean(np.abs(category_requested)):.8f}"
    )
    print(
        f"Mean effective |Δw|:    "
        f"{np.mean(np.abs(category_effective)):.8f}"
    )

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

print("\n========== SUMMARY ==========")
print(f"Final mean weight:       {np.mean(final_weights):.6f}")
print(f"Pattern group rate:      {np.mean(pattern_rates):.3f} Hz")
print(f"Distractor group rate:   {np.mean(distractor_rates):.3f} Hz")
print(f"Latency mean:            {np.mean(latencies):.3f} ms")
print(f"Latency median:          {np.median(latencies):.3f} ms")
print(f"Figures saved in:        {ASSETS}")
print("Figure generation completed.")
