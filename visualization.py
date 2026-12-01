"""
visualization.py
----------------
Generates the static analysis figure after the simulation completes.

Layout — two-row dashboard
~~~~~~~~~~~~~~~~~~~~~~~~~~

Row 1 (full width) : Raster plot of the last 1 000 ms
                     Spikes colour-coded by final synaptic weight
                     (black = w≈0 depressed, bright = w≈1 potentiated)
                     Pattern windows highlighted as translucent bands.

Row 2 (four panels):
    [A] Hit rate & False alarm rate vs discharge index
    [B] Postsynaptic latency vs discharge index  (reproduces paper Fig.5)
    [C] Weight distribution — initial vs final histogram
    [D] Signal-to-noise ratio over time

Aesthetic choices
-----------------
- Dark background (#0d1117) with off-white text for contrast.
- Accent palette: cyan for excitatory signal, amber for threshold/warnings,
  coral for pattern/false-alarms, mint for hits.
- All text via matplotlib's default sans-serif; no LaTeX required.
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.collections import LineCollection

from config import SimulationConfig
from metrics import MetricsTracker

# ── Aesthetic constants ───────────────────────────────────────────────────────
BG       = "#0d1117"
FG       = "#e6edf3"
GRID     = "#21262d"
CYAN     = "#58a6ff"
AMBER    = "#f0a050"
CORAL    = "#ff7b72"
MINT     = "#3fb950"
PURPLE   = "#bc8cff"
GREY     = "#484f58"

matplotlib.rcParams.update({
    "figure.facecolor"  : BG,
    "axes.facecolor"    : BG,
    "axes.edgecolor"    : GRID,
    "axes.labelcolor"   : FG,
    "xtick.color"       : FG,
    "ytick.color"       : FG,
    "text.color"        : FG,
    "grid.color"        : GRID,
    "grid.linewidth"    : 0.5,
    "axes.grid"         : True,
    "font.size"         : 10,
    "axes.titlesize"    : 11,
    "axes.titleweight"  : "bold",
})


# ─────────────────────────────────────────────────────────────────────────────
# Internal plot builders
# ─────────────────────────────────────────────────────────────────────────────

def _plot_raster(
    ax: plt.Axes,
    spikes: np.ndarray,
    pattern_spikes: np.ndarray,
    final_weights: np.ndarray,
    pattern_mask: np.ndarray,
    cfg: SimulationConfig,
    window_ms: int = 1000,
) -> None:
    """
    Raster of the last `window_ms` ms.
    Each dot is coloured by the final synaptic weight of that afferent:
        weight = 0  →  dark grey  (silent / depressed)
        weight = 1  →  bright cyan (potentiated, pattern-selective)
    Pattern spikes are always rendered in coral for visibility.
    Pattern windows are shaded in amber.
    """
    T     = cfg.total_time
    t_start = T - window_ms
    t_end   = T

    # Shade pattern windows
    in_window = pattern_mask[t_start:t_end]
    transitions = np.diff(in_window.astype(int), prepend=0, append=0)
    starts = np.where(transitions == 1)[0] + t_start
    ends   = np.where(transitions == -1)[0] + t_start
    for s, e in zip(starts, ends):
        ax.axvspan(s, e, color=AMBER, alpha=0.08, linewidth=0)

    # Colour map: weight → colour
    # We use a custom two-stop gradient: GREY at 0 → CYAN at 1
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "weight_cmap", [GREY, CYAN]
    )

    slice_spikes   = spikes[:, t_start:t_end]
    slice_pattern  = pattern_spikes[:, t_start:t_end]

    # Distractor spikes (weight-coloured)
    dist_mask = (slice_spikes == 1) & (slice_pattern == 0)
    aff_idx, t_idx = np.where(dist_mask)
    if len(aff_idx):
        colours = cmap(final_weights[aff_idx])
        ax.scatter(t_idx + t_start, aff_idx, c=colours, s=0.4, linewidths=0, rasterized=True)

    # Pattern spikes (coral, slightly larger)
    pat_aff, pat_t = np.where(slice_pattern == 1)
    if len(pat_aff):
        ax.scatter(pat_t + t_start, pat_aff, c=CORAL, s=0.7, linewidths=0, rasterized=True)

    ax.set_xlim(t_start, t_end)
    ax.set_ylim(-5, cfg.input_size + 5)
    ax.set_ylabel("Afferent index")
    ax.set_xlabel("Time (ms)")
    ax.set_title("Spike Raster — last 1 000 ms  (colour = synaptic weight)")

    # Weight bar as an inset — same approach as the animation so it
    # overlaps the raster without compressing the data area.
    # bbox_to_anchor=(0,0,1,1) + transAxes anchors it to the exact
    # data region, giving pixel-perfect height alignment with the spikes.
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes as _inset_axes
    ax_wb = _inset_axes(
        ax,
        width          = "4%",
        height         = "100%",
        loc            = "upper right",
        bbox_to_anchor = (0, 0, 1, 1),
        bbox_transform = ax.transAxes,
        borderpad      = 0,
    )
    ax_wb.set_facecolor(BG)
    ax_wb.tick_params(colors=FG, labelsize=7)
    ax_wb.set_title("Synaptic\nweight", color=FG, fontsize=8, pad=3)
    ax_wb.set_xticks([])
    ax_wb.yaxis.set_label_position("right")
    ax_wb.yaxis.tick_right()
    ax_wb.set_ylabel("Afferent index", color=FG, fontsize=7)
    for spine in ax_wb.spines.values():
        spine.set_edgecolor(GRID)

    # origin='lower' + ylim(0, N) → index 0 at bottom, matching the raster
    ax_wb.imshow(
        final_weights[:, np.newaxis],
        aspect        = "auto",
        cmap          = cmap,
        vmin          = 0,
        vmax          = 1,
        interpolation = "nearest",
        origin        = "lower",
    )
    ax_wb.set_ylim(0, cfg.input_size)


def _plot_hit_fa(ax: plt.Axes, metrics: MetricsTracker) -> None:
    """Hit rate and false-alarm rate as a function of discharge number."""
    idx = metrics.discharge_indices
    if len(idx) == 0:
        ax.set_title("Hit / FA rate  (no discharges recorded)")
        return

    ax.plot(idx, metrics.hit_rate_array * 100, color=MINT,  lw=1.5, label="Hit rate")
    ax.plot(idx, metrics.fa_rate_array  * 100, color=CORAL, lw=1.5, label="False alarm rate")
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Discharge #")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Hit & False-Alarm Rate")
    ax.legend(framealpha=0.2, edgecolor=GRID)


def _plot_latency(ax: plt.Axes, metrics: MetricsTracker) -> None:
    """
    Postsynaptic spike latency vs discharge number.
    Reproduces Figure 5 of Masquelier et al. (2008).
    False alarms (NaN latency) are plotted at y=0 in grey.
    """
    idx      = metrics.discharge_indices
    latency  = metrics.latency_array
    if len(idx) == 0:
        ax.set_title("Latency  (no discharges recorded)")
        return

    fa_mask  = np.isnan(latency)
    hit_mask = ~fa_mask

    # False alarms at y=0 (convention from the paper)
    ax.scatter(idx[fa_mask],  np.zeros(fa_mask.sum()),  c=GREY,  s=4, linewidths=0, label="False alarm", zorder=2)
    ax.scatter(idx[hit_mask], latency[hit_mask],         c=CYAN,  s=4, linewidths=0, label="Hit",         zorder=3)

    ax.set_xlabel("Discharge #")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Postsynaptic Latency vs. Discharge #")
    ax.legend(framealpha=0.2, edgecolor=GRID, markerscale=3)


def _plot_weight_distribution(ax: plt.Axes, metrics: MetricsTracker) -> None:
    """
    Overlaid histograms of synaptic weights: initial snapshot vs final snapshot.
    The paper predicts convergence to a bimodal distribution (peaks at 0 and 1).
    """
    snapshots = metrics.weight_snapshot_arrays
    if len(snapshots) < 2:
        ax.set_title("Weight distribution  (insufficient snapshots)")
        return

    bins = np.linspace(0, 1, 40)
    ax.hist(snapshots[0],  bins=bins, color=GREY,   alpha=0.6, label="Initial",  density=True)
    ax.hist(snapshots[-1], bins=bins, color=PURPLE,  alpha=0.7, label="Final",    density=True)

    ax.set_xlabel("Synaptic weight")
    ax.set_ylabel("Density")
    ax.set_title("Weight Distribution — Initial vs Final")
    ax.legend(framealpha=0.2, edgecolor=GRID)


def _plot_snr(ax: plt.Axes, metrics: MetricsTracker) -> None:
    """
    Signal-to-noise ratio of the membrane potential over simulation time.
    SNR = peak(u during pattern) / peak(u during distractor).
    Should rise from ~1 (non-selective) towards >> 1 after learning.
    """
    if len(metrics.snr_times) == 0:
        ax.set_title("SNR  (no data)")
        return

    ax.plot(metrics.snr_times, metrics.snr_values, color=AMBER, lw=1.5)
    ax.axhline(1.0, color=GREY, ls="--", lw=1, label="SNR = 1  (chance)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Potential SNR")
    ax.set_title("Signal-to-Noise Ratio (Pattern vs Distractor)")
    ax.legend(framealpha=0.2, edgecolor=GRID)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def _plot_potential(
    ax: plt.Axes,
    metrics: MetricsTracker,
    pattern_mask: np.ndarray,
    cfg: SimulationConfig,
    window_ms: int = 1000,
) -> None:
    """
    Membrane potential for the last `window_ms` ms, synchronized with the
    raster above it.  Pattern windows shaded in amber.  Threshold dashed.
    """
    T       = cfg.total_time
    t_start = T - window_ms
    t_end   = T
    t_axis  = np.arange(t_start, t_end)
    u_slice = metrics.u_series[t_start:t_end]

    # Pattern shading — identical logic to _plot_raster so both align
    in_window   = pattern_mask[t_start:t_end]
    transitions = np.diff(in_window.astype(int), prepend=0, append=0)
    starts = np.where(transitions ==  1)[0] + t_start
    ends   = np.where(transitions == -1)[0] + t_start
    for s, e in zip(starts, ends):
        ax.axvspan(s, e, color=AMBER, alpha=0.08, linewidth=0)

    ax.plot(t_axis, u_slice, color=CYAN, lw=0.8, zorder=3)
    ax.axhline(
        cfg.threshold_factor * cfg.input_size,
        color=AMBER, ls="--", lw=1.0, label="Threshold", zorder=2,
    )
    ax.set_xlim(t_start, t_end)
    ax.set_ylabel("Potential (a.u.)")
    ax.set_xlabel("Time (ms)")
    ax.set_title("Membrane Potential — last 1 000 ms")
    ax.legend(framealpha=0.2, edgecolor=GRID, fontsize=9)


def plot_static_analysis(
    cfg: SimulationConfig,
    spikes: np.ndarray,
    pattern_spikes: np.ndarray,
    pattern_mask: np.ndarray,
    final_weights: np.ndarray,
    metrics: MetricsTracker,
    save_path: str | None = None,
) -> plt.Figure:
    """
    Build and (optionally) save the full static analysis dashboard.

    Layout — three rows
    ~~~~~~~~~~~~~~~~~~~
    Row 0 : Spike raster (last 1 000 ms) — full width
    Row 1 : Membrane potential (same time axis as raster) — full width
    Row 2 : Four metric panels side by side

    Parameters
    ----------
    cfg            : SimulationConfig
    spikes         : float32 (input_size, total_time)
    pattern_spikes : float32 (input_size, total_time)
    pattern_mask   : bool (total_time,)
    final_weights  : float32 (input_size,)
    metrics        : populated MetricsTracker
    save_path      : PNG path, or None to skip saving

    Returns
    -------
    matplotlib Figure object.
    """
    fig = plt.figure(figsize=(20, 18), facecolor=BG)
    gs  = gridspec.GridSpec(
        3, 4,
        figure        = fig,
        height_ratios = [1.4, 0.6, 1.0],
        hspace        = 0.42,
        wspace        = 0.32,
        left=0.06, right=0.97, top=0.90, bottom=0.06,
    )

    # Row 0: raster — full width
    ax_raster = fig.add_subplot(gs[0, :])
    _plot_raster(ax_raster, spikes, pattern_spikes, final_weights, pattern_mask, cfg)

    # Row 1: potential — full width, same 1 000 ms window as raster
    ax_pot = fig.add_subplot(gs[1, :])
    _plot_potential(ax_pot, metrics, pattern_mask, cfg, window_ms=1000)

    # Row 2: four metric panels
    ax_hitfa   = fig.add_subplot(gs[2, 0])
    ax_latency = fig.add_subplot(gs[2, 1])
    ax_weights = fig.add_subplot(gs[2, 2])
    ax_snr     = fig.add_subplot(gs[2, 3])

    _plot_hit_fa(ax_hitfa, metrics)
    _plot_latency(ax_latency, metrics)
    _plot_weight_distribution(ax_weights, metrics)
    _plot_snr(ax_snr, metrics)

    fig.suptitle(
        "SRM-STDP Neuron — Post-Simulation Analysis",
        fontsize=14, fontweight="bold", color=FG, y=0.96,
    )

    if save_path:
        fig.savefig(save_path, dpi=150, facecolor=BG, bbox_inches="tight")
        print(f"[visualization] Static figure saved → {save_path}")

    return fig
