"""
animation.py
------------
Builds a scrolling animation of the simulation from pre-recorded data.

The animation runs AFTER the simulation completes — all states are already
in memory, so there is no coupling between the simulation loop and the
renderer.

Layout (three vertically stacked panels, synchronized time axis)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  Raster   — colour-coded by weight at that moment in learning
  Potential — membrane potential + threshold, SAME time window as raster
  Metrics   — hit rate, FA rate, SNR updating per discharge

Time control
~~~~~~~~~~~~
  anim_window_ms : width of the scrolling window shown at once (ms)
  anim_step_ms   : how many ms of simulation advance per frame
  anim_fps       : playback speed of the saved MP4
  Video duration = (total_time / anim_step_ms) / anim_fps  seconds
  Example: 10 000 / 20 / 30 = 16.7 s of video

Usage
-----
    from animation import Animator
    anim = Animator(cfg, data, metrics, w_history)
    anim.run(save_path="output/simulation.mp4")
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.collections import PolyCollection

from config import SimulationConfig
from metrics import MetricsTracker

BG     = "#0d1117"
FG     = "#e6edf3"
GRID   = "#21262d"
CYAN   = "#58a6ff"
AMBER  = "#f0a050"
CORAL  = "#ff7b72"
MINT   = "#3fb950"
GREY   = "#484f58"

matplotlib.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": GRID,
    "axes.labelcolor": FG,  "xtick.color": FG,    "ytick.color": FG,
    "text.color": FG,       "grid.color": GRID,   "grid.linewidth": 0.5,
    "axes.grid": True,      "font.size": 9,
})

_WEIGHT_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "weight_cmap", [GREY, CYAN]
)


class Animator:
    """
    Builds a FuncAnimation from pre-recorded simulation data.

    Parameters
    ----------
    cfg       : SimulationConfig
    data      : dict returned by inputs.generate_inputs()
                (must also have 'pat_spikes_trimmed' key from
                 precompute_animation_data())
    metrics   : populated MetricsTracker
    w_history : list of np.ndarray, one weight vector per ms
    """

    def __init__(
        self,
        cfg: SimulationConfig,
        data: dict,
        metrics: MetricsTracker,
        w_history: list[np.ndarray],
    ) -> None:
        self.cfg       = cfg
        self.data      = data
        self.metrics   = metrics
        self.w_history = w_history

        step = cfg.anim_step_ms
        half = cfg.anim_window_ms // 2
        self._frame_centres = np.arange(half, cfg.total_time - half, step)
        self._n_frames      = len(self._frame_centres)

        # Cache finalized metrics once, before rendering.
        self._discharge_times = np.asarray(metrics.discharge_times)
        self._hit_rates = np.asarray(metrics.hit_rate_array)
        self._fa_rates = np.asarray(metrics.fa_rate_array)
        self._snr_times = np.asarray(metrics.snr_times)
        self._snr_values = np.asarray(metrics.snr_values)


    def run(self, save_path: str | None = None) -> None:
        """
        Build the animation, save as MP4 first (if requested), then show live.

        Save must happen before plt.show() to prevent the animation object
        from being garbage-collected before it is written to disk.
        """
        fig, axes = self._build_figure()
        artists   = self._init_artists(axes)

        anim = FuncAnimation(
            fig,
            func     = lambda frame: self._update(frame, axes, artists),
            frames   = self._n_frames,
            interval = 1000 / self.cfg.anim_fps,
            blit     = False,
            repeat   = False,
        )

        if save_path:
            writer = FFMpegWriter(
                fps      = self.cfg.anim_fps,
                metadata = {"title": "SRM-STDP Simulation"},
                bitrate  = 1800,
            )
            print(
                f"[animation] Saving MP4 to {save_path}  "
                f"({self._n_frames} frames @ {self.cfg.anim_fps} fps) ..."
            )
            anim.save(
                save_path,
                writer         = writer,
                # dpi            = 120,
                dpi            = 80,
                savefig_kwargs = {"facecolor": BG},
            )
            print("[animation] Saved.")

        plt.show()

    def _build_figure(self):
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes as _inset_axes

        fig = plt.figure(figsize=(16, 12), facecolor=BG)
        # fig = plt.figure(figsize=(12, 8), facecolor=BG)
        fig.suptitle(
            "SRM-STDP Neuron — Live Simulation",
            fontsize=13, fontweight="bold", color=FG,
        )

        # Single-column GridSpec — every panel shares identical left/right
        # pixel boundaries, so the time axis is pixel-perfect aligned between
        # the raster and the potential panel.
        gs = gridspec.GridSpec(
            3, 1,
            figure        = fig,
            height_ratios = [1.5, 0.7, 0.9],
            hspace        = 0.42,
            left=0.07, right=0.97, top=0.93, bottom=0.07,
        )

        ax_raster  = fig.add_subplot(gs[0])
        ax_pot     = fig.add_subplot(gs[1])
        ax_metrics = fig.add_subplot(gs[2])

        # Weight bar as an inset axes anchored to the raster's data area.
        # bbox_to_anchor=(0,0,1,1) with bbox_transform=ax_raster.transAxes
        # means "use the full data area of the raster as the bounding box",
        # so the inset's height is pixel-perfect with the spike data region.
        ax_wbar = _inset_axes(
            ax_raster,
            width          = "10%",
            height         = "100%",
            loc            = "upper right",
            bbox_to_anchor = (0, 0, 1, 1),
            bbox_transform = ax_raster.transAxes,
            borderpad      = 0,
        )
        ax_wbar.set_facecolor(BG)
        ax_wbar.tick_params(colors=FG, labelsize=7)
        ax_wbar.set_title("Weights", color=FG, fontsize=8, pad=3)
        ax_wbar.set_xticks([])
        ax_wbar.yaxis.set_label_position("right")
        ax_wbar.yaxis.tick_right()
        ax_wbar.set_ylabel("Afferent index", color=FG, fontsize=7)
        for spine in ax_wbar.spines.values():
            spine.set_edgecolor(GRID)

        return fig, {
            "raster"  : ax_raster,
            "wbar"    : ax_wbar,
            "pot"     : ax_pot,
            "metrics" : ax_metrics,
        }

    def _init_artists(self, axes: dict) -> dict:
        """Create persistent artists updated in-place for every frame."""
        cfg = self.cfg
        N = cfg.input_size

        ax_r = axes["raster"]
        ax_p = axes["pot"]
        ax_m = axes["metrics"]

        # Raster configuration.
        ax_r.set_facecolor(BG)
        ax_r.grid(color=GRID, linewidth=0.5)
        ax_r.set_ylabel("Afferent index", color=FG)
        ax_r.set_xlabel("Time (ms)", color=FG)
        ax_r.set_ylim(-5, N + 5)
        ax_r.set_title("Spike Raster  (colour = weight)", color=FG)

        raster_spans = PolyCollection(
            [], facecolors=AMBER, edgecolors="none",
            alpha=0.10, linewidths=0, zorder=1,
        )
        ax_r.add_collection(raster_spans)

        distractor_scatter = ax_r.scatter(
            [], [], s=0.35, linewidths=0, rasterized=True
        )

        pattern_scatter = ax_r.scatter(
            [], [], c=CORAL, s=0.6,
            linewidths=0, rasterized=True,
        )

        # Weight bar.
        w_img = axes["wbar"].imshow(
            np.zeros((N, 1)),
            aspect="auto", cmap=_WEIGHT_CMAP,
            vmin=0, vmax=1, interpolation="nearest", origin="lower",
        )
        axes["wbar"].set_ylim(0, N)

        # Potential configuration and persistent artists.
        ax_p.set_facecolor(BG)
        ax_p.grid(color=GRID, linewidth=0.5)
        ax_p.set_ylabel("Potential (a.u.)", color=FG)
        ax_p.set_xlabel("Time (ms)", color=FG)
        ax_p.set_title("Membrane Potential", color=FG)

        potential_spans = PolyCollection(
            [], facecolors=AMBER, edgecolors="none",
            alpha=0.08, linewidths=0, zorder=1,
        )
        ax_p.add_collection(potential_spans)

        potential_line, = ax_p.plot(
            [], [], color=CYAN, lw=0.9, zorder=3
        )

        ax_p.axhline(
            cfg.threshold_factor * cfg.input_size,
            color=AMBER, ls="--", lw=1.0,
            label="Threshold", zorder=2,
        )
        ax_p.legend(framealpha=0.2, edgecolor=GRID, fontsize=8)

        # Metrics.
        hit_line, = ax_m.plot(
            [], [], color=MINT, lw=1.2, label="Hit rate"
        )
        fa_line, = ax_m.plot(
            [], [], color=CORAL, lw=1.2, label="FA rate"
        )
        snr_line, = ax_m.plot(
            [], [], color=AMBER, lw=1.2, label="SNR / 5"
        )

        ax_m.set_ylim(-0.05, 1.15)
        ax_m.legend(framealpha=0.2, edgecolor=GRID, fontsize=8)
        ax_m.set_xlabel("Discharge #", color=FG)
        ax_m.set_title("Performance Metrics", color=FG)

        return {
            "w_img": w_img,
            "raster_spans": raster_spans,
            "distractor_scatter": distractor_scatter,
            "pattern_scatter": pattern_scatter,
            "potential_spans": potential_spans,
            "potential_line": potential_line,
            "hit_line": hit_line,
            "fa_line": fa_line,
            "snr_line": snr_line,
        }

    def _update(self, frame: int, axes: dict, artists: dict) -> None:
        cfg = self.cfg
        centre = int(self._frame_centres[frame])
        half = cfg.anim_window_ms // 2
        t0 = centre - half
        t1 = centre + half
        t_axis = np.arange(t0, t1)

        # Shared simulation data.
        spikes = self.data["spikes"]
        pat_spk = self.data["pat_spikes_trimmed"]
        pat_mask = self.data["pattern_mask"]
        w_now = self.w_history[min(centre, len(self.w_history) - 1)]

        # Pattern window boundaries.
        window_mask = pat_mask[t0:t1]
        transitions = np.diff(
            window_mask.astype(int), prepend=0, append=0
        )
        pat_starts = np.where(transitions == 1)[0] + t0
        pat_ends = np.where(transitions == -1)[0] + t0

        # Raster pattern shading.
        raster_vertices = [
            [(s, -5), (e, -5),
             (e, cfg.input_size + 5), (s, cfg.input_size + 5)]
            for s, e in zip(pat_starts, pat_ends)
        ]
        artists["raster_spans"].set_verts(raster_vertices)

        # Raster points.
        ax_r = axes["raster"]
        ax_r.set_xlim(t0, t1)
        ax_r.set_title(
            f"Spike Raster  (colour = weight)  |  t = {centre} ms",
            color=FG,
        )

        dist_mask = (
            (spikes[:, t0:t1] == 1)
            & (pat_spk[:, t0:t1] == 0)
        )
        aff_d, t_d = np.where(dist_mask)

        distractor_offsets = np.column_stack((t_d + t0, aff_d))
        artists["distractor_scatter"].set_offsets(distractor_offsets)

        if len(aff_d):
            colours = _WEIGHT_CMAP(w_now[aff_d])
            artists["distractor_scatter"].set_facecolors(colours)
        else:
            artists["distractor_scatter"].set_facecolors(
                np.empty((0, 4))
            )

        aff_p, t_p = np.where(pat_spk[:, t0:t1] == 1)
        pattern_offsets = np.column_stack((t_p + t0, aff_p))
        artists["pattern_scatter"].set_offsets(pattern_offsets)

        # Weight bar.
        artists["w_img"].set_data(w_now[:, np.newaxis])

        # Potential.
        ax_p = axes["pot"]
        u_slice = self.metrics.u_series[t0:t1]

        artists["potential_line"].set_data(t_axis, u_slice)

        ax_p.set_xlim(t0, t1)

        u_pad = cfg.threshold_factor * cfg.input_size * 0.4
        y_min = min(u_slice.min() - u_pad, -u_pad)
        y_max = max(
            u_slice.max() + u_pad,
            cfg.threshold_factor * cfg.input_size * 1.5,
        )
        ax_p.set_ylim(y_min, y_max)

        potential_vertices = [
            [(s, y_min), (e, y_min), (e, y_max), (s, y_max)]
            for s, e in zip(pat_starts, pat_ends)
        ]
        artists["potential_spans"].set_verts(potential_vertices)

        # Metrics. The original <= centre conditions are preserved.
        n_shown = int(
            np.count_nonzero(self._discharge_times <= centre)
        )

        if n_shown > 0:
            idx = np.arange(n_shown)
            artists["hit_line"].set_data(
                idx, self._hit_rates[:n_shown]
            )
            artists["fa_line"].set_data(
                idx, self._fa_rates[:n_shown]
            )
            axes["metrics"].set_xlim(0, max(n_shown, 10))

        n_snr = int(
            np.count_nonzero(self._snr_times <= centre)
        )

        if n_snr > 0 and n_shown > 0:
            snr_vals = self._snr_values[:n_snr]
            snr_norm = np.clip(snr_vals / 5.0, 0, 1.1)
            snr_x = np.linspace(0, n_shown - 1, n_snr)
            artists["snr_line"].set_data(snr_x, snr_norm)

def precompute_animation_data(data: dict, cfg: SimulationConfig) -> dict:
    """
    Attach 'pat_spikes_trimmed' alias to the data dict for the Animator.
    Call this once before constructing the Animator.
    """
    data["pat_spikes_trimmed"] = data["pattern_spikes"]
    return data
