"""
main.py
-------
Entry point for the SRM-STDP simulation.

Execution flow
~~~~~~~~~~~~~~
1. Build SimulationConfig
2. Generate input spike trains  (inputs.py)
3. Run simulation loop          (neuron.py + metrics.py)
4. Plot static analysis         (visualization.py)
5. Build & show live animation,
   save as MP4                  (animation.py)

Run
~~~
    python main.py

Output files are written to ./output/
"""

import os
import time
import numpy as np
import torch

from config        import SimulationConfig
from inputs        import generate_inputs
from neuron        import SRMNeuron
from metrics       import MetricsTracker
from visualization import plot_static_analysis
from animation     import Animator, precompute_animation_data

from diagnostics import (
    DiagnosticsTracker,
    analyze_input_activity,
    save_input_statistics,
    save_input_data,
)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _ensure_output_dir(cfg: SimulationConfig) -> None:
    os.makedirs(cfg.output_dir, exist_ok=True)


def _progress(t: int, total: int, start_wall: float) -> None:
    """Print a simple progress line every 1 000 ms of simulation time."""
    if t % 1000 == 0 and t > 0:
        elapsed = time.time() - start_wall
        pct     = 100 * t / total
        eta     = elapsed / (t / total) - elapsed
        print(f"  t = {t:>6} ms  ({pct:5.1f} %)  "
              f"elapsed {elapsed:5.1f} s  ETA {eta:5.1f} s")


# ─────────────────────────────────────────────────────────────────────────────
# Simulation loop
# ─────────────────────────────────────────────────────────────────────────────

def run_simulation(
    cfg: SimulationConfig,
    data: dict,
) -> tuple[MetricsTracker, list[np.ndarray], DiagnosticsTracker]:
    """
    Step the SRM neuron through all T timesteps, recording every signal.

    Parameters
    ----------
    cfg  : SimulationConfig
    data : dict from generate_inputs()

    Returns
    -------
    metrics    : fully populated MetricsTracker
    w_history  : list of weight arrays, one per ms
                 (used by the Animator to colour raster dots correctly)
    """
    spikes = data["spikes"]
    pattern_mask = data["pattern_mask"]
    pattern_onsets = data["pattern_onsets"]

    # Validate recording intervals
    if cfg.logging_interval <= 0:
        raise ValueError("logging_interval must be greater than zero.")

    if cfg.save_stdp_statistics and cfg.stdp_statistics_interval <= 0:
        raise ValueError(
            "stdp_statistics_interval must be greater than zero."
        )

    neuron = SRMNeuron(cfg)
    metrics = MetricsTracker(cfg, pattern_onsets)
    diagnostics = DiagnosticsTracker(cfg)

    w_history: list[np.ndarray] = []

    print(
        f"\n[simulation] Starting — "
        f"{cfg.total_time} ms, {cfg.input_size} afferents"
    )

    wall_start = time.time()

    for t in range(cfg.total_time):

        # ── Input ───────────────────────────────────────────────────────
        x_np = spikes[:, t]
        x = torch.from_numpy(x_np)

        # ── Independent recording schedules ─────────────────────────────
        record_dynamics = (
            t % cfg.logging_interval == 0
        )

        record_stdp = (
            cfg.save_stdp_statistics
            and t % cfg.stdp_statistics_interval == 0
        )

        # ── Original neuron update ──────────────────────────────────────
        spike, u = neuron.step(
            x,
            record=record_dynamics,
            record_stdp=record_stdp,
            t=t,
            record_stdp_events=True,
        )

        # ── Observational diagnostics ───────────────────────────────────
        if record_dynamics or record_stdp:

            info = neuron.last_step_info

            if record_dynamics:
                diagnostics.record_dynamics(t, info)

            if record_stdp:
                diagnostics.record_stdp(t, info)

        # ── Existing metrics (unchanged) ────────────────────────────────
        w_np = neuron.weights().numpy()

        metrics.record(
            t=t,
            spike=spike,
            u=u,
            in_pattern=bool(pattern_mask[t]),
            weights=w_np,
        )

        # ── Existing animation history (unchanged for now) ──────────────
        w_history.append(w_np)

        _progress(t, cfg.total_time, wall_start)

    elapsed = time.time() - wall_start

    print(f"[simulation] Done — {elapsed:.1f} s wall time")
    print(f"[simulation] Total discharges : {metrics.n_discharges}")

    if metrics.n_discharges > 0:
        final_lat = metrics.latency_array
        hits = ~np.isnan(final_lat)

        print(
            f"[simulation] Final hit rate   : "
            f"{metrics.hit_rate_array[-1]*100:.1f} %"
        )

        print(
            f"[simulation] Final FA rate    : "
            f"{metrics.fa_rate_array[-1]*100:.1f} %"
        )

        if hits.any():
            print(
                f"[simulation] Final latency    : "
                f"{np.nanmean(final_lat[-50:]):.1f} ms "
                f"(last 50 discharges)"
            )

    # Capture final synaptic state (observational only)
    diagnostics.record_synaptic_state(neuron, metrics)

    # Save empirical STDP event-level observations.
    diagnostic_dir = os.path.join(
        cfg.output_dir,
        "diagnostics",
    )
    os.makedirs(diagnostic_dir, exist_ok=True)

    stdp_events = neuron.export_stdp_events()

    stdp_events_path = os.path.join(
        diagnostic_dir,
        "stdp_events.npz",
    )

    np.savez_compressed(
        stdp_events_path,
        **stdp_events,
    )

    n_events = len(stdp_events["event_type"])
    n_ltp = np.count_nonzero(stdp_events["event_type"] == 1)
    n_ltd = np.count_nonzero(stdp_events["event_type"] == -1)

    print(
        f"[STDP events] Recorded {n_events:,} events "
        f"(LTP: {n_ltp:,}, LTD: {n_ltd:,})"
    )

    print(f"[STDP events] Saved to {stdp_events_path}")

    return metrics, w_history, diagnostics


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── 1. Configuration ──────────────────────────────────────────────────────
    cfg = SimulationConfig()
    _ensure_output_dir(cfg)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    # ── 2. Generate inputs ────────────────────────────────────────────────────
    print("[inputs] Generating spike trains ...")
    t0   = time.time()
    data = generate_inputs(cfg)
    print(f"[inputs] Done — {time.time()-t0:.1f} s  "
          f"| {len(data['pattern_onsets'])} pattern presentations")

    # ── 3. Simulate ───────────────────────────────────────────────────────────
    metrics, w_history, diagnostics = run_simulation(cfg, data)

    # ── 3.1. Diagnostic data ─────────────────────────────────────────────────
    print("[diagnostics] Analyzing input activity ...")

    diagnostic_dir = os.path.join(cfg.output_dir, "diagnostics")

    input_statistics = analyze_input_activity(data, cfg)

    save_input_statistics(
        input_statistics,
        diagnostic_dir,
    )

    if cfg.save_input_spikes:
        save_input_data(data, diagnostic_dir)

    diagnostics.save(diagnostic_dir)

    # ── 4. Static plots ───────────────────────────────────────────────────────
    print("[visualization] Building static analysis figure ...")
    final_weights = w_history[-1]
    static_path   = os.path.join(cfg.output_dir, cfg.static_plot_file)

    fig = plot_static_analysis(
        cfg            = cfg,
        spikes         = data["spikes"],
        pattern_spikes = data["pattern_spikes"],
        pattern_mask   = data["pattern_mask"],
        final_weights  = final_weights,
        metrics        = metrics,
        save_path      = static_path,
    )

    # ── 5. Animation ──────────────────────────────────────────────────────────
    print("[animation] Building animation ...")
    data = precompute_animation_data(data, cfg)
    anim_path = os.path.join(cfg.output_dir, cfg.animation_file)

    animator = Animator(
        cfg       = cfg,
        data      = data,
        metrics   = metrics,
        w_history = w_history,
    )
    animator.run(save_path=anim_path)


if __name__ == "__main__":
    main()
