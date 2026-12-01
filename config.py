"""
config.py
---------
Central configuration for the SRM-STDP simulation.
Every numeric constant lives here — nothing is hardcoded elsewhere.
"""

from dataclasses import dataclass, field


@dataclass
class SimulationConfig:
    # ── Input population ──────────────────────────────────────────────────────
    input_size: int   = 2000   # total number of afferents
    pattern_size: int = 1000   # afferents involved in the pattern (first half)
    total_time: int   = 60000  # simulation length in ms  (dt = 1 ms)

    # ── Poisson input generator ───────────────────────────────────────────────
    p_lambda: float = 45.0     # base firing-rate parameter (Hz)
    max_silence: int = 49      # force a spike after this many silent steps
                               # (ensures every afferent fires at least once
                               #  in any 50-ms window — same artifice as notebook)

    # ── Pattern embedding ─────────────────────────────────────────────────────
    pattern_length: int   = 50   # duration of the repeated pattern (ms)
    pattern_interval: int = 200  # interval between pattern onsets (ms)
                                 # → pattern present ~25 % of the time

    # ── SRM neuron — membrane & synapse ───────────────────────────────────────
    tau_m: float  = 10.0   # membrane time constant (ms)
    tau_s: float  =  2.5   # synapse time constant  (ms)
    # K is derived from tau_m / tau_s — see neuron.py for the formula
    # threshold scales with input population (same as notebook: 0.25 * N)
    threshold_factor: float = 0.25

    # Initial synaptic weight (all equal at t=0, same as notebook)
    w_init: float = 0.465

    # Post-spike reset values expressed as multiples of threshold
    #   u_m_reset = -2 * theta
    #   u_s_reset = +4 * theta
    # These reproduce the negative spike-afterpotential (Gerstner SRM).
    reset_um_factor: float = -2.0
    reset_us_factor: float =  4.0

    # ── STDP rule ─────────────────────────────────────────────────────────────
    A_p: float  = 0.03125        # LTP amplitude
    A_d: float  = 0.87 * 0.03125 # LTD amplitude  (A_d = 0.87 * A_p)
    tau_p: float = 16.8          # LTP time constant (ms)
    tau_d: float = 33.7          # LTD time constant (ms)

    # ── Metrics ───────────────────────────────────────────────────────────────
    # Snapshot of weights saved every this many ms (for distribution plot)
    weight_snapshot_interval: int = 500

    # ── Data Logging ──────────────────────────────────────────────────────────
    # General logging frequency (in simulation steps; dt = 1 ms)
    logging_interval: int = 1

    # Enable/disable logging of specific data categories
    save_input_spikes: bool = True
    save_weight_snapshots: bool = True
    save_stdp_statistics: bool = True

    # Frequency of additional internal-state logging (in ms)
    stdp_statistics_interval: int = 1

    # ── Animation & visualisation ─────────────────────────────────────────────
    # Window shown in the scrolling animation (ms)
    anim_window_ms: int   = 300
    # How many ms of simulation time each animation frame advances
    anim_step_ms: int     = 5 # 10
    # anim_step_ms: int     = 20
    # Frames per second of the saved MP4
    anim_fps: int         = 30
    # Output file paths
    output_dir: str       = "output"
    static_plot_file: str = "static_analysis.png"
    animation_file: str   = "simulation.mp4"

    # ── Reproducibility ───────────────────────────────────────────────────────
    seed: int = 42
