from pathlib import Path
from time import perf_counter

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from config import SimulationConfig
from metrics import MetricsTracker
from animation import Animator, precompute_animation_data


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

N_FRAMES = 100
RESOLUTIONS = [80, 60, 40]

OUTPUT_DIR = Path("output/benchmark_resolution")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

cfg = SimulationConfig()


# ------------------------------------------------------------
# Load existing diagnostics (no simulation)
# ------------------------------------------------------------

print("[1/4] Loading saved diagnostics ...")

with np.load("output/diagnostics/input_spikes.npz") as f:
    data = {key: f[key] for key in f.files}

with np.load("output/diagnostics/neuron_dynamics.npz") as f:
    u_current = f["u_current"].copy()
    spike_series = f["spike"].copy()

with np.load("output/diagnostics/synaptic_state.npz") as f:
    snapshot_times = f["weight_snapshot_times"].copy()
    snapshots = f["weight_snapshots"].copy()
    final_weights = f["final_weights"].copy()

data = precompute_animation_data(data, cfg)

assert len(u_current) == cfg.total_time
assert len(spike_series) == cfg.total_time
assert data["spikes"].shape == (cfg.input_size, cfg.total_time)

print(f"  Input spikes: {data['spikes'].shape}")
print(f"  Potential:    {u_current.shape}")
print(f"  Snapshots:    {snapshots.shape}")


# ------------------------------------------------------------
# Reconstruct metrics from the exact recorded output signal
# ------------------------------------------------------------

print("[2/4] Reconstructing metrics ...")

metrics = MetricsTracker(cfg, data["pattern_onsets"])

for t in range(cfg.total_time):
    metrics.record(
        t=t,
        spike=float(spike_series[t]),
        u=float(u_current[t]),
        in_pattern=bool(data["pattern_mask"][t]),
        weights=final_weights,
    )

print(f"  Discharges: {metrics.n_discharges}")
print(f"  SNR samples: {len(metrics.snr_times)}")


# ------------------------------------------------------------
# Approximate weight history using saved snapshots
# ------------------------------------------------------------

class SnapshotWeightHistory:
    """Interpolates saved weight snapshots for benchmark rendering."""

    def __init__(self, times, weights, final, total_time):
        times = np.asarray(times, dtype=np.int64)
        weights = np.asarray(weights, dtype=np.float32)

        if times[-1] < total_time - 1:
            times = np.append(times, total_time - 1)
            weights = np.vstack([weights, final])

        self.times = times
        self.weights = weights

    def __len__(self):
        return cfg.total_time

    def __getitem__(self, t):
        t = int(t)

        right = np.searchsorted(self.times, t, side="right")
        right = min(right, len(self.times) - 1)
        left = max(0, right - 1)

        if left == right:
            return self.weights[left]

        t0 = self.times[left]
        t1 = self.times[right]

        alpha = (t - t0) / (t1 - t0)

        return (
            self.weights[left] * (1.0 - alpha)
            + self.weights[right] * alpha
        ).astype(np.float32)


w_history = SnapshotWeightHistory(
    snapshot_times,
    snapshots,
    final_weights,
    cfg.total_time,
)


# ------------------------------------------------------------
# Benchmark
# ------------------------------------------------------------

print("[3/4] Preparing frame selection ...")

animator = Animator(cfg, data, metrics, w_history)

frame_indices = np.linspace(
    0,
    animator._n_frames - 1,
    N_FRAMES,
    dtype=int,
)

print(f"  Total animation frames: {animator._n_frames}")
print(f"  Frames benchmarked:     {len(frame_indices)}")


print("\n[4/4] Benchmarking resolutions ...\n")

results = []

for dpi in RESOLUTIONS:

    fig, axes = animator._build_figure()
    artists = animator._init_artists(axes)

    fig.set_dpi(dpi)

    # Warm-up: initialize the renderer before measuring.
    animator._update(int(frame_indices[0]), axes, artists)
    fig.canvas.draw()

    frame_times = []

    for frame in frame_indices:

        start = perf_counter()

        animator._update(int(frame), axes, artists)
        fig.canvas.draw()

        frame_times.append(perf_counter() - start)

    frame_times = np.asarray(frame_times)

    mean_ms = frame_times.mean() * 1000
    median_ms = np.median(frame_times) * 1000
    p95_ms = np.percentile(frame_times, 95) * 1000
    total_s = frame_times.sum()

    width = round(fig.get_figwidth() * dpi)
    height = round(fig.get_figheight() * dpi)

    image_path = OUTPUT_DIR / f"sample_{dpi}dpi.png"

    fig.savefig(
        image_path,
        dpi=dpi,
        facecolor=fig.get_facecolor(),
    )

    results.append({
        "dpi": dpi,
        "width": width,
        "height": height,
        "mean_ms": mean_ms,
        "median_ms": median_ms,
        "p95_ms": p95_ms,
        "total_s": total_s,
    })

    print(f"Resolution: {width} x {height} ({dpi} DPI)")
    print(f"  Mean:    {mean_ms:8.2f} ms/frame")
    print(f"  Median:  {median_ms:8.2f} ms/frame")
    print(f"  P95:     {p95_ms:8.2f} ms/frame")
    print(f"  Total:   {total_s:8.2f} s")
    print(f"  Sample:  {image_path}")
    print()

    plt.close(fig)


# ------------------------------------------------------------
# Summary and extrapolation
# ------------------------------------------------------------

print("=" * 65)
print("SUMMARY")
print("=" * 65)

baseline = results[0]["mean_ms"]

for result in results:

    speedup = baseline / result["mean_ms"]
    estimated_total = (
        result["mean_ms"] * animator._n_frames / 1000
    )

    print(
        f"{result['width']:4d}x{result['height']:<4d} | "
        f"{result['mean_ms']:8.2f} ms/frame | "
        f"{speedup:5.2f}x relative speed | "
        f"estimated {estimated_total:7.1f} s full render"
    )

print("\nBenchmark completed.")
print(f"Images saved in: {OUTPUT_DIR}")
