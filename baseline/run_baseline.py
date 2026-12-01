"""
run_baseline.py
---------------
Runs the original SRM-STDP implementation and saves
a numerical reference for future comparisons.

No modifications to the original simulation logic.
"""

import sys
import json
import hashlib
import importlib.util

from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch


# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))


# ─────────────────────────────────────────────────────────────────────────────
# Load original modules
# ─────────────────────────────────────────────────────────────────────────────

def load_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(
        module_name,
        file_path
    )

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    return module


# Load original config under the module name expected by the other files.
config_module = load_module(
    "config",
    BASELINE_DIR / "config_original.py"
)

inputs_module = load_module(
    "inputs_original",
    BASELINE_DIR / "inputs_original.py"
)

neuron_module = load_module(
    "neuron_original",
    BASELINE_DIR / "neuron_original.py"
)

metrics_module = load_module(
    "metrics_original",
    BASELINE_DIR / "metrics_original.py"
)


SimulationConfig = config_module.SimulationConfig
generate_inputs = inputs_module.generate_inputs
SRMNeuron = neuron_module.SRMNeuron
MetricsTracker = metrics_module.MetricsTracker


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

cfg = SimulationConfig()

torch.manual_seed(cfg.seed)
np.random.seed(cfg.seed)

print("=" * 65)
print("ORIGINAL SIMULATION — BASELINE")
print("=" * 65)

print(f"Input size : {cfg.input_size}")
print(f"Total time : {cfg.total_time} ms")
print(f"Seed       : {cfg.seed}")


# ─────────────────────────────────────────────────────────────────────────────
# Generate original inputs
# ─────────────────────────────────────────────────────────────────────────────

print("\nGenerating inputs...")

data = generate_inputs(cfg)

spikes = data["spikes"]
pattern_mask = data["pattern_mask"]
pattern_onsets = data["pattern_onsets"]

print(f"Input matrix shape : {spikes.shape}")
print(f"Pattern presentations: {len(pattern_onsets)}")


# ─────────────────────────────────────────────────────────────────────────────
# Initialize original neuron and metrics
# ─────────────────────────────────────────────────────────────────────────────

neuron = SRMNeuron(cfg)

metrics = MetricsTracker(
    cfg,
    pattern_onsets
)


# ─────────────────────────────────────────────────────────────────────────────
# Original simulation loop
# ─────────────────────────────────────────────────────────────────────────────

print("\nRunning original simulation...")

for t in range(cfg.total_time):

    x_np = spikes[:, t]
    x = torch.from_numpy(x_np)

    spike, u = neuron.step(x)

    w_np = neuron.weights().numpy()

    metrics.record(
        t,
        spike,
        u,
        bool(pattern_mask[t]),
        w_np
    )

    if (t + 1) % 10000 == 0:
        print(f"Progress: {t + 1}/{cfg.total_time}")


# ─────────────────────────────────────────────────────────────────────────────
# Collect final neuron state
# ─────────────────────────────────────────────────────────────────────────────

print("\nCollecting results...")

final_weights = neuron.weights().numpy()

final_dW_p = neuron.dW_p.numpy().copy()
final_dW_d = neuron.dW_d.numpy().copy()

final_state = {
    "u_m": neuron.u_m.item(),
    "u_s": neuron.u_s.item(),
    "u_prev": neuron.u_prev.item(),
}


# ─────────────────────────────────────────────────────────────────────────────
# Save numerical reference
# ─────────────────────────────────────────────────────────────────────────────

output_file = BASELINE_DIR / "reference_original.npz"

np.savez_compressed(
    output_file,

    # Inputs
    input_spikes=spikes,
    pattern_spikes=data["pattern_spikes"],
    pattern=data["pattern"],
    pattern_mask=pattern_mask,
    pattern_onsets=np.asarray(pattern_onsets, dtype=np.int32),

    # Neuron dynamics
    neuron_spikes=metrics.spike_series,
    membrane_potential=metrics.u_series,

    # Synaptic weights
    final_weights=final_weights,
    weight_snapshot_times=metrics.weight_snapshot_times,
    weight_snapshots=metrics.weight_snapshot_arrays,

    # STDP traces
    final_dW_p=final_dW_p,
    final_dW_d=final_dW_d,
)


# ─────────────────────────────────────────────────────────────────────────────
# Save metadata
# ─────────────────────────────────────────────────────────────────────────────

config_file = BASELINE_DIR / "config_original_used.json"

with open(config_file, "w") as f:
    json.dump(asdict(cfg), f, indent=4)


# Hash original source files
source_files = [
    "config_original.py",
    "inputs_original.py",
    "neuron_original.py",
    "metrics_original.py",
]

hashes = {}

for filename in source_files:

    file_path = BASELINE_DIR / filename

    digest = hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()

    hashes[filename] = digest


hash_file = BASELINE_DIR / "source_hashes.json"

with open(hash_file, "w") as f:
    json.dump(hashes, f, indent=4)


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 65)
print("BASELINE COMPLETED")
print("=" * 65)

print(f"Postsynaptic spikes : {metrics.n_discharges}")
print(f"Final weight mean   : {final_weights.mean():.6f}")
print(f"Final weight std    : {final_weights.std():.6f}")
print(f"Final membrane u_m  : {final_state['u_m']:.6f}")
print(f"Final membrane u_s  : {final_state['u_s']:.6f}")

print(f"\nReference saved to: {output_file}")
print(f"Configuration saved to: {config_file}")
print(f"Source hashes saved to: {hash_file}")
