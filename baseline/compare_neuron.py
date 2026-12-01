"""
compare_neuron.py
-----------------
Exact equivalence test between the original and instrumented SRM neuron.

Both neurons receive exactly the same input at every timestep.
The instrumented neuron runs with record=True.
All internal dynamical states are compared exactly.
"""

import sys
import importlib.util
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
BASELINE_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT))


def load_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(
        module_name,
        file_path
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# Original configuration
config_module = load_module(
    "config",
    BASELINE_DIR / "config_original.py"
)

cfg = config_module.SimulationConfig()

# Original neuron
original_module = load_module(
    "neuron_original",
    BASELINE_DIR / "neuron_original.py"
)

# Instrumented neuron
instrumented_module = load_module(
    "neuron_instrumented",
    ROOT / "neuron.py"
)

OriginalNeuron = original_module.SRMNeuron
InstrumentedNeuron = instrumented_module.SRMNeuron


# Load exactly the same inputs used by the baseline
reference_path = BASELINE_DIR / "reference_original.npz"

with np.load(reference_path) as data:
    spikes = data["input_spikes"]


original = OriginalNeuron(cfg)
instrumented = InstrumentedNeuron(cfg)


def compare_tensor(name, a, b, timestep):
    if not torch.equal(a, b):
        print(f"\nMISMATCH at timestep {timestep}")
        print(f"Variable: {name}")
        print(f"Original: {a}")
        print(f"Instrumented: {b}")
        raise SystemExit(1)


print("=" * 65)
print("NEURON EQUIVALENCE TEST")
print("=" * 65)

print(f"Timesteps: {cfg.total_time}")
print("Instrumented logging: ENABLED")
print("Comparison: exact (torch.equal)")
print()


for t in range(cfg.total_time):

    x = torch.from_numpy(spikes[:, t])

    # Original implementation
    spike_original, u_original = original.step(x)

    # Instrumented implementation, with diagnostics enabled
    spike_instrumented, u_instrumented = instrumented.step(
        x,
        record=True,
        t=t,
        record_stdp_events=True,
    )

    # Compare outputs
    if spike_original != spike_instrumented:
        raise SystemExit(f"Spike mismatch at timestep {t}")

    if u_original != u_instrumented:
        raise SystemExit(f"Membrane potential mismatch at timestep {t}")

    # Compare every dynamical state
    compare_tensor("W", original.W, instrumented.W, t)
    compare_tensor("dW_p", original.dW_p, instrumented.dW_p, t)
    compare_tensor("dW_d", original.dW_d, instrumented.dW_d, t)

    compare_tensor("u_m", original.u_m, instrumented.u_m, t)
    compare_tensor("u_s", original.u_s, instrumented.u_s, t)
    compare_tensor("u_prev", original.u_prev, instrumented.u_prev, t)

    if instrumented.last_step_info is None:
        raise SystemExit(f"Missing diagnostics at timestep {t}")

    if (t + 1) % 10000 == 0:
        print(f"Passed: {t + 1}/{cfg.total_time}")

# ── Validate empirical STDP event records ─────────────────────────────

events = instrumented.export_stdp_events()

event_type = events["event_type"]
synapse_id = events["synapse_id"]
t_pre = events["t_pre_ms"]
t_post = events["t_post_ms"]
delta_t = events["delta_t_ms"]
dw_requested = events["delta_w_requested"]
dw_effective = events["delta_w_effective"]

n_events = len(event_type)

assert all(
    len(events[key]) == n_events
    for key in events
), "Inconsistent event array lengths."

assert np.all(np.isfinite(dw_requested))
assert np.all(np.isfinite(dw_effective))

assert np.all((event_type == 1) | (event_type == -1))
assert np.all((synapse_id >= 0) & (synapse_id < cfg.input_size))

assert np.array_equal(delta_t, t_post - t_pre)

# LTP
ltp = event_type == 1

assert np.all(delta_t[ltp] > 0), "Invalid LTP timing."
assert np.all(dw_requested[ltp] > 0), "Invalid LTP sign."
assert np.all(dw_effective[ltp] >= 0), "Invalid effective LTP sign."

# LTD
ltd = event_type == -1

assert np.all(delta_t[ltd] <= 0), "Invalid LTD timing."
assert np.all(dw_requested[ltd] < 0), "Invalid LTD sign."
assert np.all(dw_effective[ltd] <= 0), "Invalid effective LTD sign."

# Effective changes must not exceed requested changes in magnitude.
assert np.all(
    np.abs(dw_effective) <= np.abs(dw_requested) + 1e-7
), "Effective update exceeds requested update."

print("\n" + "=" * 65)
print("STDP EVENT VALIDATION")
print("=" * 65)

print(f"Total events : {n_events:,}")
print(f"LTP events   : {np.count_nonzero(ltp):,}")
print(f"LTD events   : {np.count_nonzero(ltd):,}")

print(
    "LTP dt range : "
    f"{delta_t[ltp].min() if ltp.any() else 'N/A'} to "
    f"{delta_t[ltp].max() if ltp.any() else 'N/A'} ms"
)

print(
    "LTD dt range : "
    f"{delta_t[ltd].min() if ltd.any() else 'N/A'} to "
    f"{delta_t[ltd].max() if ltd.any() else 'N/A'} ms"
)

print("Event signs and timing: VALID")

print("\n" + "=" * 65)
print("EQUIVALENCE TEST PASSED")
print("=" * 65)

print("All outputs match exactly.")
print("All internal states match exactly.")

print("\nFinal state:")
print(f"Original spikes       : {int(spikes.shape[0])}")
print(f"Final weight mean     : {original.W.mean().item():.6f}")
print(f"Final weight std      : {original.W.std().item():.6f}")
print(f"Final dW_p mean       : {original.dW_p.mean().item():.6f}")
print(f"Final dW_d mean       : {original.dW_d.mean().item():.6f}")
print(f"Final membrane u_m    : {original.u_m.item():.6f}")
print(f"Final membrane u_s    : {original.u_s.item():.6f}")
