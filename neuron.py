"""
neuron.py
---------
Implements the bio-realistic SRM neuron with online STDP.

Mathematical design — faithful to the notebook
-----------------------------------------------

Spike Response Model (SRM)
~~~~~~~~~~~~~~~~~~~~~~~~~~
Instead of solving the LIF ODE explicitly, we use Gerstner's Spike Response
Model with two decoupled state variables whose sum gives the membrane potential.

At every timestep t (dt = 1 ms):

    u_m(t) = u_m(t-1) * exp(-1/τ_m)  +  K * Σ_j w_j * x_j(t)     [1]
    u_s(t) = u_s(t-1) * exp(-1/τ_s)  -  K * Σ_j w_j * x_j(t)     [2]
    u(t)   = u_m(t) + u_s(t)                                        [3]

The kernel K normalises the peak of the EPSP to 1:

    K = (τ_m/τ_s)^(τ_m/(τ_m-τ_s))  *  τ_s/(τ_m-τ_s)             [4]

Spike condition (same dual guard as notebook):

    spike  if  u(t) > θ  AND  u(t) > u(t-1)                        [5]

Post-spike reset (models the negative afterpotential, Gerstner SRM):

    u_m ← -2 * θ
    u_s ← +4 * θ                                                    [6]

STDP rule — exact order of operations from the notebook
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Two per-synapse trace variables:
    dW_p[j] : LTP trace — accumulates since last presynaptic spike of j
    dW_d[j] : LTD trace — accumulates since last postsynaptic spike

On every timestep, IN THIS EXACT ORDER:

Step A — if postsynaptic spike just fired:
    W      ← clip(W + dW_p, 0, 1)   # apply accumulated LTP
    dW_p   ← 0                       # reset LTP traces
    dW_d   ← A_d  (all synapses)     # arm LTD traces

Step B — decay both traces:
    dW_p   ← dW_p * exp(-1/τ_p)
    dW_d   ← dW_d * exp(-1/τ_d)

Step C — process incoming presynaptic spikes (for each j where x_j > 0):
    dW_p[j] ← A_p             # reset LTP trace to peak (nearest-spike)
    W[j]    ← clip(W[j] - dW_d[j], 0, 1)   # apply LTD immediately
    dW_d[j] ← 0               # reset LTD trace for this synapse

This implements the additive nearest-spike STDP window:
    ΔW_j = +A_p * exp((t_j - t_i) / τ_p)   if t_j ≤ t_i   [LTP]
    ΔW_j = -A_d * exp((t_i - t_j) / τ_d)   if t_j > t_i   [LTD]
"""

import math
import numpy as np
import torch
from config import SimulationConfig


# ─────────────────────────────────────────────────────────────────────────────
# SRM Neuron
# ─────────────────────────────────────────────────────────────────────────────

class SRMNeuron:
    """
    Stateful SRM neuron with online STDP learning.

    All state tensors live on CPU (float32).  The neuron is stepped one
    millisecond at a time by calling `step(x)`.

    Parameters
    ----------
    cfg : SimulationConfig
    """

    def __init__(self, cfg: SimulationConfig) -> None:
        self.cfg = cfg
        N = cfg.input_size

        # ── Derived constants ─────────────────────────────────────────────────
        tm, ts = cfg.tau_m, cfg.tau_s

        # EPSP normalisation factor  (equation [4])
        self.K: float = (tm / ts) ** (tm / (tm - ts)) * ts / (tm - ts)

        # Firing threshold
        self.theta: float = cfg.threshold_factor * N

        # Pre-computed exponential decay factors (applied each ms)
        self.decay_m: float = math.exp(-1.0 / tm)
        self.decay_s: float = math.exp(-1.0 / ts)
        self.decay_p: float = math.exp(-1.0 / cfg.tau_p)
        self.decay_d: float = math.exp(-1.0 / cfg.tau_d)

        # ── State variables ───────────────────────────────────────────────────
        # Membrane potential components (scalars)
        self.u_m = torch.tensor(0.0)
        self.u_s = torch.tensor(0.0)
        self.u_prev = torch.tensor(0.0)   # u at previous timestep (for guard [5])

        # Synaptic weights — initialised uniformly to w_init  (equation init)
        self.W = torch.full((N,), cfg.w_init, dtype=torch.float32)

        # STDP traces
        self.dW_p = torch.zeros(N, dtype=torch.float32)  # LTP trace
        self.dW_d = torch.zeros(N, dtype=torch.float32)  # LTD trace

        # ── Observability (does not participate in simulation dynamics) ─────────
        self.last_step_info = None
        self._last_stdp_info = None

        # ── Empirical STDP event logging (observational only) ────────────────
        self.last_pre_spike_times = np.full(N, -1, dtype=np.int64)
        self.last_post_spike_time = -1

        self._stdp_event_chunks = {
            "event_type": [],
            "synapse_id": [],
            "t_pre_ms": [],
            "t_post_ms": [],
            "delta_t_ms": [],
            "delta_w_requested": [],
            "delta_w_effective": [],
        }

    # ── Single-step update ────────────────────────────────────────────────────

    def step(
        self,
        x: torch.Tensor,
        record: bool = False,
        record_stdp: bool | None = None,
        t: int | None = None,
        record_stdp_events: bool = False,
    ) -> tuple[float, float]:
        """
        Advance the neuron by one millisecond.

        Parameters
        ----------
        x : float32 tensor of shape (input_size,)
            Presynaptic spike vector.
        record : bool
            Capture neuronal dynamics.
        record_stdp : bool | None
            Capture STDP statistics independently.
            If None, follows the value of record.
        """

        # Backward compatibility:
        # record=True continues capturing both categories.
        if record_stdp is None:
            record_stdp = record

        if record_stdp_events and t is None:
            raise ValueError(
                "A timestep must be provided when recording STDP events."
            )

        # ── SRM update (original equations and order) ───────────────────────
        weighted_input = self.K * torch.dot(self.W, x)

        self.u_m = self.u_m * self.decay_m + weighted_input
        self.u_s = self.u_s * self.decay_s - weighted_input
        u_new = self.u_m + self.u_s

        # Observational capture before spike detection/reset
        if record:
            u_new_value = u_new.item()
            u_m_pre_reset = self.u_m.item()
            u_s_pre_reset = self.u_s.item()
            weighted_input_value = weighted_input.item()

        # ── Spike detection (original condition) ────────────────────────────
        spike = 0.0

        if (u_new > self.theta) and (u_new > self.u_prev):

            # Original reset
            self.u_m = torch.tensor(self.cfg.reset_um_factor * self.theta)
            self.u_s = torch.tensor(self.cfg.reset_us_factor * self.theta)
            spike = 1.0

        # Original state update
        u_current = (self.u_m + self.u_s).item()
        self.u_prev = torch.tensor(u_current)

        # ── STDP (original order preserved) ─────────────────────────────────
        self._stdp_update(
            x,
            spike,
            record=record_stdp,
            t=t,
            record_events=record_stdp_events,
        )

        # ── Observational capture ───────────────────────────────────────────
        if record or record_stdp:

            self.last_step_info = {}

            if record:
                self.last_step_info.update({
                    "weighted_input": weighted_input_value,
                    "u_new": u_new_value,
                    "u_m_pre_reset": u_m_pre_reset,
                    "u_s_pre_reset": u_s_pre_reset,
                    "u_m_post_reset": self.u_m.item(),
                    "u_s_post_reset": self.u_s.item(),
                    "u_current": u_current,
                    "spike": spike,
                })

            if record_stdp:
                self.last_step_info.update(self._last_stdp_info)

        else:
            self.last_step_info = None

        return spike, u_current

    def _record_stdp_event_batch(
        self,
        event_type: int,
        synapse_ids: np.ndarray,
        t_pre: np.ndarray,
        t_post: np.ndarray,
        delta_w_requested: np.ndarray,
        weights_before: np.ndarray,
        weights_after: np.ndarray,
    ) -> None:
        """Store an observational batch of actual STDP weight updates."""

        effective = weights_after - weights_before
        delta_t = t_post - t_pre

        chunks = self._stdp_event_chunks

        chunks["event_type"].append(
            np.full(len(synapse_ids), event_type, dtype=np.int8)
        )
        chunks["synapse_id"].append(
            synapse_ids.astype(np.int32, copy=True)
        )
        chunks["t_pre_ms"].append(
            t_pre.astype(np.int32, copy=True)
        )
        chunks["t_post_ms"].append(
            t_post.astype(np.int32, copy=True)
        )
        chunks["delta_t_ms"].append(
            delta_t.astype(np.int32, copy=True)
        )
        chunks["delta_w_requested"].append(
            delta_w_requested.astype(np.float32, copy=True)
        )
        chunks["delta_w_effective"].append(
            effective.astype(np.float32, copy=True)
        )

    def export_stdp_events(self) -> dict:
        """Export recorded STDP events as NumPy arrays."""

        result = {}

        dtypes = {
            "event_type": np.int8,
            "synapse_id": np.int32,
            "t_pre_ms": np.int32,
            "t_post_ms": np.int32,
            "delta_t_ms": np.int32,
            "delta_w_requested": np.float32,
            "delta_w_effective": np.float32,
        }

        for key, dtype in dtypes.items():
            chunks = self._stdp_event_chunks[key]

            if chunks:
                result[key] = np.concatenate(chunks)
            else:
                result[key] = np.empty(0, dtype=dtype)

        return result

    # ── STDP internal update ──────────────────────────────────────────────────

    def _stdp_update(
        self,
        x: torch.Tensor,
        spike: float,
        record: bool = False,
        t: int | None = None,
        record_events: bool = False,
    ) -> None:
        """
        Apply STDP weight update for one timestep.

        Original operations and their order are preserved.
        Observational diagnostics are optional.
        """

        pre_fired = x > 0

        # Default observational statistics
        if record:
            ltp_total = 0.0
            ltp_n_changed = 0
            ltp_max = 0.0

            ltd_total = 0.0
            ltd_n_changed = 0
            ltd_max = 0.0

        # ── Step A: handle postsynaptic spike ─────────────────────────────────
        if spike == 1.0:

            # Observational capture: identify presynaptic events contributing
            # to the current LTP update.
            if record_events:

                last_pre = self.last_pre_spike_times
                trace = self.dW_p.detach().cpu().numpy()

                valid = (last_pre >= 0) & (trace > 0.0)
                event_ids = np.flatnonzero(valid)

                if event_ids.size > 0:
                    event_ids_t = torch.as_tensor(
                        event_ids,
                        dtype=torch.long,
                    )

                    event_t_pre = last_pre[event_ids].copy()
                    event_t_post = np.full(
                        event_ids.size,
                        t,
                        dtype=np.int64,
                    )

                    requested = trace[event_ids].copy()

                    weights_before_events = (
                        self.W[event_ids_t]
                        .detach()
                        .cpu()
                        .numpy()
                        .copy()
                    )

            if record:
                weights_before_ltp = self.W.clone()

            # Original operation: unchanged
            self.W = torch.clamp(self.W + self.dW_p, 0.0, 1.0)

            # Observational capture: effective LTP after clipping.
            if record_events and event_ids.size > 0:

                weights_after_events = (
                    self.W[event_ids_t]
                    .detach()
                    .cpu()
                    .numpy()
                    .copy()
                )

                self._record_stdp_event_batch(
                    event_type=1,
                    synapse_ids=event_ids,
                    t_pre=event_t_pre,
                    t_post=event_t_post,
                    delta_w_requested=requested,
                    weights_before=weights_before_events,
                    weights_after=weights_after_events,
                )

            if record:
                ltp_delta = self.W - weights_before_ltp

                ltp_total = ltp_delta.clamp_min(0.0).sum().item()
                ltp_n_changed = torch.count_nonzero(ltp_delta).item()
                ltp_max = ltp_delta.max().item()

            # Original operations: unchanged
            self.dW_p.zero_()
            self.dW_d.fill_(self.cfg.A_d)

            if record_events:
                self.last_pre_spike_times.fill(-1)
                self.last_post_spike_time = t

        # ── Step B: decay both traces ─────────────────────────────────────────
        self.dW_p *= self.decay_p
        self.dW_d *= self.decay_d

        # ── Step C: process incoming presynaptic spikes ───────────────────────
        if pre_fired.any():

            # Original operation: unchanged
            self.dW_p[pre_fired] = self.cfg.A_p

            if record_events:
                pre_fired_np = (
                    pre_fired.detach().cpu().numpy()
                )

                event_ids = np.empty(0, dtype=np.int64)

                if self.last_post_spike_time >= 0:
                    trace_d = self.dW_d.detach().cpu().numpy()

                    valid = pre_fired_np & (trace_d > 0.0)
                    event_ids = np.flatnonzero(valid)

                if event_ids.size > 0:
                    event_ids_t = torch.as_tensor(
                        event_ids,
                        dtype=torch.long,
                    )

                    event_t_pre = np.full(
                        event_ids.size, t, dtype=np.int64
                    )

                    event_t_post = np.full(
                        event_ids.size,
                        self.last_post_spike_time,
                        dtype=np.int64,
                    )

                    requested = -trace_d[event_ids].copy()

                    weights_before_events = (
                        self.W[event_ids_t]
                        .detach()
                        .cpu()
                        .numpy()
                        .copy()
                    )

            if record:
                weights_before_ltd = self.W[pre_fired].clone()

            # Original operation: unchanged
            self.W[pre_fired] = torch.clamp(
                self.W[pre_fired] - self.dW_d[pre_fired],
                0.0,
                1.0
            )

            if record_events and event_ids.size > 0:
                weights_after_events = (
                    self.W[event_ids_t]
                    .detach()
                    .cpu()
                    .numpy()
                    .copy()
                )

                self._record_stdp_event_batch(
                    event_type=-1,
                    synapse_ids=event_ids,
                    t_pre=event_t_pre,
                    t_post=event_t_post,
                    delta_w_requested=requested,
                    weights_before=weights_before_events,
                    weights_after=weights_after_events,
                )

            if record:
                weights_after_ltd = self.W[pre_fired]
                ltd_delta = weights_after_ltd - weights_before_ltd

                ltd_total = (-ltd_delta).clamp_min(0.0).sum().item()
                ltd_n_changed = torch.count_nonzero(ltd_delta).item()
                ltd_max = (-ltd_delta).max().item()

            # Original operation: unchanged
            self.dW_d[pre_fired] = 0.0

            if record_events:
                self.last_pre_spike_times[pre_fired_np] = t

        # ── Observational statistics ──────────────────────────────────────────
        if record:
            self._last_stdp_info = {
                "ltp_total": ltp_total,
                "ltp_n_changed": ltp_n_changed,
                "ltp_max": ltp_max,

                "ltd_total": ltd_total,
                "ltd_n_changed": ltd_n_changed,
                "ltd_max": ltd_max,

                "dW_p_mean": self.dW_p.mean().item(),
                "dW_p_max": self.dW_p.max().item(),
                "dW_p_active": torch.count_nonzero(self.dW_p).item(),

                "dW_d_mean": self.dW_d.mean().item(),
                "dW_d_max": self.dW_d.max().item(),
                "dW_d_active": torch.count_nonzero(self.dW_d).item(),
            }
        else:
            self._last_stdp_info = None

    # ── Convenience accessors ─────────────────────────────────────────────────

    def weights(self) -> torch.Tensor:
        """Return a copy of the current weight vector."""
        return self.W.clone()

    def reset_state(self) -> None:
        """Reset membrane state but keep learned weights (useful for replay)."""
        self.u_m    = torch.tensor(0.0)
        self.u_s    = torch.tensor(0.0)
        self.u_prev = torch.tensor(0.0)
