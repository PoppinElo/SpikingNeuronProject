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

    # ── Single-step update ────────────────────────────────────────────────────

    def step(self, x: torch.Tensor) -> tuple[float, float]:
        """
        Advance the neuron by one millisecond.

        Parameters
        ----------
        x : float32 tensor of shape (input_size,)
            Presynaptic spike vector at this timestep (0 or 1).

        Returns
        -------
        (spike, u) : (float, float)
            spike — 1.0 if the neuron fired this step, else 0.0
            u     — membrane potential after this step
        """
        # ── SRM update (equations [1], [2], [3]) ─────────────────────────────
        weighted_input = self.K * torch.dot(self.W, x)

        self.u_m = self.u_m * self.decay_m + weighted_input
        self.u_s = self.u_s * self.decay_s - weighted_input
        u_new    = self.u_m + self.u_s

        # ── Spike detection (equation [5]) ────────────────────────────────────
        spike = 0.0
        if (u_new > self.theta) and (u_new > self.u_prev):
            # Post-spike reset (equation [6])
            self.u_m = torch.tensor(self.cfg.reset_um_factor * self.theta)
            self.u_s = torch.tensor(self.cfg.reset_us_factor * self.theta)
            spike = 1.0

        # Current total potential (used as u_prev in next step)
        u_current = (self.u_m + self.u_s).item()
        self.u_prev = torch.tensor(u_current)

        # ── STDP (exact order of operations from notebook) ────────────────────
        self._stdp_update(x, spike)

        return spike, u_current

    # ── STDP internal update ──────────────────────────────────────────────────

    def _stdp_update(self, x: torch.Tensor, spike: float) -> None:
        """
        Apply STDP weight update for one timestep.

        The order of Steps A → B → C is critical and mirrors the notebook
        exactly.  Do not reorder.
        """
        pre_fired = x > 0   # boolean mask of active presynaptic afferents

        # ── Step A: handle postsynaptic spike ─────────────────────────────────
        if spike == 1.0:
            # Apply accumulated LTP to all weights
            self.W = torch.clamp(self.W + self.dW_p, 0.0, 1.0)
            # Reset LTP traces (they were "consumed" by the spike)
            self.dW_p.zero_()
            # Arm LTD traces — any future presynaptic spike will be depressed
            self.dW_d.fill_(self.cfg.A_d)

        # ── Step B: decay both traces ──────────────────────────────────────────
        self.dW_p *= self.decay_p
        self.dW_d *= self.decay_d

        # ── Step C: process incoming presynaptic spikes ───────────────────────
        if pre_fired.any():
            # LTP trace reset for active afferents (nearest-spike approximation)
            self.dW_p[pre_fired] = self.cfg.A_p

            # LTD applied immediately upon presynaptic spike
            self.W[pre_fired] = torch.clamp(
                self.W[pre_fired] - self.dW_d[pre_fired], 0.0, 1.0
            )
            # LTD trace consumed for those afferents
            self.dW_d[pre_fired] = 0.0

    # ── Convenience accessors ─────────────────────────────────────────────────

    def weights(self) -> torch.Tensor:
        """Return a copy of the current weight vector."""
        return self.W.clone()

    def reset_state(self) -> None:
        """Reset membrane state but keep learned weights (useful for replay)."""
        self.u_m    = torch.tensor(0.0)
        self.u_s    = torch.tensor(0.0)
        self.u_prev = torch.tensor(0.0)
