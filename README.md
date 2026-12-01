# Computational Neuroscience: SRM-Based Learning and Synaptic Plasticity

**Mathematical modeling, computational learning, and quantitative analysis of spiking neural systems.**

This project investigates how biologically inspired synaptic learning mechanisms can extract recurring temporal structure from continuous neural activity.

It combines a Spike Response Model (SRM), Spike-Timing-Dependent Plasticity (STDP), stochastic spike-train generation, numerical simulation, and quantitative diagnostics to study the emergence of neuronal selectivity.

Implemented in Python and PyTorch, the project emphasizes mathematical consistency, reproducibility, internal-state observability, numerical validation, and scientific analysis.

---

## 1. Research Context

This project is a continuation and computational extension of an earlier implementation:

[**BioRealistic-SRM-STDP-TensorFlow**](https://github.com/PoppinElo/Neuro-SRM-STDP-TF)

The initial project explored biologically inspired neuronal dynamics and synaptic plasticity using TensorFlow. The present implementation develops that research direction further through a PyTorch-based architecture, expanded diagnostic instrumentation, numerical validation, and a broader post-simulation analysis workflow.

The underlying research direction is inspired by:

**Masquelier, T., Guyonneau, R., & Thorpe, S. J. (2008).**

*Spike Timing Dependent Plasticity Finds the Start of Repeating Patterns in Continuous Spike Trains.*

PLOS ONE, 3(1), e1377.

[https://doi.org/10.1371/journal.pone.0001377](https://doi.org/10.1371/journal.pone.0001377)

The paper investigates how STDP can enable a neuron to detect recurring spatiotemporal patterns embedded in continuous background activity.

The present project develops this research direction using an SRM-based neuronal implementation and an expanded computational analysis framework. It is an independent implementation and extension, rather than an exact reproduction of the original paper's model or experimental setup.

---

## 2. Computational Framework

The simulation models a postsynaptic neuron receiving continuous spike trains from a population of presynaptic afferents.

A recurring temporal pattern is embedded in stochastic background activity. Through STDP, synaptic weights evolve according to the relative timing of pre- and postsynaptic events.

The computational framework integrates:

- **Neural dynamics:** Spike Response Model (SRM).
- **Synaptic learning:** Spike-Timing-Dependent Plasticity (STDP).
- **Stochastic processes:** generation of temporally varying presynaptic spike trains.
- **Numerical simulation:** discrete-time evolution of neuronal and synaptic states.
- **Quantitative analysis:** neuronal response metrics, synaptic statistics, and event-level diagnostics.
- **Scientific visualization:** static analytical figures and time-resolved animation.

### Simulation configuration

| Parameter | Value |
|---|---:|
| Presynaptic afferents | 2,000 |
| Pattern-associated afferents | 1,000 |
| Background/distractor afferents | 1,000 |
| Simulation duration | 60,000 ms |
| Time resolution | 1 ms |
| Pattern duration | 50 ms |
| Pattern presentations | 300 |
| Total pattern-window duration | 15,000 ms |
| Initial synaptic weight | 0.465 |
| Random seed | 42 |

---

## 3. Mathematical Model

### 3.1 Spike Response Model

The postsynaptic neuron is modeled using two exponentially decaying components representing membrane and synaptic contributions.

The membrane component evolves according to:

$$
u_m(t) =
u_m(t-1)e^{-1/\tau_m}
+
K\sum_j w_j x_j(t)
$$

The synaptic component evolves according to:

$$
u_s(t) =
u_s(t-1)e^{-1/\tau_s}
-
K\sum_j w_j x_j(t)
$$

The combined neuronal potential is:

$$
u(t)=u_m(t)+u_s(t)
$$

where:

- $w_j$ denotes the synaptic weight of afferent $j$.
- $x_j(t)$ represents its presynaptic activity.
- $\tau_m$ and $\tau_s$ are the membrane and synaptic time constants.
- $K$ is a normalization factor.

Spike generation depends on a configured threshold and a peak-detection condition. Following a postsynaptic discharge, the neuronal state is reset according to the model parameters.

### 3.2 Spike-Timing-Dependent Plasticity

Synaptic adaptation follows an STDP mechanism with separate potentiation and depression traces.

The learning process distinguishes two temporal relationships:

- **Long-Term Potentiation (LTP):** presynaptic activity preceding postsynaptic activity.
- **Long-Term Depression (LTD):** presynaptic activity following postsynaptic activity.

The model maintains independent traces for both processes, which evolve through exponential decay and event-dependent updates.

Synaptic weights are constrained to:

$$
0 \leq w_j \leq 1
$$

Learning parameters:

| Parameter | Value |
|---|---:|
| $A_p$ | 0.03125 |
| $A_d$ | $0.87 A_p$ |
| $\tau_p$ | 16.8 ms |
| $\tau_d$ | 33.7 ms |

The implementation preserves the order of the original neuronal and synaptic operations. This is particularly important because the sequence of trace updates, weight modifications, and state resets affects the resulting dynamics.

---

## 4. Experimental Design

The simulation generates a population of stochastic presynaptic spike trains with time-varying firing rates.

A recurring 50 ms spatiotemporal pattern is embedded in the activity of a subset of afferents. The remaining afferents provide background or distractor activity.

The postsynaptic neuron receives the complete input population without an explicit supervised learning signal.

The experiment investigates:

1. How synaptic weights evolve under continuous stochastic activity.
2. Whether STDP concentrates synaptic strength on afferents associated with recurring temporal structure.
3. How neuronal response timing changes during learning.
4. How frequently the neuron responds during pattern and non-pattern periods.
5. How LTP and LTD events contribute to the resulting synaptic organization.

The input-generation process includes time-varying firing rates, stochastic spike generation, a maximum-silence constraint, and temporal jitter in pattern presentations.

The resulting input activity is not generated as a simple homogeneous Poisson process: its firing rates evolve over time according to a stochastic rate process.

---

## 5. Quantitative Results

The following measurements correspond to a simulation run using the configuration described above. They are run-specific experimental results, not universal properties of the model.

### 5.1 Simulation overview

| Measurement | Observed value |
|---|---:|
| Simulation duration | 60,000 ms |
| Presynaptic afferents | 2,000 |
| Pattern presentations | 300 |
| Total pattern-window duration | 15,000 ms |
| Total presynaptic spikes | 6,500,102 |
| Global presynaptic firing rate | 54.17 Hz |
| Recorded STDP events | 1,851,884 |
| Final synaptic weight range | [0, 1] |
| Global mean final weight | 0.1844 |
| Global final weight standard deviation | 0.3436 |

The input population exhibits similar average firing rates across the two afferent groups:

| Input population | Mean firing rate |
|---|---:|
| Pattern-associated afferents | 54.28 Hz |
| Distractor afferents | 54.06 Hz |

This similarity is important when interpreting the learning results. The observed synaptic differentiation is not accompanied by a substantial difference in the overall mean firing rates of the two input populations.

The pattern-associated group therefore does not simply receive a substantially larger number of spikes on average. The temporal organization of its activity is an important distinction.

### 5.2 Selective synaptic reorganization

One of the main findings is the difference between the final weight distributions of pattern-associated and distractor afferents.

| Metric | Pattern-associated | Distractor |
|---|---:|---:|
| Mean final weight | **0.3333** | **0.0355** |
| Median final weight | 0.00225 | 0.01720 |
| Standard deviation | 0.4348 | 0.0526 |
| Weights greater than 0.5 | **34.0%** | **0%** |
| Weights greater than or equal to 0.9 | **27.4%** | **0%** |
| Weights equal to 1 | 4.6% | 0% |
| Weights equal to 0 | 47.6% | 23.9% |

The difference between the group means is approximately **0.2978**. The mean weight of pattern-associated afferents is approximately **9.39 times** that of distractor afferents.

However, the median values reveal an important property of the resulting synaptic organization.

Despite having a substantially higher mean weight, the pattern-associated population has a low median. This indicates a strongly heterogeneous distribution: a considerable fraction of synapses reaches high weights, while many others remain close to zero.

The weight distribution therefore suggests a form of selective synaptic specialization rather than a homogeneous strengthening of all pattern-associated connections.

This distinction is important: the simulation does not strengthen every synapse associated with the recurring pattern. Instead, it produces a population in which a subset of connections becomes strongly potentiated while others remain weak or are depressed.

### 5.3 Temporal evolution of synaptic weights

Weight snapshots reveal how the two populations progressively diverge.

| Time | Pattern-associated mean | Distractor mean | Difference |
|---|---:|---:|---:|
| 0 ms | 0.4650 | 0.4650 | 0.0000 |
| 500 ms | 0.4546 | 0.4553 | -0.0007 |
| 15,000 ms | 0.2615 | 0.2037 | 0.0578 |
| 30,000 ms | 0.2983 | 0.1045 | 0.1938 |
| 45,000 ms | 0.3223 | 0.0547 | 0.2676 |
| 59,500 ms | 0.3336 | 0.0363 | 0.2973 |

The observed evolution suggests two broad stages:

1. **Initial adaptation:** both populations experience a reduction in their mean synaptic weights.
2. **Progressive differentiation:** the populations increasingly separate, with a substantially stronger reduction in distractor weights.

The separation becomes apparent during the early part of the simulation and continues to increase over time.

This temporal evolution supports the interpretation that the final synaptic differentiation emerges through learning dynamics rather than being inherited from the initial conditions.

### 5.4 Postsynaptic activity and pattern-associated responses

The simulation produced 540 postsynaptic discharges.

| Measurement | Result |
|---|---:|
| Total postsynaptic discharges | 540 |
| Discharges inside pattern windows | 336 |
| Discharges outside pattern windows | 204 |
| Fraction of discharges inside pattern windows | 62.22% |
| Fraction of discharges outside pattern windows | 37.78% |
| Presentations with at least one discharge | 300 / 300 |
| Presentations without a discharge | 0 |

The percentages above represent the distribution of all recorded postsynaptic discharges between pattern and non-pattern windows. They are not conventional true-positive and false-positive rates.

A more informative comparison considers the amount of time spent in each condition.

Pattern windows occupy 15,000 ms, corresponding to 25% of the total simulation. The remaining 45,000 ms correspond to non-pattern periods.

| Condition | Duration | Discharges | Discharges per second |
|---|---:|---:|---:|
| Pattern windows | 15 s | 336 | 22.40 |
| Outside pattern windows | 45 s | 204 | 4.53 |

The postsynaptic discharge frequency within pattern windows is approximately **4.94 times** the frequency outside those windows.

This provides stronger evidence of temporal association than the raw proportion of discharges alone: although pattern windows occupy only one quarter of the simulation, they contain nearly two thirds of all postsynaptic discharges.

These observations indicate that the neuron responds more frequently during periods containing the recurring temporal structure.

#### Response latency

Latency can be measured at two different levels.

For individual pattern-associated discharges:

| Metric | Result |
|---|---:|
| Number of discharges | 336 |
| Mean latency | 10.93 ms |
| Median latency | 7 ms |
| Standard deviation | 9.37 ms |
| Minimum latency | 0 ms |
| Maximum latency | 47 ms |

A complementary analysis measures the latency of the first postsynaptic discharge in each pattern presentation.

Across the 300 detected presentations:

| Metric | Result |
|---|---:|
| Detected presentations | 300 / 300 |
| Mean first-spike latency | **8.05 ms** |
| Median first-spike latency | **7 ms** |

These measurements describe different aspects of the response. The first characterizes all individual discharges associated with pattern windows, while the second measures the first response in each presentation.

Together, they suggest that the neuron develops a relatively early response to the recurring temporal structure under the tested experimental conditions.

### 5.5 STDP event statistics

The event-level recording provides access to individual potentiation and depression events.

| Measurement | Result |
|---|---:|
| Total STDP events | 1,851,884 |
| LTP events | 925,471 |
| LTD events | 926,413 |
| LTP proportion | 49.97% |
| LTD proportion | 50.03% |

The global number of LTP and LTD events is nearly identical.

This suggests that the final synaptic differentiation cannot be explained simply by a greater total number of potentiation events.

The temporal arrangement of events, their effective magnitudes, the evolution of the learning traces, and the bounded weight dynamics must also be considered.

The event-level analysis therefore provides a useful starting point for investigating how nearly balanced potentiation and depression event counts can produce strongly differentiated final synaptic distributions.

This is an interpretation of the observed results rather than a demonstrated causal decomposition.

---

## 6. Visualization and Experimental Analysis

The project includes a collection of scientific visualizations designed to inspect the global simulation behavior and investigate specific aspects of neuronal learning and synaptic adaptation.

The figures are complementary: some describe the temporal organization of neuronal responses, others characterize the evolution of synaptic weights, and others provide insight into the event-level mechanisms underlying plasticity.

### 6.1 Main simulation dashboard

![Static simulation analysis](output/static_analysis.png)

The main dashboard provides a compact overview of the final stage of the simulation.

It combines:

- Presynaptic spike activity.
- Postsynaptic membrane potential and firing threshold.
- Pattern-associated and non-pattern postsynaptic activity.
- Postsynaptic response latency.
- Initial and final synaptic weight distributions.
- A potential-based SNR diagnostic.

The raster representation provides a view of presynaptic activity and synaptic organization, while the membrane-potential panel illustrates the postsynaptic dynamics underlying neuronal discharges.

The weight distributions summarize the reorganization produced by learning.

The dashboard should be interpreted together with the full time-resolved animation and the supplementary figures. In particular, its final-stage view does not independently describe the complete learning trajectory.

**SNR diagnostic note:** The SNR diagnostic is retained in the current visualization for inspection, but it is not used as quantitative evidence in the results above. Its current calculation uses the returned post-reset potential, which can introduce reset-related values into the peak measurements. A separate analysis using the recorded pre-reset potential is required before interpreting it as a measure of neuronal selectivity.

### 6.2 Time-resolved simulation

[**Simulation animation — MP4**](https://github.com/PoppinElo/SpikingNeuronProject/releases/latest/download/simulation.mp4)

The animation reconstructs the recorded simulation over time using three synchronized views:

- **Neuronal activity:** presynaptic spike trains and postsynaptic discharges, with synaptic information and pattern intervals.
- **Membrane dynamics:** postsynaptic potential and firing threshold.
- **Learning metrics:** time-dependent indicators of neuronal responses and synaptic adaptation.

The animation makes it possible to inspect the progression of the experiment rather than relying exclusively on initial and final states.

In particular, it helps visualize the relationship between recurring pattern presentations, postsynaptic activity, and the progressive differentiation of synaptic weights.

The animation is generated after the numerical simulation has completed, using previously recorded data.

### 6.3 Presynaptic activity and input statistics

![Input firing rate distribution](assets/input_firing_rate_distribution.png)

The firing-rate distributions show that pattern-associated and distractor afferents have similar average activity.

Their mean firing rates are approximately 54.28 Hz and 54.06 Hz, respectively.

This observation is relevant because it reduces the plausibility of a simple explanation based on a large difference in average input activity.

The synaptic differentiation observed later in the simulation is therefore more consistent with sensitivity to the temporal organization of presynaptic activity than with a substantial difference in the groups' overall mean firing rates.

The distributions and boxplots describe empirical variability across afferents; they should not be interpreted as confidence intervals.

### 6.4 Pattern-aligned neuronal response

![Pattern aligned response](assets/pattern_aligned_response.png)

The pattern-aligned raster represents neuronal activity relative to the onset of recurring pattern presentations.

By aligning presentations at time zero, the figure makes it possible to inspect whether postsynaptic responses occur at consistent temporal positions relative to the recurring input structure.

This representation complements the aggregate discharge statistics.

The observed concentration of postsynaptic activity within pattern windows suggests a temporal association between the recurring input and neuronal firing. However, temporal alignment alone does not establish that every discharge is exclusively caused by the pattern.

### 6.5 Postsynaptic latency distribution

![Postsynaptic latency distribution](assets/postsynaptic_latency_distribution.png)

This figure characterizes the distribution of first-spike latencies across pattern presentations.

All 300 presentations produced at least one postsynaptic discharge within their respective 50 ms windows.

The mean first-spike latency was 8.05 ms, with a median of 7 ms.

The empirical cumulative distribution provides an additional perspective: it shows how quickly the first response occurs across the set of presentations, rather than summarizing the responses through a single average.

This is particularly useful for evaluating the temporal consistency of the neuronal response.

The result indicates complete presentation-level coverage for this simulation run, but it should not be interpreted as evidence of perfect classification or generalization to unseen patterns.

### 6.6 Synaptic weight evolution

![Synaptic weight evolution](assets/synaptic_weight_evolution.png)

The temporal evolution of mean synaptic weights provides one of the clearest views of the learning process.

Both populations begin with the same mean weight of 0.465.

Initially, their mean weights decrease in a similar manner. As the simulation progresses, the pattern-associated population and the distractor population increasingly diverge.

By the end of the simulation, their mean weights reach approximately 0.3333 and 0.0355, respectively.

This progressive separation is consistent with the hypothesis that recurring temporal structure influences the long-term organization of synaptic strengths.

The temporal trajectory is important because it shows that the final difference is not simply an artifact of the initial weight configuration.

### 6.7 Final synaptic weight distributions

![Final synaptic weight distribution](assets/weight_distribution.png)

The final distributions reveal that the two afferent populations undergo different forms of synaptic reorganization.

Pattern-associated synapses exhibit a broad and strongly heterogeneous distribution, including a substantial fraction of high-weight connections.

Distractor synapses, in contrast, are concentrated near zero and do not exhibit weights above 0.5 in this simulation.

The low median of the pattern-associated population is particularly informative. It indicates that the higher group mean is driven by a subset of strongly potentiated connections rather than by a uniform increase across all pattern-associated synapses.

This suggests that the learning mechanism produces a selective organization of the synaptic population.

### 6.8 Neuronal activity

![Neuronal activity](assets/neuronal_activity.png)

The neuronal activity figure provides an additional view of the postsynaptic response dynamics.

Together with the pattern-aligned raster and latency distribution, it helps characterize how neuronal discharges are distributed in time and how they relate to the recurring input structure.

These visualizations should be interpreted alongside the quantitative response measurements rather than as independent evidence of classification performance.

### 6.9 Empirical STDP learning window

![Empirical STDP analysis](assets/stdp_empirical_analysis.png)

The empirical STDP analysis examines the effective synaptic modifications associated with the relative timing of pre- and postsynaptic events.

Using the convention:

$$
\Delta t = t_{\mathrm{post}} - t_{\mathrm{pre}}
$$

positive values correspond to presynaptic events occurring before postsynaptic events, while negative values correspond to presynaptic events occurring after postsynaptic events.

The empirical relationship between relative timing and effective weight modification provides a direct view of the learning behavior recorded during the simulation.

This analysis connects the microscopic timing of individual events with the macroscopic changes observed in the final synaptic population.

### 6.10 Synaptic trace dynamics

![STDP trace dynamics](assets/stdp_trace_dynamics.png)

The trace dynamics visualization provides insight into the internal state variables governing synaptic adaptation.

The potentiation and depression traces evolve over time through event-dependent updates and exponential decay.

Their interaction determines how previous neuronal events influence subsequent synaptic modifications.

This is particularly relevant because the final synaptic organization depends not only on the number of events but also on the temporal history retained by the learning traces.

---

## 7. Conclusions and Interpretation

The results show that a neuron trained with an SRM-based STDP mechanism can develop a selective synaptic organization in response to recurring temporal patterns embedded in stochastic background activity. This reorganization is accompanied by an increased postsynaptic response rate during pattern presentations. The findings provide evidence of temporal selectivity emerging from local synaptic plasticity, while also highlighting the heterogeneous nature of the resulting synaptic changes.

### 7.1 Temporal Structure and Selective Synaptic Reorganization

Pattern-associated and distractor afferents exhibit nearly identical mean firing rates (54.28 Hz and 54.06 Hz, respectively). Despite this similarity, their final synaptic weight distributions differ substantially:

- Pattern-associated synapses: mean weight of 0.3333.
- Distractor synapses: mean weight of 0.0355.
- Ratio between group means: approximately 9.39.

Both groups begin with identical weights, but their trajectories progressively diverge during learning. This suggests that the temporal organization of presynaptic activity, rather than large differences in overall firing rate, is associated with the observed synaptic differentiation.

### 7.2 Heterogeneous Synaptic Specialization

Synaptic differentiation is not homogeneous across the pattern-associated population. Its final weight distribution is highly dispersed:

- 47.6% of pattern-associated synapses have zero weight.
- 34.0% have weights above 0.5.
- The median weight is approximately 0.00225, despite a mean of 0.3333.

In contrast, distractor synapses have a mean weight of 0.0355, and none reach a weight above 0.5.

These results suggest that learning does not uniformly strengthen all pattern-associated connections. Instead, it produces a heterogeneous organization in which a subset of synapses becomes strongly potentiated while many others remain weak or are depressed.

### 7.3 Postsynaptic Activity and Temporal Association

Postsynaptic discharges are more frequent during pattern presentations than during background intervals:

- 62.22% of all postsynaptic discharges occur within pattern windows, which account for only 25% of the simulation time.
- The discharge rate is 22.4 spikes/s during pattern windows, compared with 4.53 spikes/s outside them.
- The ratio between these rates is approximately 4.94.

All 300 pattern presentations contain at least one postsynaptic discharge. The mean latency of the first discharge within each presentation is 8.05 ms, with a median of 7 ms.

Together, these observations indicate a strong temporal association between recurring input patterns and postsynaptic activity. However, they should not be interpreted as evidence of perfect classification or generalization to unseen patterns, since the experiment does not implement an independent detection or evaluation protocol.

### 7.4 What STDP Event Statistics Reveal

The total number of potentiation and depression events is nearly balanced:

- LTP events: 925,471 (49.97%).
- LTD events: 926,413 (50.03%).

Therefore, the final synaptic differentiation cannot be explained simply by a greater number of potentiation events. Differences in event timing, effective weight changes, trace dynamics, and weight-boundary effects may contribute to the resulting organization.

A more detailed causal decomposition would be necessary to determine the relative contribution of these mechanisms.

### 7.5 Numerical Validation and Reproducibility

The implementation was compared against an archived baseline using the same configuration and input sequence.

The comparison validated:

- Exact agreement across all 60,000 simulation timesteps.
- Bitwise equality (`torch.equal`) of neuronal outputs and internal states.
- Agreement in the timing and type of all 1,851,884 STDP events.
- Consistency of the final synaptic and neuronal states.

This establishes numerical equivalence with the archived implementation for the tested configuration and input sequence. It does not establish equivalence across arbitrary configurations or stochastic input realizations.

### 7.6 Scope, Limitations, and Future Directions

The results should be interpreted within the scope of the current experimental design. The simulation uses a predefined recurring pattern, a single random seed, and one parameter configuration. Consequently, the findings do not yet establish robustness across different patterns, network conditions, or parameter regimes.

Several directions could extend the analysis:

- Evaluate learning across multiple random seeds.
- Test different pattern structures and temporal statistics.
- Investigate the sensitivity of synaptic differentiation to STDP parameters.
- Separate the contributions of event timing, trace dynamics, and weight-boundary effects.
- Evaluate pattern detection using independent test sequences and explicit performance metrics.

### Overall Interpretation

This experiment demonstrates how local spike-timing-dependent plasticity can reorganize a synaptic population in response to recurring temporal structure, even when pattern-associated and background inputs have similar average firing rates. The resulting organization is heterogeneous rather than uniform, and it is accompanied by an increased postsynaptic response rate during pattern presentations.

The combination of quantitative diagnostics, event-level analysis, and numerical validation provides a foundation for further investigating the relationship between temporal input structure, synaptic plasticity, and neuronal selectivity.

---

## 8. Diagnostics and Numerical Validation

An important component of the project is the separation between the simulation's mathematical operations and its observational instrumentation.

A dedicated diagnostic system records internal neuronal states and synaptic events without modifying the underlying model dynamics.

### 8.1 Exported diagnostic datasets

| Dataset | Recorded information |
|---|---|
| `input_spikes.npz` | Presynaptic spike trains and pattern information |
| `input_statistics.npz` | Firing rates, inter-spike intervals, and input statistics |
| `neuron_dynamics.npz` | Membrane components, weighted input, pre-reset potential, and spikes |
| `stdp_statistics.npz` | LTP/LTD activity and trace statistics |
| `stdp_events.npz` | Individual STDP events and synaptic modifications |
| `synaptic_state.npz` | Final synaptic states and weight snapshots |

The diagnostic datasets are stored in:

```text
output/diagnostics/
```

The recording system includes time-resolved internal states, event-level synaptic information, and periodic weight snapshots. This makes it possible to investigate the simulation beyond its final outputs.

### 8.2 Baseline equivalence validation

The instrumented neuronal implementation includes a comparison against the original implementation.

The validation script is:

```text
baseline/compare_neuron.py
```

It compares both implementations using the same archived input sequence.

The procedure checks:

- Postsynaptic spike outputs.
- Membrane potential outputs.
- Synaptic weights.
- Potentiation and depression traces.
- Internal membrane states.
- Previous membrane potential.

Internal states are compared using exact tensor equality.

The script also checks the consistency of recorded STDP events, including event types, synapse indices, timing relationships, and effective weight modifications.

This validation is designed to verify that the addition of diagnostic instrumentation preserves the original implementation's behavior for the tested configuration and input sequence.

---

## 9. Project Architecture

```text
SpikingNeuronProject/
│
├── assets/
│   └── Experimental and analytical figures
│
├── baseline/
│   ├── compare_neuron.py
│   ├── config_original.py
│   ├── config_original_used.json
│   ├── inputs_original.py
│   ├── metrics_original.py
│   ├── neuron_original.py
│   ├── reference_original.npz
│   ├── run_baseline.py
│   └── source_hashes.json
│
├── output/
│   ├── simulation.mp4
│   ├── static_analysis.png
│   └── diagnostics/
│
├── animation.py
├── benchmark_resolution.py
├── config.py
├── diagnostics.py
├── generate_additional_figures.py
├── generate_experimental_figures.py
├── inputs.py
├── main.py
├── metrics.py
├── neuron.py
├── visualization.py
│
├── requirements.txt
└── .gitignore
```

### Main modules

| Module | Description |
|---|---|
| `config.py` | Model and simulation configuration |
| `inputs.py` | Stochastic input and temporal pattern generation |
| `neuron.py` | SRM dynamics and STDP learning |
| `metrics.py` | Neuronal response and performance metrics |
| `diagnostics.py` | Internal-state and event-level recording |
| `main.py` | Main simulation pipeline |
| `visualization.py` | Static scientific analysis |
| `animation.py` | Post-simulation animation |
| `generate_additional_figures.py` | Supplementary experimental analysis |
| `generate_experimental_figures.py` | Additional synaptic and neuronal visualizations |
| `benchmark_resolution.py` | Simulation and visualization resolution benchmarking |

---

## 10. Installation and Execution

### Requirements

- Python 3.10+
- PyTorch 2.0+
- NumPy 1.24+
- Matplotlib 3.7+
- FFmpeg for MP4 generation

### Clone the repository

```bash
git clone <repository-url>
cd SpikingNeuronProject
```

### Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the simulation

```bash
python main.py
```

The main execution generates the simulation outputs, diagnostic datasets, static analysis figure, and MP4 animation.

Supplementary figures can be generated separately:

```bash
python generate_additional_figures.py
python generate_experimental_figures.py
```

These scripts use previously exported simulation and baseline data.

---

## 11. Validation

The validation was successfully completed across all 60,000 simulation timesteps.

The instrumented and original implementations produced **exactly matching outputs and internal states**, verified using `torch.equal`. The validation also confirmed the consistency of all 1,851,884 recorded STDP events, including event types, temporal relationships, and weight modification signs.

These results demonstrate that the diagnostic instrumentation preserves the original neuronal implementation's behavior for the tested configuration and archived input sequence.

---

## 12. Technologies

- **Python** — Computational framework and experimental workflow.
- **PyTorch** — Tensor-based numerical simulation and neuronal dynamics.
- **NumPy** — Stochastic input generation and numerical analysis.
- **Matplotlib** — Scientific visualization and animation.
- **FFmpeg** — Video encoding.

---

## 13. License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## References

1. Masquelier, T., Guyonneau, R., & Thorpe, S. J. (2008). *Spike Timing Dependent Plasticity Finds the Start of Repeating Patterns in Continuous Spike Trains.* PLOS ONE, 3(1), e1377. [https://doi.org/10.1371/journal.pone.0001377](https://doi.org/10.1371/journal.pone.0001377)

2. [BioRealistic-SRM-STDP-TensorFlow — Previous implementation](https://github.com/PoppinElo/Neuro-SRM-STDP-TF)