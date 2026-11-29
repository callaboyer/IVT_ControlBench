# IVT_ControlBench

This repository contains the simulation environment, controller baselines, and benchmarking suite for a bioprocess control research project focused on real-time closed-loop optimization of mRNA *in vitro* transcription (IVT).

The primary objective of this project is to construct a mechanistic, Gymnasium-compatible reinforcement learning and control benchmark by systematically modeling coupled reaction kinetics, cofactor chelation, and Process Analytical Technology (PAT) observability constraints—specifically, Mg²⁺–NTP stoichiometry and enzymatic pyrophosphate (PPi) inhibition under realistic sensor noise and partial observability.

## Methodology

Modern biopharmaceutical process development frequently relies on static fed-batch recipes or empirical response-surface heuristics that fail to adapt to batch-to-batch kinetic variability. This project takes a first-principles, physics-informed approach, integrating a coupled ordinary differential equation (ODE) digital twin with sequential control formulations to evaluate how closed-loop feedback improves full-length mRNA titer and raw material efficiency.

The control and simulation pipeline is structured sequentially:

1. **Mechanistic Kinetic Core** ($`\dfrac{d\mathbf{x}}{dt}`$): Established the foundational mass-balance ODE system modeling T7 RNA polymerase initiation and elongation, nucleotide triphosphate (ATP, UTP, CTP, GTP) consumption, free Mg²⁺ chelation, inorganic pyrophosphate (PPi) accumulation, and pyrophosphatase degradation:

  $$
\frac{d\mathbf{x}}{dt} = \mathbf{S} \cdot \mathbf{v}(\mathbf{x}, \mathbf{u}; \boldsymbol{\theta}) + \frac{F_{\text{in}}(t)}{V(t)}\left(\mathbf{x}_{\text{feed}} - \mathbf{x}\right)
  $$

2. **Stoichiometric Cofactor & Impurity Coupling:** Modeled the nonlinear sensitivity of transcription velocity to free Mg²⁺ availability alongside double-stranded RNA (dsRNA) byproduct formation and Mg₂PPi precipitation thresholds.
3. **PAT Sensor & Partial Observability Layer** ($\mathcal{O}$)**:** Accounted for real-world bioprocess monitoring constraints by introducing simulated online spectroscopy (Raman, UV-Vis), pH, and volume measurements with configurable Gaussian noise, sampling delays, and latent unmeasured states (POMDP formulation).
6. **Domain Randomization & Disturbance Injection:** Mitigated simulation-to-reality overfitting by perturbing kinetic rate constants (k<sub>cat</sub>, K<sub>m</sub>), initial enzyme activity, and feed pump drift across randomized evaluation seeds.
7. **Closed-Loop Control Baselines:** Benchmarked static open-loop batch and constant-feed recipes against classical Proportional-Integral-Derivative (PID) controllers, Nonlinear Model Predictive Control (NMPC), and deep Reinforcement Learning agents (PPO, SAC) using multi-objective reward shaping.

## Results

By dynamically regulating NTP and MgCl₂ feed rates in response to real-time reaction states, closed-loop adaptive policies consistently outperform fixed fed-batch baselines across randomized kinetic disturbances—increasing terminal full-length mRNA titer (g/L) and NTP conversion efficiency while suppressing dsRNA impurity ratios and Mg₂PPi precipitation violations.

## Repository Structure

- `ivt_controlbench/`: Core Python package containing the Gymnasium environment (`envs/`), coupled ODE reaction solver (`kinetics/`), PAT observation wrappers (`sensors/`), and baseline controllers (`controllers/`).
- `configs/`: YAML configuration files defining nominal kinetic parameters, stoichiometric matrices, pump bounds, and disturbance profiles.
- `scripts/run_benchmark.py`: Primary CLI script for training RL policies, executing multi-episode controller evaluations, and generating summary performance plots.
- `tests/`: Automated unit tests verifying mass conservation, thermodynamic equilibrium bounds, and ODE solver stability.
- `pyproject.toml`: Package metadata and dependency specifications.

## Environment & Reproduction

Due to runtime requirements for multi-episode ODE integration and policy training, benchmark rollouts are executed locally in a Python 3.10+ environment. To reproduce this project locally:

1. Clone this repository:
   ```bash
   git clone git@github.com:callaboyer/IVT_ControlBench.git
   cd IVT_ControlBench
2. Create and activate a virtual environment (or Conda environment):
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
3. Install the package and required dependencies:
   ```bash
   pip install -e ".[dev]"
4. Verify mass-balance and solver stability with the test suite:
   ```bash
   pytest tests/
5. Execute the standardized evaluation benchmark across baseline controllers:
   ```bash
   python scripts/run_benchmark.py --controllers batch pid mpc ppo --n-episodes 50
