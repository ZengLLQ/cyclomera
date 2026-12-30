# Cyclomera

[![CI](https://github.com/ZengLLQ/cyclomera/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengLLQ/cyclomera/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Domain](https://img.shields.io/badge/domain-Macrocyclic%20Peptides%20%26%20Flow--SPPS%20GMP-teal.svg)](#)

**Cyclomera** is a multi-subsystem computational drug discovery, molecular biophysics, continuous-flow peptide manufacturing, and programmable logic plant-control simulator for **beyond-Rule-of-5 (bRo5) macrocyclic peptide therapeutics**.

It couples **nine cohesive scientific and industrial-control engines** into one self-contained platform spanning early medicinal-chemistry lead design through GMP batch release:

1. **Macrocyclic Peptide Chemistry & bRo5 Cheminformatics** (`chemistry.py`): 34 canonical and medicinal-chemistry non-canonical residues ($N$-methylated, D-stereoisomers, Aib, RCM alkene stapling `S5`/`R8`, `Nal`, `Cha`, `Orn`, `Nle`), 6 cyclic/linear topologies, exact elemental conservation, Henderson-Hasselbalch $\mathrm{p}I$ root finding, and bRo5 chameleonic descriptors.
2. **Internal-Coordinate 3D Kinematics & Holonomic Loop Closure** (`kinematics.py`): Exact Natural Extension Reference Frame (NeRF) backbone/side-chain reconstruction, cis/trans amide isomerism, damped Levenberg-Marquardt 6-DOF Kinematic Loop Closure (KIC) converging to sub-$10^{-4}\,\text{\AA}$ closure RMSD, Ramachandran Fourier potentials, Kabsch SVD superposition, and Taylor-Butina conformer clustering.
3. **Chameleonic Implicit-Dielectric Force Field & Parallel-Tempering Sampling** (`conformer_md.py`): Soft-core regularized Lennard-Jones 12-6 with exact analytical Cartesian gradients, dielectric-modulated Intramolecular Hydrogen Bond (IMHB) networks, screened amide electrostatics, Fibonacci-sphere Shrake-Rupley polar/apolar SASA quadrature, and Parallel-Tempering Replica-Exchange Monte Carlo (PT-REMC) quantifying $\Delta\mathrm{PSA}_{\text{3D}}$ and water-to-membrane conformational switching free energy $\Delta G_{\text{switch}}$.
4. **Inhomogeneous Solubility-Diffusion (ISD) Bilayer Permeability & Oral PK** (`permeability.py`): Boltzmann-coupled conformational transfer free-energy profiles $\Delta G(z)$ across a continuous phospholipid bilayer dielectric gradient $\varepsilon(z)$, series Unstirred Water Layer (UWL) resistance, PAMPA and MDCK-MDR1 P-gp efflux ratios, GI/plasma proteolysis kinetics, and a 7-compartment ACAT-style oral bioavailability ODE solver.
5. **PPI Hot-Spot Docking & 4-Objective NSGA-II Evolutionary Design** (`ppi_design.py`): 3D flat/shallow PPI target surfaces (`kras_sos1`, `mdm2_p53`, `pcsk9_ldlr`), SE(3) Fibonacci orientation search + bounded L-BFGS-B pose refinement, macrocyclization pre-organization entropy gains, and pure-NumPy 4-objective NSGA-II optimization over affinity, permeability, gut stability, and SPPS manufacturability.
6. **Continuous-Flow SPPS PDE, High-Dilution Macrocyclization & Prep RP-HPLC** (`flow_spps.py`) + **ESI-LC-MS Isotopic Deconvolution** (`ms_analytics.py`): 1D packed-bed advection-dispersion-reaction PDE for Fmoc deprotection and inline UV-301 PAT aggregation diagnostics, Thiele-modulus bead diffusion effectiveness, oxazolone epimerization, Ergun swelling pressure drop, high-dilution cyclization vs dimerization ODEs, competitive Langmuir preparative C18 RP-HPLC heart-cutting, and exact polynomial isotopic convolution + NNLS LC-MS impurity deconvolution.
7. **IEC 61131-3 PLC Compiler, Ladder Logic Evaluator, 512-State Formal Safety Verifier & ISA-88 Twin** (`plc_control.py`): Full Structured Text (ST) lexer, recursive-descent parser, AST runtime with `TON`/`TOF`/`CTU`/`R_TRIG`/anti-windup `PID` blocks, hardware-equivalent Ladder Logic (`LD`) evaluator, exhaustive 512-state truth-table formal safety proof (`ST == LD`), and closed-loop ISA-88 batch recovery simulation.
8. **PAT Multivariate PCA SPC, FDA 21 CFR Part 11 Merkle EBR, DSCSA & Arrhenius Stability** (`pat_gmp.py`): Hotelling's $T^2$ and SPE ($Q$-residual) control charts, SHA-256 hash-chained & binary Merkle-tree immutable Electronic Batch Records with tamper verification, GS1 GTIN-14 / SGTIN check-digit serialization, and Haynes Mean Kinetic Temperature (MKT) / ICH Q1A shelf-life modeling.
9. **TRF Parameter Calibration, Morris/Sobol Global UQ, Pure 7-bit ASCII Visualizers & CLI** (`calibration_uq.py`, `pipeline.py`, `ascii_viz.py`, `cli.py`): Bounded Trust-Region Reflective calibration with Fisher Information Matrix 95% confidence intervals, Morris screening, Jansen-Saltelli Sobol $(S_1, S_T)$ sensitivity indices, 8-point physical/safety invariant audit, 7 terminal ASCII visualizers, and an 8-subcommand CLI.

---

## System Architecture

### End-to-End Discovery-to-GMP Subsystem Pipeline

```mermaid
flowchart TD
    A["chemistry.py<br/>34 Residues, 6 Topologies,<br/>Stoichiometry & bRo5"] --> B["kinematics.py<br/>NeRF 3D Builder &<br/>6-DOF LM KIC Loop Closure"]
    B --> C["conformer_md.py<br/>Soft-Core LJ, IMHB, SASA &<br/>Water/Membrane PT-REMC"]
    C --> D["permeability.py<br/>ISD Bilayer Profile, P-gp Efflux,<br/>Proteolysis & 7-Cpt Oral PK"]
    B --> E["ppi_design.py<br/>SE(3) + L-BFGS-B PPI Docking &<br/>4-Obj NSGA-II Optimizer"]
    A --> F["flow_spps.py<br/>Flow-SPPS PDE, Ergun, Thiele,<br/>Dilution Loop & Prep RP-HPLC"]
    A --> G["ms_analytics.py<br/>Polynomial Isotopic Envelopes &<br/>NNLS ESI-LC-MS Deconvolution"]
    F --> H["plc_control.py<br/>IEC 61131-3 ST/LD Compiler,<br/>512-State Proof & ISA-88 Twin"]
    F --> I["pat_gmp.py<br/>PAT PCA T2/Q SPC, 21 CFR 11<br/>Merkle EBR, DSCSA & ICH Q1A"]
    H --> I
    D --> J["calibration_uq.py<br/>TRF+FIM Calibration, Morris &<br/>Jansen-Saltelli Sobol UQ"]
    F --> J
    E --> K["pipeline.py & cli.py<br/>8-Subcommand CLI &<br/>7-Bit ASCII Visualizers"]
    I --> K
    J --> K
```

### ISA-88 Procedural Batch & PLC Interlock State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> STARTING: Batch Start Command
    STARTING --> RUNNING: Pre-Check & 512-State Audit Pass
    RUNNING --> HOLDING: PLC Safety Trip (Over-P / Over-T / Vapor)
    HOLDING --> HELD: Pumps Halted, Bypass Relief Open, Heater 0%
    HELD --> RESTARTING: Process Safe & Pressure < 0.75 P_max
    RESTARTING --> RUNNING: Resume Active Phase
    RUNNING --> COMPLETING: Final Prep-HPLC Cut Complete
    COMPLETING --> COMPLETE: 21 CFR 11 Merkle EBR Signed
    RUNNING --> ABORTING: E_STOP Asserted
    ABORTING --> ABORTED: Hardware Lockout & Emergency Vent Purge
    COMPLETE --> [*]
    ABORTED --> [*]
```

---

## Mathematical & Biophysical Formulations

### 1. Exact Stoichiometry & Henderson-Hasselbalch Microstate Speciation

For a peptide sequence $(r_1, \dots, r_N)$ with anhydrous monomer elemental vectors $\mathbf{n}_i \in \mathbb{Z}_{\ge 0}^5$ over $\{\mathrm{C}, \mathrm{H}, \mathrm{N}, \mathrm{O}, \mathrm{S}\}$, the linear precursor vector $\mathbf{n}_{\text{lin}}$ and cyclized product vector $\mathbf{n}_{\text{prod}}$ obey exact elemental conservation:

$$\mathbf{n}_{\text{lin}} = \mathbf{n}_{\text{prod}} + \mathbf{n}_{\text{leaving}}, \qquad \mathbf{n}_{\text{leaving}} = \begin{cases} \mathrm{H}_2\mathrm{O} & \text{Head-to-Tail or Lariat lactamization} \\ \mathrm{H}_2 & \text{Disulfide / Thioether oxidation} \\ \mathrm{C}_2\mathrm{H}_4 & \text{Grubbs RCM hydrocarbon stapling} \end{cases}$$

Net formal charge $q(\mathrm{pH})$ sums over active (unconsumed) ionizable termini and side chains, with exact isoelectric point $\mathrm{p}I$ solved via Brent bracketing ($q(\mathrm{p}I) = 0$):

$$q(\mathrm{pH}) = \sum_{b \in \mathcal{B}} \frac{1}{1 + 10^{\mathrm{pH} - \mathrm{p}K_{a,b}}} - \sum_{a \in \mathcal{A}} \frac{1}{1 + 10^{\mathrm{p}K_{a,a} - \mathrm{pH}}}$$

### 2. Holonomic 6-DOF Kinematic Loop Closure (KIC)

Given backbone torsions $\boldsymbol{\theta} = (\boldsymbol{\phi}, \boldsymbol{\psi}) \in [-\pi, \pi)^{2N}$ and fixed amide torsions $\boldsymbol{\omega} \in \{0, \pi\}^N$ (capturing cis/trans N-methyl and proline peptide bonds), the Natural Extension Reference Frame (NeRF) propagates Cartesian coordinates across Engh & Huber canonical geometry ($b_{\text{N}-\text{C}_\alpha}=1.458\,\text{\AA}$, $b_{\text{C}_\alpha-\text{C}}=1.525\,\text{\AA}$, $b_{\text{C}-\text{N}}=1.329\,\text{\AA}$). Head-to-tail ring closure enforces the 9-component holonomic anchor residual:

$$\mathbf{c}(\boldsymbol{\theta}) = \begin{bmatrix} \mathbf{r}_{N,\text{next}}(\boldsymbol{\theta}) - \mathbf{r}_{N,0} \\ \mathbf{r}_{C_\alpha,\text{next}}(\boldsymbol{\theta}) - \mathbf{r}_{C_\alpha,0} \\ \mathbf{r}_{C,\text{next}}(\boldsymbol{\theta}) - \mathbf{r}_{C,0} \end{bmatrix} = \mathbf{0}$$

Solved on the free torsion subspace (locking pyrrolidine $\phi_{\text{Pro/DPro}} \approx \mp 63^\circ$) via damped Levenberg-Marquardt updates with diagonal trust-region scaling:

$$\left(\mathbf{J}^T \mathbf{J} + \lambda\,\operatorname{diag}(\mathbf{J}^T \mathbf{J})\right) \Delta\boldsymbol{\theta} = -\mathbf{J}^T \mathbf{c}(\boldsymbol{\theta})$$

### 3. Chameleonic Implicit-Dielectric Force Field & Parallel-Tempering Sampling

Total conformational energy in a medium of relative permittivity $\varepsilon_r$ decomposes as:

$$E(\boldsymbol{\theta}; \varepsilon_r) = E_{\text{Rama}}(\boldsymbol{\phi}, \boldsymbol{\psi}) + E_{\text{LJ,sc}}(\mathbf{R}) + E_{\text{IMHB}}(\mathbf{R}; \varepsilon_r) + E_{\text{elec}}(\mathbf{R}; \varepsilon_r) + \Delta G_{\text{solv}}(\mathbf{R}; \varepsilon_r)$$

- **Soft-Core Lennard-Jones 12-6 & Exact Analytical Gradient** ($u_{ij} = r_{ij}^2 / \sigma_{ij}^2 + \alpha$):
  $$V_{\text{LJ}}(r_{ij}) = 4\epsilon \left(u_{ij}^{-6} - u_{ij}^{-3}\right), \qquad \nabla_{\mathbf{r}_i} V_{\text{LJ}} = \sum_{j \ne i} \frac{8\epsilon}{\sigma_{ij}^2}\left(-6 u_{ij}^{-7} + 3 u_{ij}^{-4}\right)(\mathbf{r}_i - \mathbf{r}_j)$$
- **Dielectric-Modulated Orientation-Dependent IMHB Potential**:
  $$E_{\text{IMHB}}(\varepsilon_r) = -\sum_{|i-j|\ge 2} D_{\text{HB}}(\varepsilon_r)\,\exp\!\left(-\left(\frac{r_{H_i O_j} - r_0}{\sigma_r}\right)^2\right) \cos^2\!\theta_{N_i-H_i\cdots O_j}$$
- **Shrake-Rupley Fibonacci SASA Continuum Solvation**:
  $$\Delta G_{\text{solv}}(\varepsilon_r) = \sigma_{\text{polar}}(\varepsilon_r)\,\mathrm{PSA}_{\text{3D}} + \sigma_{\text{apolar}}(\varepsilon_r)\,\mathrm{APSA}_{\text{3D}}$$
- **Parallel-Tempering Replica-Exchange Swap Criterion** between adjacent inverse temperatures $\beta_m, \beta_{m+1}$:
  $$P_{\text{swap}}(m \leftrightarrow m+1) = \min\!\left(1,\; \exp\!\left[(\beta_m - \beta_{m+1})(E_m - E_{m+1})\right]\right)$$

### 4. Inhomogeneous Solubility-Diffusion (ISD) Bilayer Permeability & Oral PK

Across a continuous symmetric phospholipid bilayer $z \in [-24, +24]\,\text{\AA}$ with dielectric profile $\varepsilon(z) = \varepsilon_{\text{mem}} + \frac{1}{2}(\varepsilon_{\text{water}} - \varepsilon_{\text{mem}})\left[1 + \tanh\!\left(\frac{|z| - z_h}{w}\right)\right]$, the Boltzmann-coupled conformational transfer free energy is:

$$\Delta G_{\text{transfer}}(z) = -\frac{1}{\beta}\ln\!\left(\sum_{k \in \mathcal{E}} w_k^{\text{water}} \exp\!\left[-\beta\,\kappa\left(E_k(\varepsilon(z)) - E_k(\varepsilon_{\text{water}})\right)\right]\right) + \Delta G_{\text{Born}}(q, \varepsilon(z)) + \Delta G_{\text{iface}}(z)$$

Intrinsic passive permeability $P_{\text{eff}}$ and PAMPA apparent permeability $P_{\text{app}}$ follow the ISD integral and series Unstirred Water Layer (UWL) resistance:

$$\frac{1}{P_{\text{eff}}} = \int_{-L/2}^{+L/2} \frac{\exp\!\left(\beta\,\Delta G_{\text{transfer}}(z)\right)}{D(z)}\,dz, \qquad \frac{1}{P_{\text{app}}} = \frac{1}{P_{\text{eff}}} + \frac{1}{P_{\text{UWL}}}, \qquad \mathrm{ER} = \frac{P_{B\to A}}{P_{A\to B}}$$

Oral bioavailability $F_{\text{oral}} = F_a \cdot F_g \cdot F_h$ is integrated via a 7-compartment ACAT-like gastrointestinal and systemic PK ODE system enforcing exact total dose mass conservation $\sum_{c=0}^{8} A_c(t) = D_0$.

### 5. Flow-SPPS Advection-Dispersion-Reaction PDE, High-Dilution Cyclization & Prep RP-HPLC

- **Inline Fmoc Deprotection PDE** (solved implicitly via pre-factorized time-invariant operator):
  $$\frac{\partial \theta_F}{\partial t} = -k_{\text{dep}}(T, \mathcal{A})\,\theta_F, \qquad \varepsilon \frac{\partial C_{\text{DBF}}}{\partial t} + u \frac{\partial C_{\text{DBF}}}{\partial x} = \varepsilon D_{\text{ax}} \frac{\partial^2 C_{\text{DBF}}}{\partial x^2} + q_{\text{site}}\,k_{\text{dep}}\,\theta_F$$
- **Spherical Resin Bead Thiele Modulus Effectiveness & Ergun Pressure Drop**:
  $$\eta(\phi) = \frac{3}{\phi}\left(\frac{1}{\tanh\phi} - \frac{1}{\phi}\right), \quad \phi = R_{\text{bead}}\sqrt{\frac{k_{\text{int}}}{D_{\text{eff}}}}, \qquad \frac{\Delta P}{L} = \frac{150\,\mu u(1-\varepsilon)^2}{\varepsilon^3 d_p^2} + \frac{1.75\,\rho u^2(1-\varepsilon)}{\varepsilon^3 d_p}$$
- **High-Dilution Pseudo-Dilution Macrocyclization Loop** ($r_{\text{feed}}$ metered into volume $V$):
  $$\frac{d[L]}{dt} = r_{\text{feed}}(t) - k_{\text{cyc}}[L] - 2k_{\text{dim}}[L]^2, \qquad \frac{d[C]}{dt} = k_{\text{cyc}}[L], \qquad \frac{d[D]}{dt} = k_{\text{dim}}[L]^2$$
- **PAT Multivariate PCA SPC & Haynes Mean Kinetic Temperature (MKT)**:
  $$T^2 = \mathbf{z}^T \mathbf{P}\boldsymbol{\Lambda}^{-1}\mathbf{P}^T \mathbf{z}, \qquad Q = \|\mathbf{z} - \mathbf{P}\mathbf{P}^T\mathbf{z}\|_2^2, \qquad T_{\text{MKT}} = \frac{E_a / R}{-\ln\!\left(\frac{1}{n}\sum_{i=1}^n e^{-E_a / (R T_i)}\right)} - 273.15$$

---

## Subsystem & Module Reference

| Module (`src/cyclomera/`) | Lines | Key Classes & Functions | Primary Scientific / Engineering Role |
|---|---:|---|---|
| `chemistry.py` | 869 | `ResidueSpec`, `MacrocycleSpec`, `compute_stoichiometry_audit`, `compute_isoelectric_point`, `compute_bro5_descriptors` | 34-residue library, 6 cyclization topologies, exact atom conservation, pH speciation, bRo5 oral scoring |
| `kinematics.py` | 756 | `BackboneCoordinates`, `ClosedConformation`, `place_atom_nerf`, `close_macrocycle_loop`, `kabsch_rmsd`, `cluster_conformers` | Exact 3D NeRF coordinate geometry, damped LM 6-DOF KIC loop closure, Ramachandran basins, RMSD clustering |
| `conformer_md.py` | 658 | `SasaBreakdown`, `EnergyBreakdown`, `softcore_lj_energy_and_gradient`, `compute_shrake_rupley_sasa`, `run_chameleonic_replica_exchange` | Analytical-gradient soft-core LJ, IMHB networks, Fibonacci SASA, water vs membrane PT-REMC sampling |
| `permeability.py` | 479 | `BilayerProfileConfig`, `BilayerPermeabilityResult`, `compute_isd_permeability`, `compute_proteolytic_stability`, `simulate_oral_pk` | Vectorized Boltzmann ISD bilayer integral, UWL/P-gp efflux, enzymatic cleavage kinetics, 7-cpt oral PK ODE |
| `ppi_design.py` | 680 | `PpiTargetSurface`, `DockingPoseResult`, `dock_macrocycle_to_ppi`, `run_nsga2_macrocycle_design` | KRAS/MDM2/PCSK9 3D hot-spot surfaces, SE(3)+L-BFGS-B docking, pre-organization entropy, 4-obj NSGA-II |
| `flow_spps.py` | 716 | `FlowSppsConfig`, `solve_deprotection_uv301_pde`, `simulate_macrocyclization_dilution_loop`, `simulate_prep_rphplc_purification`, `simulate_flow_spps_campaign` | Advection-dispersion-reaction Fmoc PDE, Ergun/Thiele coupling, dilution cyclization, Langmuir prep RP-HPLC |
| `ms_analytics.py` | 234 | `IsotopicEnvelope`, `compute_isotopic_envelope`, `enumerate_spps_impurity_formulas`, `deconvolve_crude_lcms_spectrum` | Exact polynomial isotopic fine-structure convolution and NNLS multi-charge ESI-LC-MS impurity quantification |
| `plc_control.py` | 1021 | `StParser`, `PlcRuntime`, `LadderRung`, `AntiWindupPid`, `verify_plc_safety_interlocks`, `run_closed_loop_plc_twin` | IEC 61131-3 ST compiler & OB1 runtime, LD evaluator, 512-state formal interlock verifier, ISA-88 twin |
| `pat_gmp.py` | 556 | `PatPcaModel`, `ElectronicBatchRecord`, `evaluate_pat_spc`, `generate_dscsa_sgtin`, `evaluate_arrhenius_stability`, `execute_gmp_batch_release` | SVD-PCA $T^2$/$Q$ SPC, 21 CFR Part 11 SHA-256 Merkle EBR, GS1 GTIN-14 serialization, ICH Q1A MKT stability |
| `calibration_uq.py` | 491 | `CalibrationResult`, `GlobalUqResult`, `run_synthetic_calibration`, `run_global_sensitivity_uq`, `run_system_invariant_audit` | Bounded TRF nonlinear least-squares + FIM 95% CIs, Morris screening, Jansen-Saltelli Sobol UQ, 8-point audit |
| `pipeline.py` | 181 | `IntegratedCampaignResult`, `run_end_to_end_campaign`, `campaign_to_dict` | Unified discovery-to-GMP digital twin orchestrator and structured JSON telemetry export |
| `ascii_viz.py` | 261 | 7 pure 7-bit ASCII visualizers + `assert_pure_ascii` | Ring topology, Ramachandran, $\Delta G(z)$, Pareto front, RP-HPLC chromatogram, Ladder Logic, Sobol tornado |
| `cli.py` | 312 | `build_parser`, `main` (`design`, `screen`, `synthesize`, `plc-audit`, `gmp-release`, `calibrate`, `uq`, `demo`) | Complete 8-subcommand headless terminal interface |

---

## Installation & Quick Start

Requires Python 3.11+ with only `numpy` and `scipy` as runtime dependencies:

```bash
git clone https://github.com/ZengLLQ/cyclomera.git
cd cyclomera
pip install -e ".[dev]"
```

### CLI Operational Reference (8 Subcommands)

```bash
# 1. Macrocycle chemistry, KIC loop closure, water/membrane PT-REMC & oral PK
cyclomera design --preset cyclosporine_like --steps 16 --dose-mg 50 --seed 42

# 2. 4-Objective NSGA-II evolutionary macrocycle design against PPI targets
cyclomera screen --target kras_sos1 --ring-length 9 --pop-size 16 --generations 8 --seed 42

# 3. Continuous-flow SPPS PDE, high-dilution cyclization & preparative RP-HPLC
cyclomera synthesize --preset kras_stapled --temp-c 75 --solvent NBP

# 4. IEC 61131-3 ST/LD PLC compiler, 512-state safety proof & closed-loop ISA-88 twin
cyclomera plc-audit --steps 80 --temp-c 75

# 5. PAT PCA SPC, 21 CFR Part 11 Merkle EBR, DSCSA GTIN-14 & ICH Q1A stability release
cyclomera gmp-release --preset pcsk9_lariat --batch-id CYC-2026-001

# 6. Bounded TRF parameter calibration with Fisher Information Matrix 95% CIs
cyclomera calibrate --seed 42

# 7. Morris elementary effects & Jansen-Saltelli Sobol global sensitivity UQ
cyclomera uq --preset cyclosporine_like --samples 24 --seed 42

# 8. Integrated end-to-end discovery-to-GMP digital twin demo with JSON report export
cyclomera demo --preset kras_stapled --target kras_sos1 --json-out campaign.json
```

### Python SDK Walkthrough

```python
from cyclomera import (
    FlowSppsConfig,
    build_preset_macrocycle,
    compute_isd_permeability,
    compute_proteolytic_stability,
    run_chameleonic_replica_exchange,
    run_end_to_end_campaign,
    simulate_flow_spps_campaign,
    simulate_oral_pk,
    verify_plc_safety_interlocks,
)

# 1. Biophysical chameleonicity & oral PK of a neutral N-methylated undecapeptide
mol = build_preset_macrocycle("cyclosporine_like")
ens = run_chameleonic_replica_exchange(mol, n_replicas=4, n_steps=16, seed=42)
perm = compute_isd_permeability(mol, ens)
prot = compute_proteolytic_stability(mol)
pk = simulate_oral_pk(mol, perm, prot, dose_mg=50.0)
print(f"DeltaPSA={ens.delta_psa_chameleonic_a2:+.1f} A^2, logPe={perm.log10_p_eff:.2f}, F_oral={pk.f_oral_percent:.2f}%")

# 2. Continuous-flow SPPS in green NBP solvent + 512-state PLC formal safety audit
camp = simulate_flow_spps_campaign(mol, cfg=FlowSppsConfig(reactor_temp_c=75.0, solvent="NBP"))
audit = verify_plc_safety_interlocks()
print(f"Isolated API={camp.isolated_pure_api_mg:.1f} mg, Purity={100*camp.prep_hplc.purified_purity_frac:.2f}%, PLC={audit.all_invariants_passed}")

# 3. Full integrated campaign
report = run_end_to_end_campaign(preset="kras_stapled", target_id="kras_sos1", seed=42)
assert report.gmp_release.lot_release_approved
```

---

## Quantitative Benchmarks & Conservation-Law Verification

### Measured Comparative Biophysics (Example 1)

| Preset Scaffold | Topology | MW (Da) | $\langle\mathrm{PSA}\rangle_{\text{water}}$ ($\text{\AA}^2$) | $\langle\mathrm{PSA}\rangle_{\text{mem}}$ ($\text{\AA}^2$) | $\log_{10} P_{\text{eff}}$ | Gut $t_{1/2}$ (h) | Oral $F_{\text{oral}}$ (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `CyclosporineLike-11` | Head-to-Tail (6 $N$-Me, 1 D-aa) | 1118.5 | 190.9 | 177.2 | -3.63 | 26.92 | **16.26%** |
| `KRAS-Stapled-10` | Head-to-Tail + RCM Staple | 1283.7 | 160.3 | 132.7 | -2.83 | 32.42 | **11.98%** |
| `LinearControl-10` | Linear Unmethylated Control | 1062.3 | 700.5 | 518.5 | -10.70 | 0.09 | **0.00%** |

### Measured Physical, Numerical & Safety Conservation Audit

| Invariant Check | Measured Error / Metric | Tolerance | Status |
|---|---:|---:|:---:|
| `STOICHIOMETRY_ATOM_BALANCE` | Exact (`1135.7944 -> 1117.7839 Da`) | `0` atoms | PASS |
| `KIC_LOOP_CLOSURE_ACCURACY` | `0.000000 A` RMSD / `0.000000 A` C-N err | `< 1.0e-2 A` | PASS |
| `ANALYTICAL_LJ_GRADIENT_PARITY` | `4.838e-09 kcal/(mol*A)` vs central FD | `< 1.0e-6` | PASS |
| `ORAL_PK_ODE_MASS_CONSERVATION` | `2.842e-16` max relative dose drift | `< 1.0e-4` | PASS |
| `FLOW_SPPS_DBF_PDE_CONSERVATION` | `6.397e-06` eluted + pore vs cleaved Fmoc | `< 2.0e-2` | PASS |
| `CYCLIZATION_MONOMER_CONSERVATION` | `0.000e+00` $[L]+[C]+2[D]$ balance | `< 1.0e-3` | PASS |
| `PREP_HPLC_CHROMATOGRAPHY_CONSERVATION` | `1.228e-16` total peak-area conservation | `< 1.0e-3` | PASS |
| `PLC_512_STATE_SAFETY_INTERLOCKS` | `512 / 512` fault/override states, `ST == LD` | `0` violations | PASS |
| `ESI_LCMS_NNLS_DECONVOLUTION` | Cosine `0.99860`, $L_1$ error `0.0103` | `> 0.995` | PASS |

### Sample Pure 7-Bit ASCII Terminal Output

```text
BILAYER TRANSFER FREE ENERGY DeltaG(z) [kcal/mol]  Barrier=5.47 kcal/mol  logPe=-3.63
   5.5 |                     ***************                    |
   4.9 |                  ***               **                  |
   4.3 |                 *                    *                 |
   3.7 |                                       *                |
   3.1 |               **                       *               |
   2.5 |                                         *              |
   1.9 |              *                                         |
   1.4 |             *                            *             |
   0.8 |            *                              **           |
   0.2 |*****-----**---------------------------------**----*****|
  -0.4 |     *****                                     ****     |
  -1.0 |                                                        |
       +--------------------------------------------------------+
       -24A (Water)    -15A (Head)    0A (Core)    +15A (Head)    +24A

PREP RP-HPLC CHROMATOGRAM  Purity=98.04%  Recovery=96.6%  Cut=[17.1,19.5] min
  |                                                          |
  |                                  ##                      |
  |                                  ##                      |
  |                                  ##                      |
  |                                 ####                     |
  |                               ::####:                    |
  +----------------------------------------------------------+
                                   [====]                      (Heart-Cut)
  0.0 min  (#=Target Macrocycle, :=Deletion/Epimer)  30.0 min

IEC 61131-3 LADDER LOGIC SAFETY INTERLOCK STATE (Power Rails |...|)
  [R1_PUMP_PERMISSIVE]
  |--[/E_STOP=1]--[/OVER_PRESSURE=1]--[/VAPOR_HAZARD=1]--[ REQ_PUMP=0]--( ) LD_PUMP_PERMIT--|
  [R2_RELIEF_BYPASS]
  |--[ E_STOP=0]--( ) LD_RELIEF_OPEN--|
  |+-[ OVER_PRESSURE=0]--+
```

---

## Standalone Runnable Examples & Verification

```bash
python examples/run_chameleonic_permeability.py
python examples/run_ppi_nsga2_design.py
python examples/run_flow_spps_and_plc_twin.py
python examples/run_gmp_pat_and_sobol_uq.py

# Quality gates
python -m compileall -q src
flake8 src tests examples --max-line-length=120 --extend-ignore=E203,W503
mypy src
pytest -v
```

---

## Architectural Trade-Offs, Scope & Known Limitations

- **Implicit Continuum vs Explicit Atomistic Bilayer MD**: The chameleonic conformational engine uses an implicit Born-scaled dielectric gradient and Fibonacci-sphere Shrake-Rupley SASA rather than explicit POPC lipid + TIP3P water atomistic MD. This enables deterministic multi-replica sampling and closed-loop NSGA-II / Sobol UQ within seconds on standard CPUs while preserving the qualitative physics of intramolecular H-bond shielding, but omits explicit water-bridge lifetimes and headgroup lipid-flipping kinetics.
- **United-Atom Side-Chain Representation**: Backbone heavy atoms, carbonyl oxygens, amide hydrogens, and $N$-methyl carbons are modeled explicitly in 3D, whereas side chains use chiral united-atom centroids positioned along the tetrahedral $\mathrm{C}_\alpha\text{-}\mathrm{C}_\beta$ vector. Detailed rotamer-resolved $\chi_1/\chi_2$ packing inside deep crystallographic sub-pockets requires downstream all-atom refinement.
- **Pure-NumPy / SciPy Cross-Platform Portability**: Avoids mandatory native C/C++/CUDA extensions (RDKit, OpenMM, PyTorch) so installation and 6/6 CI verification run cleanly across Linux, macOS, and Windows without fragile binary wheel dependencies.
- **Regulatory & Process Safety Disclaimer**: The IEC 61131-3 ST/LD compiler, 512-state safety verifier, ISA-88 twin, PAT PCA SPC monitor, and 21 CFR Part 11 Merkle EBR are **educational and computational simulation models** for algorithmic prototyping and digital-twin research. They are **not** certified under IEC 61508 (SIL), GAMP 5 validated for commercial GMP batch release, or intended to replace licensed process-hazard analysis (HAZOP) or clinical toxicology testing.

---

## License

Released under the [MIT License](LICENSE).
