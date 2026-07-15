# Goal specification: four 2D neural inverse problems for neutron transport

## Goal to set

Complete the project described in this file. Produce a self-contained, compiled LaTeX manuscript presenting four two-dimensional inverse-problem experiments: the existing toy inverse-geometry problem, a neutron-diffusion inverse-source problem, a time-dependent neutron-transport inverse-source problem, and a neutron criticality inverse problem. In every experiment, train neural representations of the unknown state and appropriate inverse quantities against physics and synthetic observations, recover a physically reasonable manufactured target, quantify convergence, and present a consistent set of publication-quality figures. Use analytical manufactured solutions only where they remain physically appropriate; otherwise generate synthetic truth with an independent, sufficiently accurate forward solver. Continue autonomously through implementation, computation, verification, figure generation, and compilation, using local CPU resources or Modal compute as appropriate, until the manuscript and all supporting results are complete and reproducible.

## 1. Required final deliverables

The completed project must include:

1. A single master `.tex` manuscript covering all four inverse problems.
2. A successfully compiled PDF of that manuscript.
3. All publication-quality figures referenced by the manuscript, stored under project-relative paths.
4. Reproducible source code for:
   - generating analytical or numerical reference solutions;
   - generating synthetic observations;
   - training each inverse neural model;
   - calculating reported metrics;
   - regenerating every figure and table.
5. Saved numerical outputs or compact checkpoints sufficient to verify the reported results without rerunning every expensive job.
6. A short reproducibility document containing exact local and Modal commands, software dependencies, random seeds, precision choices, and expected runtimes.
7. A clean project layout with no absolute paths tied to the old Claude environment and no missing TeX assets.

The main manuscript should be understandable without reading the source code or the original notes.

## 2. Scientific scope and common principles

### 2.1 Common setting

All four experiments must use a two-dimensional spatial domain. The toy experiment may retain its unknown star-shaped outer boundary. In the three nuclear experiments, use a known outer reactor/source domain and recover an unknown internal source or fissile region where appropriate.

Use a consistent notation across the manuscript:

- `\Omega` for the outer spatial domain;
- `D` for an unknown internal source or fissile region;
- `u`, `\phi`, or `\psi` for diffusion fields, scalar fluxes, or angular fluxes;
- `D^\star`, `u^\star`, `\psi^\star`, and similar notation for ground truth;
- hats or explicit neural-network subscripts for reconstructed quantities.

For transport in a planar domain, use directions on `S^1`. Encode a direction angle through `(\cos\alpha,\sin\alpha)` rather than feeding a discontinuous raw angle to a network.

### 2.2 Manufactured inverse benchmarks

Use two kinds of benchmarks, and distinguish them accurately in the manuscript:

1. **Analytical manufactured solutions:** choose an exact state and derive the associated forcing or data, but only when the result remains physically meaningful.
2. **Manufactured inverse experiments:** choose a physically reasonable true geometry, source, material coefficients, and physical parameters; solve the corresponding forward problem with an independent trusted numerical method; and use its output as synthetic observations and reference truth.

Do not manufacture a smooth analytic state if doing so produces negative sources, negative cross-sections, an artificial forcing in an eigenproblem, or a target incompatible with the intended physical model. Do not describe a numerically generated reference state as an exact analytical solution.

The forward reference calculation and inverse PINN must not be the same discretisation or the same trained network. Use a sufficiently refined independent forward solver and document a convergence check for its reference solution.

### 2.3 Identifiability

Each case-study section must state:

- what is known;
- what is unknown;
- what is observed;
- why the chosen restricted inverse problem is identifiable or at least meaningfully constrained;
- which more general recovery claims would be non-identifiable.

Do not claim to recover both an arbitrary support `D` and an arbitrary unrestricted density inside it from a single insufficient boundary observation. Begin with low-dimensional, physically interpretable inverse quantities such as a star-shaped region and a positive scalar intensity. Only introduce a neural source or cross-section field if the observation model and regularisation support it.

The numerical experiments demonstrate recovery for the stated parameterisation; they must not be presented as a proof of uniqueness.

### 2.4 Neural inverse methodology

Represent each unknown physical state with a neural network and differentiate its PDE residual by automatic differentiation. Use differentiable representations for inverse geometry and physical parameters.

The initial preferred geometry representation is a low-order radial Fourier series, because it gives a smooth prior, stable shape gradients, interpretable coefficient diagnostics, and direct comparison with the toy problem. A differentiable softened indicator may be used for an internal region. If a neural implicit level set is introduced, add appropriate regularisation and demonstrate that it is needed; do not use one merely for novelty.

Enforce relevant physical constraints, including:

- positive radius and non-self-intersecting trial regions;
- positive source strengths and material coefficients;
- nonnegative flux where practical;
- vacuum/incoming boundary conditions;
- eigenfunction normalisation in criticality;
- suitable smoothness, perimeter, or spectral regularisation for geometry.

Use loss scaling or adaptive/diagnosed weighting so that the PDE, boundary, observation, normalisation, and geometry terms are all meaningfully optimised. Record the individual losses, not only their weighted sum.

### 2.5 Target audience and expository level

Write the manuscript principally for Professor Andreas Kyprianou and Dr Emma Horton at the University of Warwick. Treat the readers as leading experts in probability, branching and Markov processes, Feynman--Kac representations, Monte Carlo methods, and stochastic radiation transport, but as relative beginners in modern machine learning.

The exposition must therefore be deliberately asymmetric:

- Probability, stochastic-process, semigroup, transport, and measure-theoretic concepts may be used at a research-mathematics level without elementary digressions.
- Do not assume familiarity with neural-network terminology, automatic differentiation, PINNs, optimisers, batching, learning rates, epochs, architecture choices, or common ML diagnostics.
- Introduce each ML object mathematically before using implementation vocabulary. For example, define a feed-forward network as a finite-dimensional parametrised composition of affine maps and scalar nonlinearities; describe its weights and biases as the coordinates of the parameter vector.
- Present a PINN as a mesh-free nonlinear trial family used in a regularised PDE-constrained least-squares or collocation problem. Define the population residual functionals first and their finite Monte Carlo/quadrature approximations second.
- Explain automatic differentiation as systematic evaluation of derivatives of the finite computational composition by repeated application of the chain rule. Distinguish it clearly from finite differences and from symbolic differentiation.
- Explain gradient descent and Adam in mathematical optimisation language. State what objective is being differentiated, what a learning rate does, how stochastic/minibatch estimates enter, and why Adam rescales coordinates using running first- and second-moment estimates. Do not treat the optimiser as an unexplained black box.
- Define practical terms such as iteration, batch, collocation point, resampling, training history, validation grid, parameter initialisation, and stopping criterion on first use.
- Motivate activation functions through differentiability and approximation properties relevant to the differential operator. Explain architecture and hyperparameter choices rather than merely listing them.
- Relate Monte Carlo collocation, empirical loss estimates, and noisy observations to familiar probabilistic concepts where this makes the method clearer.
- Discuss non-convexity, parameter non-identifiability, loss balancing, optimisation plateaux, and sensitivity to initialisation in precise mathematical terms. Do not use phrases such as "the network discovers the physics" unless replaced by a defensible statement about minimising a stated residual and data functional.
- Prefer displayed definitions, operator notation, compact derivations, and mathematically explicit algorithm boxes over software-oriented pseudocode. Implementation details still needed for reproducibility should be placed in tables, captions, or a dedicated numerical-details subsection.

The manuscript should not dilute the probabilistic or transport discussion to teach elementary material the intended readers already know. Conversely, it must contain enough ML explanation that a probability expert can reconstruct exactly what finite-dimensional optimisation problem was solved and how the reported neural approximation was obtained.

## 3. Experiment I: toy elliptic inverse geometry

### 3.1 Model

Repair and reproduce the experiment in `source_material/inverse_pinn_note.tex`
and `source_material/pinn_inverse_domain.py`:

- recover an unknown star-shaped outer domain and elliptic field jointly;
- retain the analytical quadratic manufactured field unless validation reveals an error;
- use overdetermined Cauchy boundary observations to resolve the geometry non-identifiability of Dirichlet data alone;
- initialise the geometry from a circle and use more Fourier modes in the inverse model than are active in the truth.

### 3.2 Required checks

- Remove `/home/claude` output paths and use project-relative output directories.
- Reconcile the documented and actual iteration counts and all other configuration discrepancies.
- Verify the PDE sign convention, normal direction, boundary flux, field-error definition, and geometry-error definition.
- Rerun from a fixed seed and perform a small multi-seed check to ensure that the published result is not a one-off favourable run.

### 3.3 Required results and figures

- Boundary evolution snapshots from the initial circle to the recovered boundary.
- Exact field, learned field, and pointwise error on a common colour scale where appropriate.
- Total and component losses on a logarithmic scale.
- Fourier-coefficient convergence or final recovered-versus-true coefficient plot.
- Final boundary error, field error, boundary-data error, and runtime.

## 4. Experiment II: diffusion inverse source

### 4.1 Model

Resolve the ambiguity in Section 2 of `source_material/Inverse_problems.pdf` by
treating this section explicitly as an external-source inverse problem. Use a
model of the form

```text
-div(m grad u) + Sigma_a u = s0 1_D     in Omega,
```

or a smoothly interfaced equivalent suitable for differentiable optimisation.

Use known positive diffusion and absorption coefficients. Recover:

- the diffusion field `u`;
- a physically plausible internal source region `D`;
- an unknown positive source intensity `s0`.

Do not simultaneously recover an arbitrary source-density network in the first definitive experiment. A secondary ablation may investigate a restricted positive spatial density if time and identifiability permit.

### 4.2 Truth and observations

Prefer an exact physical radial benchmark when possible: for example, a circular source in a circular absorbing medium with a vacuum-like boundary condition, for which the piecewise radial solution can be expressed using modified Bessel functions and matched by continuity of flux and current.

Add a non-circular star-shaped or elliptical internal source experiment if needed for a visually meaningful geometry recovery. For that case, generate truth with an independent refined finite-element or finite-difference forward solve.

Use physically defensible known boundary conditions and leakage/current observations. Because a general elliptic source is non-unique even from boundary Cauchy data, clearly tie the recovery claim to the restricted geometry and scalar-intensity model.

### 4.3 Required results and figures

- Evolution of the reconstructed internal source boundary.
- True, reconstructed, and error maps for `u`.
- True and reconstructed source `s0 1_D`.
- Boundary measurement truth and fit.
- Total/component losses, geometry error, source-intensity error, and field error versus iteration.
- Final quantitative metrics and runtime.

## 5. Experiment III: time-dependent neutron-transport inverse source

### 5.1 Model

Use a planar, one-speed, time-dependent neutron transport model of the form

```text
(1/v) partial_t psi + omega dot grad_x psi + Sigma_t psi
    = S psi + F psi + s0 1_D p(omega,t),
```

on `Omega x S^1 x (0,T)`, with known total, scattering, and fission data and known initial/incoming conditions. The exact simplification of the scattering and fission kernels must be stated and should remain recognisably physical.

Recover:

- the angular neutron flux `psi(x,y,omega,t)`;
- an unknown internal source region `D`;
- a positive source intensity `s0`.

The angular/time profile `p(omega,t)` should initially be known so that the problem does not attempt to recover an arbitrary five-variable source.

Evaluate angular integral operators with documented quadrature. Use the full time-dependent case for the final manuscript; a steady version may be used internally as an implementation check but does not replace the required result.

### 5.2 Truth and observations

Choose positive, physically reasonable cross-sections and source parameters. Generate the reference angular flux with an independent converged discrete-ordinates, finite-volume, characteristic, or comparable forward solver.

Use sufficiently informative synthetic outgoing angular-time observations on `Gamma_+`. The definitive clean-data experiment may use dense outgoing data; detector sparsity and noise can be later ablations. State explicitly that a small number of integrated observations would not identify an unrestricted source.

### 5.3 Required results and figures

Because the state is high-dimensional, visualise physically meaningful reductions:

- Evolution of the reconstructed source boundary.
- Scalar flux `phi(x,t) = integral_{S^1} psi(x,omega,t) domega` at selected times: truth, reconstruction, and error.
- Angular-flux slices for selected directions, positions, or times.
- True and reconstructed outgoing detector/angular-time data.
- Total/component loss histories, source geometry error, intensity error, scalar-flux error, and observation error.
- Final quantitative metrics and runtime.

## 6. Experiment IV: criticality inverse problem

### 6.1 Model

The definitive experiment should be a planar, one-speed transport criticality
problem retaining the eigenvalue structure of Section 3 of
`source_material/Inverse_problems.pdf`:

```text
A psi = (1/k_eff) F_D psi,
```

with vacuum incoming conditions and an explicit eigenfunction normalisation. A diffusion-criticality implementation may be used as an intermediate validation step, but it must not silently replace the final angular-transport experiment.

Recover:

- the angular eigenflux `psi(x,y,omega)`;
- an unknown fissile region `D`;
- the positive effective multiplication factor `k_eff`.

Keep the fission cross-section inside `D` known in the principal experiment. If both its magnitude and `k_eff` are allowed to vary, address their exact scaling ambiguity with an independent observation or constraint.

### 6.2 Truth and observations

Choose a physically plausible material layout and positive cross-sections. Generate the ground-truth eigenpair with an independent converged eigenvalue solver. Do not add an artificial manufactured forcing to the eigenproblem.

Use eigenfunction normalisation, outgoing leakage/angular-flux observations, and an observed or otherwise independently constrained `k_eff`. Explain which data are responsible for identifying the fissile geometry.

### 6.3 Required results and figures

- Evolution of the reconstructed fissile-region boundary.
- Scalar eigenflux truth, reconstruction, and error.
- Fission-source density truth and reconstruction.
- Outgoing leakage/measurement truth and fit.
- `k_eff` convergence with absolute error reported in standard criticality units where appropriate.
- Total/component losses, geometry error, eigenflux error, and measurement error.
- Final quantitative metrics and runtime.

## 7. Consistent figure and table scheme

Each of the four experiments should contain, as far as its state variables allow, three principal composite figures:

1. **Geometry and state:** geometry snapshots plus true/reconstructed/error state fields.
2. **Observations:** true and predicted boundary, detector, angular, temporal, or leakage observations.
3. **Optimisation diagnostics:** component losses and convergence of geometry, physical parameters, and field errors.

Use consistent typography, line widths, truth/reconstruction colours, error-map conventions, panel labels, and dimensions across sections. Avoid misleading independent colour scales; state explicitly when independent scaling is required. Ensure plots remain legible in the compiled manuscript and when printed.

Include a common summary table comparing:

- state relative error;
- geometry error;
- observation error;
- recovered scalar-parameter errors;
- training iterations and runtime;
- compute hardware.

Save the numerical data behind convergence plots rather than reconstructing curves from screenshots or console logs.

## 8. Manuscript requirements

The master manuscript should contain at least:

1. Title and abstract.
2. Motivation and relationship between the four inverse problems.
3. A common section on manufactured inverse experiments, PINNs, geometry representation, observations, losses, optimisation, and identifiability.
4. Four clearly separated case-study sections corresponding to Experiments I-IV.
5. A cross-experiment discussion covering accuracy, conditioning, computational cost, limitations, and the progression from elliptic diffusion to phase-space transport and criticality.
6. A concise conclusion.
7. An outlook discussing, without implementing as part of the four required cases:
   - reconstruction of a Bragg surface from prompt-gamma/Compton-camera observations, informed by arXiv:2409.06965 and arXiv:2311.10769;
   - population-dependent or thermally coupled neutron transport motivated by
     the unpublished `source_material/private/SDEparticlephysics.pdf` working
     document (not distributed publicly).
8. A bibliography with complete references for public sources. Treat the unpublished working document carefully and do not imply publication.

The manuscript must state clearly when observations are synthetic, when a solution is analytical, and when a reference solution is numerical. It must discuss limitations and avoid claims of general uniqueness or superiority over classical PDE-constrained inversion unless those claims are demonstrated.

## 9. Computation strategy

Use compute in proportion to the problem:

- run the toy and initial diffusion experiments locally on CPU;
- use local short runs to validate every model before launching expensive jobs;
- use Modal GPUs for the time-dependent transport and transport-criticality PINNs when beneficial;
- use Modal multi-core CPU/RAM jobs for independent reference solvers or parameter sweeps when beneficial;
- parallelise random seeds, noise levels, and limited ablations rather than serialising independent jobs.

Do not expose Modal credentials in source, logs, the manuscript, or the final report. Use the existing local profile. Keep remote jobs reproducible, retrieve their results into project-relative directories, and record the image/dependency specification and hardware used.

Choose numerical precision deliberately. Verify that any lower-precision GPU result agrees with an appropriate higher-precision check for the reported quantities.

## 10. Verification and acceptance criteria

The goal is complete only when all of the following are true:

- All four inverse experiments have actually been trained to meaningful convergence; placeholder plots or proposed experiments are not sufficient.
- Every recovered target is physically reasonable under the stated simplified model.
- The reported metrics are computed from saved numerical results and agree with the figures and prose.
- Reference forward solutions have a documented accuracy/convergence check.
- At least a small robustness check across seeds or initialisations is performed for each main inverse result; failures are reported honestly.
- Every figure referenced by the TeX exists and is reproducibly generated.
- The manuscript compiles without missing references, missing figures, or unresolved LaTeX errors.
- Paths are project-relative and the workflow does not depend on `/home/claude` or another machine-specific directory.
- A clean rerun command or staged set of commands is documented.
- Expensive remote runs are either reproducible from documented commands or represented by saved outputs/checkpoints with provenance.
- The final PDF contains the four complete case-study sections, common comparison material, limitations, and outlook.

If a proposed formulation proves non-identifiable or consistently fails despite reasonable optimisation and validation, do not hide the failure or substitute an easier problem silently. Diagnose it, revise the observations or inverse parameterisation within the scientific intent described here, document the change, and retain enough evidence to explain why it was necessary.

## 11. Explicit non-goals for this version

The following are outside the required four experiments unless they become inexpensive, clearly useful additions after all acceptance criteria are met:

- clinical validation against patient or reactor measurements;
- full continuous-energy three-dimensional neutron transport;
- full implementation of the branching proton-gamma/Compton-camera inverse problem;
- full McKean-Vlasov population-dependent neutron transport inversion;
- claims that PINNs outperform established deterministic inverse solvers;
- unrestricted simultaneous recovery of geometry, source density, every cross-section, and detector response.

These topics may be discussed as future work but must not delay completion of the four required, well-posed two-dimensional studies.
