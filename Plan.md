# Research Execution Blueprint

**Project:** Estimating Gamma Parameters with Stochastic Gradient Descent  
**Researcher:** Alki Leka  
**Scope:** Monte Carlo Methods, MSc-level statistical computing in R

---

## 1. Project Overview

This project compares three distinct quantities:

1. **Generating parameters:** The true values used to simulate the sample: shape $\alpha = 3$ and rate $\beta = 2$.
2. **Sample MLE:** The maximum-likelihood parameters for the particular 10,000-observation dataset.
3. **SGD estimates:** The parameters obtained by repeatedly processing individual observations or mini-batches.

The central experimental comparison is:

```math
( \hat{\alpha}_{\mathrm{SGD}}, \hat{\beta}_{\mathrm{SGD}})
\quad\text{versus}\quad
( \hat{\alpha}_{\mathrm{MLE}}, \hat{\beta}_{\mathrm{MLE}})
\quad\text{versus}\quad
( \alpha,\beta)=(3,2).
```

A small SGD–MLE difference indicates successful optimization for this sample. A small SGD–MLE difference accompanied by a larger MLE–truth difference indicates ordinary sampling variation rather than optimizer failure.

---

### Notation and terminology

| Symbol or term | Meaning |
|---|---|
| $\alpha$ | Gamma shape parameter |
| $\beta$ | Gamma rate parameter |
| $\theta$ | Gamma scale parameter, $\theta=1/\beta$ |
| $x_i$ | The $i$-th observation |
| $n$ | Number of observations, in the core experiment $n=10{,}000$ |
| $J(\alpha,\beta)$ | Average negative log-likelihood |
| $J_i(\alpha,\beta)$ | Negative log-likelihood for observation $x_i$ |
| $g_\alpha$, $g_\beta$ | Gradients with respect to shape and rate |
| $u$, $v$ | Logarithmic parameters, $u=\log\alpha$ and $v=\log\beta$ |
| $\psi(\alpha)$ | Digamma function, $\psi(\alpha)=d\log\Gamma(\alpha)/d\alpha$ |
| MLE | Maximum-likelihood estimate for the fixed sample |
| SGD | Stochastic gradient descent |
| BFGS | Independent full-sample numerical optimization method |

R functions should be read by their parameter conventions:

- `rgamma(n, shape, rate)` — generates Gamma observations.
- `dgamma(x, shape, rate, log=TRUE)` — evaluates the log-density.
- `lgamma(alpha)` — evaluates $\log\Gamma(\alpha)$.
- `digamma(alpha)` — evaluates $\psi(\alpha)$.
- `optim(..., method="BFGS")` — obtains the independent numerical MLE.

---

## 2. Research Questions and Objectives

### Primary question

Can stochastic gradient descent recover the shape and rate of a Gamma distribution from 10,000 observations?

### Secondary questions

- How close are the final SGD estimates to the numerical sample MLE?
- How quickly does SGD reduce the full-sample negative log-likelihood?
- Is convergence stable under the proposed learning-rate schedule?
- How much variability is introduced by random observation ordering?
- How do batch sizes 1, 32 and 256 affect convergence, runtime and final loss?
- How much does the sample MLE differ from the generating parameters?

### Primary objectives

1. Derive the Gamma likelihood, score functions and logarithmic-parameter gradients.
2. Implement SGD without external optimization packages.
3. Use a separate BFGS optimization to obtain a numerical MLE reference.
4. Compare parameter estimates and objective values consistently.
5. Separate sampling, stochastic and optimization variability.
6. Produce reproducible tables and figures.
7. Package the complete study into a GitHub Release.

---

## 3. Mathematical Learning Roadmap

### 3.1 Gamma distribution

Learn the following properties:

- The Gamma density is defined on $x>0$.
- In shape–rate form:

```math
f(x;\alpha,\beta)
=
\frac{\beta^\alpha}{\Gamma(\alpha)}
x^{\alpha-1}e^{-\beta x}.
```

- $\alpha>0$ is the shape.
- $\beta>0$ is the rate.
- The scale is $\theta=1/\beta$, not the rate.
- The mean is $\alpha/\beta=\alpha\theta$.
- The variance is $\alpha/\beta^2=\alpha\theta^2$.

For the proposed simulation:

```math
E[X]=1.5,\qquad
\operatorname{Var}(X)=0.75.
```

Derive these moments independently from moment-generating or integral properties.

**Ability to explain:** Why changing shape or rate has different effects and why a scale-based implementation would produce incorrect gradients.

### 3.2 Gamma function and log-Gamma function

Learn:

```math
\Gamma(\alpha)=\int_0^\infty t^{\alpha-1}e^{-t}\,dt.
```

Understand:

- $\log\Gamma(\alpha)$ is preferred to $\Gamma(\alpha)$ in likelihood calculations.
- R provides `lgamma()` for this purpose.
- Direct density multiplication is numerically unsafe for large samples.

### 3.3 Probability density, likelihood and log-likelihood

For observations $x_1,\ldots,x_n$, derive:

```math
L(\alpha,\beta)
=
\prod_{i=1}^{n}
\frac{\beta^\alpha}{\Gamma(\alpha)}
x_i^{\alpha-1}e^{-\beta x_i}.
```

Then derive:

```math
\ell(\alpha,\beta)
=
n\alpha\log\beta
-n\log\Gamma(\alpha)
+
(\alpha-1)\sum_{i=1}^{n}\log x_i
-\beta\sum_{i=1}^{n}x_i.
```

The average negative log-likelihood is:

```math
J(\alpha,\beta)
=
-\frac{\ell}{n}.
```

Expanding it gives:

```math
J(\alpha,\beta)
=
-\alpha\log\beta+\log\Gamma(\alpha)
-\frac{\alpha-1}{n}\sum_{i=1}^{n}\log x_i
+\frac{\beta}{n}\sum_{i=1}^{n}x_i.
```

### 3.4 MLE and gradient conditions

At the MLE:

```math
\nabla J(\hat{\alpha},\hat{\beta})=0.
```

The shape score is:

```math
\frac{\partial J}{\partial\alpha}
=
-\log\beta+\psi(\alpha)
-\frac{1}{n}\sum_{i=1}^{n}\log x_i.
```

The rate score is:

```math
\frac{\partial J}{\partial\beta}
=
-\frac{\alpha}{\beta}
+
\frac{1}{n}\sum_{i=1}^{n}x_i.
```

Here $\psi(\alpha)=d\log\Gamma(\alpha)/d\alpha$, implemented in R by `digamma()`.

The rate equation gives:

```math
\hat{\beta}=\frac{\hat{\alpha}}{\bar{x}},
```

but the shape must be solved numerically because the digamma equation contains $\log\Gamma(\alpha)$ and $\psi(\alpha)$.

### 3.5 SGD and stochastic gradients

For observation $x_i$, derive:

```math
J_i(\alpha,\beta)
=
-\alpha\log\beta+\log\Gamma(\alpha)
-(\alpha-1)\log x_i+\beta x_i.
```

The stochastic gradients are:

```math
g_\alpha
=
\psi(\alpha)-\log\beta-\log x_i,
```

```math
g_\beta
=
x_i-\frac{\alpha}{\beta}.
```

Check the signs carefully:

- Negative log-likelihood is minimized.
- Increasing the rate with fixed shape increases or decreases the negative log-likelihood according to the dataset mean.
- $\log\beta$ and $\log\alpha$ require chain-rule factors.

### 3.6 Log-parameterization

Set:

```math
u=\log\alpha,\qquad v=\log\beta.
```

Therefore:

```math
\alpha=e^u,\qquad \beta=e^v.
```

The update is:

```math
(u,v)
\leftarrow
(u,v)
-
\eta_t
( \alpha g_\alpha,\beta g_\beta).
```

The factors $\alpha$ and $\beta$ follow from:

```math
\frac{\partial J}{\partial u}
=
\alpha\frac{\partial J}{\partial\alpha},
\qquad
\frac{\partial J}{\partial v}
=
\beta\frac{\partial J}{\partial\beta}.
```

Log-parameterization preserves positivity without changing the objective in the original parameter coordinates.

### 3.7 Numerical optimization

Understand:

- BFGS quasi-Newton updates.
- Positive-definite Hessian approximation.
- Convergence criteria.
- Numerical gradients.
- Objective scaling.
- Independent optimization as a benchmark.

BFGS is not a stochastic implementation and must not share the SGD loop or stopping rules.

---

## 4. Phase-by-Phase Study Plan

## PHASE 1 — Mathematical Preparation

### What to learn

- Gamma density and moments.
- Rate versus scale.
- Log-likelihood and average loss.
- Digamma function.
- Partial derivatives.
- Gradient descent and SGD.
- Chain rule and logarithmic parameterization.

### Practical tasks

1. Derive the density and moments by hand.
2. Derive the log-likelihood term by term.
3. Derive the full-sample shape gradient.
4. Derive the full-sample rate gradient.
5. Derive the per-observation stochastic gradients.
6. Derive the $u$- and $v$-gradient transformations.
7. Explain why $u,v$ updates preserve positivity.

### Verification

- Substitute $\alpha=3,\beta=2$ into the formulas.
- Confirm that $E[X]=\alpha/\beta$.
- Confirm that the per-observation gradients are valid stochastic estimates of the full-sample gradient.
- Confirm that `dgamma(..., log=TRUE)` and the analytical loss use the same sign convention.

### Completion criteria

You can derive all gradients without referring to implementation notes and explain every sign and multiplicative factor.

---

## PHASE 2 — Simulation and Data Preparation

### Learning and reproducibility tasks

1. Set the R working environment and package choices.
2. Assign `set.seed(42)` before the target sample is generated.
3. Generate 10,000 observations with `rgamma(10000, shape=3, rate=2)`.
4. Save the sample for every optimizer comparison.
5. Verify every observation is finite and strictly positive.
6. Calculate sample mean and variance.
7. Calculate theoretical mean and variance.
8. Plot a histogram with the theoretical density overlaid.

### Expected behavior

- The sample mean should generally be near 1.5.
- The sample variance should generally be near 0.75.
- It is acceptable and informative for the moments to differ measurably from theoretical moments.
- Do not present the theoretical moments as guaranteed sample moments.

### Verification

- Re-running the generation command with seed 42 reproduces the same vector.
- Re-running with a different seed produces a different sample.
- The sample MLE must not be assumed equal to $(\alpha,\beta)=(3,2)$.

### Completion criteria

- A reproducible sample is identified.
- The sample is saved before optimization.
- Positive observations and moment summaries are verified.

---

## PHASE 3 — Deriving the Gamma Likelihood

### Study sequence

1. Write the Gamma density.
2. Rewrite it in logarithmic form.
3. Extend it to independent observations.
4. Sum the log-density terms.
5. Negate and average the log-likelihood.
6. Derive each partial derivative.
7. Verify the chain rule.
8. Convert the gradient into $(u,v)$ coordinates.

### Independent derivation task

Complete the following equations before implementation:

```math
J(\alpha,\beta)=?
```

```math
g_\alpha(\alpha,\beta)=?
```

```math
g_\beta(\alpha,\beta)=?
```

```math
g_u(\alpha,\beta)=?
```

```math
g_v(\alpha,\beta)=?
```

### Common mistakes

- Confusing $\beta$ with scale.
- Differentiating $\log(\Gamma(\alpha))$ without the digamma function.
- Missing the negative sign in the negative log-likelihood.
- Applying $e^u$ after changing $u$ but before calculating $g_\alpha$.
- Dividing stochastic gradients inconsistently.

### Completion criteria

- The average negative log-likelihood matches an independently implemented sum of `dgamma(..., log=TRUE)`.
- All partial derivatives are available in symbolic form.

---

## PHASE 4 — Gradient Verification

### Required checks

- Central finite differences at several positive parameter pairs.
- Full-sample gradient checks.
- Per-observation gradient checks.
- Log-parameter gradient checks.
- Multiple values of $\alpha$, including values near 1.
- Multiple values of $\beta$.

### Numerical method

For coordinate $j$, use a central finite difference:

```math
\frac{\partial J}{\partial z_j}
\approx
\frac{J(z+h e_j)-J(z-h e_j)}
{2h}.
```

Use a small positive $h$. Select the first stable value by reducing it until agreement stops improving.

### Tolerance strategy

Record:

- Absolute gradient error.
- Relative gradient error.
- Maximum component-wise difference.

Agreement to approximately five or six significant digits is a useful first target, subject to the finite-difference step.

### Verification points

Test at least:

- $(\alpha_0,\beta_0)=(1,1)$.
- $(\alpha,\beta)=(3,2)$.
- $(\alpha,\beta)=(2,1)$.
- $(\alpha,\beta)=(5,3)$.
- A point close to a plausible MLE.

### Completion criteria

- Full-sample and log-space analytical gradients agree with finite differences.
- Sign errors are eliminated before SGD implementation.
- At least one deliberately perturbed gradient test would detect an implementation mistake.

---

## PHASE 5 — SGD Algorithm Design

### Pseudocode

```text
Load the fixed, positive observation vector x.

Set n = number of observations.
Set u = log(1).
Set v = log(1).
Set update_count = 0.

For each epoch from 1 through 30:
    Shuffle x randomly.

    For each observation x_i in the shuffled vector:
        alpha = exp(u)
        beta = exp(v)

        Compute g_alpha = digamma(alpha) - log(beta) - log(x_i)
        Compute g_beta = x_i - alpha / beta

        Compute g_u = alpha * g_alpha
        Compute g_v = beta * g_beta

        eta = learning-rate(update_count)
        u = u - eta * g_u
        v = v - eta * g_v

        update_count = update_count + 1

        If update_count is a recording interval:
            Compute alpha = exp(u)
            Compute beta = exp(v)
            Record update, alpha, beta and full-sample loss

        Detect non-finite u, v, alpha, beta or loss.
```

### Required algorithm properties

- Start at $(\alpha_0,\beta_0)=(1,1)$.
- Shuffle once per epoch.
- Update $(u,v)$ simultaneously.
- Record `u`, `v`, shape, rate and full-sample loss.
- Record every 500 updates for the baseline experiment.
- Preserve the seed used to generate data separately from shuffle seeds.

### Learning-rate schedule

The proposed trial schedule is:

```math
\eta_t=\frac{0.01}{1+t/10000},
```

where $t$ counts SGD updates beginning at zero.

This is a suggested baseline, not a theoretically guaranteed optimum.

Before interpretation:

- Check whether it converges.
- Check whether it is too large or too small.
- Test multiple schedules only after the baseline passes validation.
- State whether $t$ increments per observation or per mini-batch.

### Stability requirements

- Reject or investigate non-finite values.
- Confirm $\exp(u)$ and $\exp(v)$ remain finite.
- Lower the learning rate when values explode.
- Do not silently clamp shape or rate.
- Store fallback values separately for diagnostics.

### Completion criteria

- The implementation is reproducible from a seed.
- Both parameters remain positive.
- A complete 30-epoch run generates a recorded optimization history.
- The loss and parameters can be replayed and plotted.

---

## PHASE 6 — Maximum Likelihood Reference

### Independent reference objective

Create an objective function that:

1. Accepts $z=(u,v)$.
2. Converts `u` and `v` to shape and rate.
3. Returns the negative average log-likelihood on the fixed sample.

### Implementation sequence

1. Start BFGS at $z=(0,0)$, corresponding to $(\alpha_0,\beta_0)=(1,1)$.
2. Call `optim()` with `method="BFGS"`.
3. Check `convergence == 0`.
4. Verify finite objective and parameter values.
5. Convert the result to $\alpha=e^u$ and $\beta=e^v$.
6. Compare the resulting full-sample gradient with its analytical or finite-difference value.
7. Repeat from several positive starting points to detect numerical or local problems.

### Plausibility checks

- $\hat{\alpha}_{\mathrm{MLE}}>0$.
- $\hat{\beta}_{\mathrm{MLE}}>0$.
- The MLE loss is no larger than nearby parameter points.
- The full-sample gradient is near zero.
- The objective uses the same Gamma parameterization as every other component.

### Interpretation

The MLE is a sample statistic. It need not equal $(\alpha,\beta)=(3,2)$. Any difference is partly sampling variation. Close agreement between SGD and MLE is the primary core result.

---

## PHASE 7 — Convergence Analysis

### Define convergence indicators

A run is converged only if several indicators agree:

- Shape and rate stabilize.
- Full-sample loss stops decreasing systematically.
- SGD–MLE parameter distances become small.
- The objective loss gap approaches zero.
- No non-finite states occur.

### Convergence patterns

**Stable convergence**

- Parameters approach the reference.
- Loss decreases smoothly or fluctuates around a gradually decreasing trend.
- Final loss gap is small.

**Slow convergence**

- Direction is correct.
- Loss continues decreasing at the end.
- Parameter values remain substantially different from the MLE.

**Oscillation**

- Loss or parameters fluctuate without sustained systematic improvement.
- The learning rate may be too large or gradient estimates too noisy.

**Divergence**

- Loss becomes larger, non-finite or rapidly unstable.
- Check gradients and exponential updates before modifying data or schedule.

**Premature stagnation**

- Loss stops decreasing while far from the MLE.
- Check schedule, epochs and parameterization.

### Required quantitative summaries

- Initial and final shape and rate.
- Initial and final loss.
- Final loss gap:

```math
J_{\mathrm{SGD}}-J_{\mathrm{MLE}}.
```

- Euclidean parameter distance in log coordinates.
- Shape and rate relative differences.
- Number of epochs and updates.
- Learning rate at selected checkpoints.

A noticeably negative gap should trigger a reference-fit audit; it may indicate an implementation or reporting error.

---

## PHASE 8 — Visualization

## Figure 1: Simulated-sample histogram

**Recommended implementation:** `ggplot2` for a reproducible, publication-ready style.

**Variables:**

- x-axis: observation value.
- y-axis: density.
- Histogram: probability-scaled empirical distribution.
- Curve: theoretical Gamma density with $(\alpha,\beta)=(3,2)$.

**Reference information:**

- True density.
- Optional vertical line for sample mean.

**Purpose:** Demonstrate the simulated distribution and compare empirical with theoretical moments.

**Interpretation:** Visual concentration may differ from population properties due to sampling variation.

---

## Figure 2: Shape trajectory

**Variables:**

- x-axis: update number.
- y-axis: shape $\alpha$.
- Reference lines: `3` and numerical MLE shape.

**Purpose:** Show how shape evolves from 1 toward its MLE.

**Interpretation:** Distinguish early movement, plateauing and residual optimizer error.

---

## Figure 3: Rate trajectory

**Variables:**

- x-axis: update number.
- y-axis: rate $\beta$.
- Reference lines: `2` and numerical MLE rate.

**Purpose:** Compare rate convergence against the independent reference.

**Interpretation:** A poor rate trajectory may indicate a chain-rule or gradient-sign issue.

---

## Figure 4: Full-sample loss curve

**Variables:**

- x-axis: update number.
- y-axis: average negative log-likelihood.
- Horizontal line: numerical MLE loss.

**Purpose:** Display objective convergence rather than only parameter convergence.

**Interpretation:** Persistent oscillation may indicate an excessive learning rate.

---

## Figure 5: Loss contour with SGD trajectory

**Variables:**

- x-axis: shape or log shape.
- y-axis: rate or log rate.
- Contours: full-sample loss.
- Points: starting point, SGD path and numerical MLE.

**Purpose:** Show geometric convergence over the objective surface.

**Interpretation:** A narrow valley can explain slow or correlated parameter movement.

**Design detail:** Use log coordinates for the contour axes if shape and rate scales differ substantially.

---

## Figure 6: Final-estimate comparison

**Variables:**

- Estimator category.
- Shape and rate in separate panels or grouped columns.

**Reference elements:**

- Numerical MLE.
- Generating parameters.
- Final SGD estimates.

**Purpose:** Summarize the distinction among truth, sample estimate and optimizer result.

**Interpretation:** Do not imply that the numerical MLE is the generating parameter.

---

## PHASE 9 — Optional Mini-Batch Experiment

### Scope

Run only after the core experiment is complete and reproducible.

### Experimental factors

- Batch sizes: 1, 32 and 256.
- Shuffle seeds: 20.
- Fixed sample: the 10,000-observation seed-42 dataset.
- Starting point: $(\alpha_0,\beta_0)=(1,1)$.
- Fixed number of data passes, initially 20 epochs or another explicitly justified value.
- Averaged within-batch gradients.

### Learning-rate scheduling

A fair comparison requires scheduling by observations processed, not merely epoch count.

For each observation index $t$, the proposed starting schedule could remain:

```math
\eta_t=\frac{0.01}{1+t/10000}.
```

For mini-batches, clarify whether $t$ increments by individual observation or batch size.

The central comparison must use one shared schedule definition. Otherwise conclusions about batch size will be confounded.

### Outputs

For each batch size:

- Median final loss gap.
- Interquartile range across shuffle seeds.
- Median elapsed runtime.
- Optional median final parameter error.
- Distribution of final losses.

### Sources of variability

- **Stochastic variability:** randomness introduced by mini-batch composition or observation shuffling.
- **Sampling variability:** differences due to generating different datasets.
- **Optimization variability:** differences from starting points, schedules or algorithmic choices.
- **Shuffle variability:** specifically the 20-seed experiment on one shared sample.

Do not call differences across shuffle seeds sampling variability.

---

## PHASE 10 — Interpretation and Conclusion

### Outcome matrix

| Outcome | Interpretation |
|---|---|
| SGD matches MLE, MLE differs from truth | Optimization succeeded; difference from truth is sampling variation |
| SGD is far from MLE | Investigate gradients, learning rate, schedule and stopping duration |
| SGD converges slowly | Learning rate may be too small or objective surface poorly scaled |
| SGD oscillates | Learning-rate schedule may be too large |
| SGD converges to a loss above MLE | SGD or implementation remains unoptimized; compare reference and loss definitions |
| MLE is far from truth | Sampling variation or an atypical dataset may be present |
| SGD replicates MLE across seeds | Optimizer result is stable for the fixed sample |

### Conclusion template

> Starting from $(\alpha_0,\beta_0)=(1,1)$, SGD estimated shape as ___ and rate as ___ after ___ epochs/updates. The independent BFGS reference estimated shape as ___ and rate as ___, with average loss gap ___, indicating [successful optimization / optimization error / inconclusive convergence]. The generating parameters were $(\alpha,\beta)=(3,2)$, but the sample MLE differed by ___, so the gap between the MLE and generating parameters was [sampling variation / unexplained with one sample]. The optimizer trajectory showed ___.

### What the conclusion must not claim

- That SGD is generally superior based on one seed.
- That close agreement with generating parameters proves convergence.
- That one dataset establishes sampling properties.
- That a particular learning rate is globally optimal.
- That mini-batch 32 is superior without equal-budget and runtime evidence.

---

## 5. Detailed R Implementation Roadmap

## 5.1 Gamma simulation component

**Purpose:** Generate and preserve the fixed Monte Carlo sample.

**Inputs:**

- Shape `3`.
- Rate `2`.
- Sample size `10000`.
- Seed `42`.

**Outputs:**

- Positive numeric vector.
- Saved sample or serialized result.
- Moment summary.

**Dependencies:** Base R `set.seed()` and `rgamma()`.

---

## 5.2 Gamma likelihood component

**Purpose:** Evaluate the average negative log-likelihood.

**Responsibilities:**

- Accept positive shape and rate.
- Use `dgamma(..., log=TRUE)` or an equivalent stable formula.
- Return one scalar average loss.

**Expected inputs:** observation vector, shape and rate.

**Expected output:** numeric average loss.

**Dependencies:** Base R `dgamma()` and `lgamma()`.

---

## 5.3 Analytical-gradient component

**Responsibilities:**

- Calculate per-observation shape and rate gradients.
- Calculate full-sample gradients.
- Calculate log-parameter gradients.

**Expected inputs:** observation vector or subset, shape and rate.

**Expected outputs:** named gradient vectors.

**Dependency:** `digamma()`.

---

## 5.4 Numerical finite-difference component

**Responsibilities:**

- Check full-sample gradients.
- Check stochastic gradients.
- Verify log-parameter gradients.
- Return maximum absolute and relative differences.

**Dependencies:** likelihood and analytical-gradient components.

---

## 5.5 SGD component

**Responsibilities:**

- Initialize at $(\alpha_0,\beta_0)=(1,1)$.
- Optimize `u` and `v`.
- Shuffle observations.
- Apply simultaneous updates.
- Apply a configurable learning-rate schedule.
- Record history.
- Detect non-finite values.

**Expected inputs:**

- Fixed observations.
- Epoch count.
- Starting shape and rate.
- Schedule function.
- Shuffle seed.
- Recording interval.

**Expected outputs:**

- Final shape and rate.
- Full optimization history.
- Final loss.
- Update count.
- Optional failure or stability diagnostics.

---

## 5.6 Numerical MLE component

**Responsibilities:**

- Define an independent objective.
- Call BFGS in log parameters.
- Check convergence.
- Return shape, rate and loss.

**Expected inputs:** fixed observations and initial log parameters.

**Expected outputs:** MLE estimates, convergence code, loss and optimizer diagnostics.

**Dependency:** Base R `optim()`.

---

## 5.7 Convergence and summary component

**Responsibilities:**

- Identify recording checkpoints.
- Compute parameter distances.
- Compute loss gaps.
- Produce tabular summaries.

**Expected inputs:** fixed sample, SGD history and MLE reference.

**Expected outputs:** summary table and derived convergence metrics.

---

## 5.8 Plotting component

**Responsibilities:**

- Render all core figures.
- Use consistent axes and scales.
- Include generating parameter and MLE reference lines.
- Export figures reproducibly.

**Recommended package:** `ggplot2`, with optional multi-panel composition.

**Dependencies:** optimization history and numerical MLE output.

---

## 5.9 Mini-batch experiment component

**Responsibilities:**

- Aggregate gradients within each batch.
- Use 20 shuffle seeds.
- Apply equivalent observation-based schedules.
- Summarize median loss gap and IQR.
- Measure runtime.

**Dependencies:** all core components.

---

## 5.10 Reproduction component

**Responsibilities:**

- Execute scripts in a documented order.
- Preserve seed information.
- Write tables and figures to documented output locations.
- Summarize package and R versions.

**Core scripts to organize separately:**

1. Simulate and validate the sample.
2. Verify the gradients.
3. Compute the numerical MLE.
4. Run baseline SGD.
5. Generate core plots.
6. Run optional mini-batches.
7. Generate the final summary.

---

## 6. Testing and Validation Checklist

### Reproducibility

- [ ] Seed 42 generates exactly the same sample each time.
- [ ] Re-running baseline SGD with the same shuffle seed creates identical results.
- [ ] Changing the shuffle seed changes optimizer history only in controlled runs.
- [ ] MLE and SGD use the identical observation vector.

**Purpose:** Separates random variation from implementation inconsistencies.

### Data validity

- [ ] All observations are strictly positive.
- [ ] No observations are `NA`, `NaN` or infinite.
- [ ] Sample size is exactly 10,000.
- [ ] Sample mean and variance are calculated correctly.
- [ ] Histogram uses density scaling when overlaid with probability density.

**Purpose:** Ensures Gamma and numerical assumptions are valid.

### Likelihood validity

- [ ] `-mean(dgamma(..., log=TRUE))` is finite.
- [ ] The direct stable formula produces the same loss.
- [ ] MLE and generating parameters produce plausible loss values.
- [ ] Loss definition is never changed between tests and plots.

**Purpose:** Prevents sign and normalization errors.

### Gradient correctness

- [ ] Analytical shape gradient matches finite differences.
- [ ] Analytical rate gradient matches finite differences.
- [ ] Per-observation gradients match finite differences.
- [ ] Log-parameter gradients include factors $\alpha$ and $\beta$.
- [ ] Full-sample gradient is approximately an average of stochastic gradients.
- [ ] `digamma()` has the correct role in shape derivatives.

**Purpose:** Detects mathematical implementation failures.

### Positive parameter constraints

- [ ] Shape and rate remain positive.
- [ ] No direct negative shape or rate updates are used.
- [ ] Exponential conversion is finite and bounded by stability checks.
- [ ] Non-finite values are reported rather than silently corrected.

**Purpose:** Verifies log-parameterization.

### SGD update order

- [ ] Both gradients are calculated before either parameter changes.
- [ ] The $(u,v)$ pair is updated simultaneously.
- [ ] Only one observation is used per stochastic gradient in the baseline.
- [ ] Mini-batches use an averaged batch gradient.
- [ ] The shuffle is newly generated once per epoch.

**Purpose:** Prevents sequential or stale-gradient updates.

### Learning-rate schedule

- [ ] Update count begins at zero or a consistently documented convention.
- [ ] The decay formula is exactly implemented.
- [ ] Mini-batches use observations processed consistently.
- [ ] Recording interval is independent of schedule definition.

**Purpose:** Ensures schedule comparisons are reproducible.

### History tracking

- [ ] Initial state is recorded.
- [ ] Every 500-update checkpoint is present in baseline runs.
- [ ] Each checkpoint includes shape, rate and full-sample loss.
- [ ] Update count corresponds to recorded states.
- [ ] Epoch boundaries are identifiable if required.

**Purpose:** Provides an auditable convergence trace.

### MLE reference

- [ ] BFGS reports convergence code zero.
- [ ] Final shape and rate are positive.
- [ ] Final full-sample gradient is near zero.
- [ ] The objective is finite.
- [ ] Alternative starting points produce consistent results.

**Purpose:** Establishes a credible independent benchmark.

### Loss and parameter comparisons

- [ ] SGD loss gap uses the same sample and loss formula as MLE.
- [ ] Sample MLE is separate from the generating parameters.
- [ ] Relative distances use log parameters where scale is multiplicative.
- [ ] Final estimates include update or epoch counts.

**Purpose:** Prevents mixing compatible objectives.

---

## 7. Learning Resource Roadmap

### Gamma distributions and moments

**Resources:** Standard mathematical statistics textbooks and university lecture notes.

**Focus:**

- Density and support.
- Shape and rate.
- Scale relationship.
- Mean and variance.
- Likelihood construction.

**Relevant phases:** 1 and 2.

### Maximum likelihood estimation

**Resources:** Graduate mathematical statistics textbooks and course notes.

**Focus:**

- Score equations.
- Full-sample likelihood.
- Numerical versus closed-form MLE.
- Properties of estimators.

**Relevant phases:** 1, 3 and 6.

### Gamma parameter estimation

**Resources:** Academic texts on Gamma regression or distribution fitting.

**Focus:**

- MLE equations.
- Digamma and shape estimation.
- Shape–scale parameter conventions.

**Relevant phases:** 3 and 6.

### Digamma functions

**Resources:** Numerical analysis references and official R documentation for `digamma()`.

**Focus:**

- Derivative of `lgamma()`.
- Numerical behavior.
- Analytical score equations.

**Relevant phases:** 3 and 4.

### Gradient descent and SGD

**Resources:** Optimization textbooks and machine-learning texts with mathematical derivations.

**Focus:**

- Descent directions.
- Learning-rate effects.
- Stochastic gradient estimates.
- Epochs and mini-batches.

**Relevant phases:** 5 and 7.

### Numerical optimization in R

**Resources:** Official R documentation:

- `optim()`
- `set.seed()`
- `rgamma()`
- `dgamma()`
- `digamma()`
- `lgamma()`

**Focus:**

- Objective conventions.
- Convergence codes.
- Numerical stability.
- Parameterization.

**Relevant phases:** 6 and testing.

### Monte Carlo simulation

**Resources:** Monte Carlo and simulation textbooks or course notes.

**Focus:**

- Reproducible seeds.
- Empirical moments.
- Sampling variability.
- Experimental repetition.

**Relevant phases:** 2 and 9.

### R statistical programming

**Resources:** Official R manuals and base-R documentation.

**Focus:**

- Vectorization.
- Plotting.
- Reproducibility.
- Script organization.

**Relevant phases:** all implementation phases.

---

## 8. Academic Quality Control

### Parameterization weaknesses

- Using scale where rate is required.
- Interpreting `rgamma(..., rate=)` incorrectly.
- Reporting scale instead of rate in tables.
- Omitting a rate conversion in density plots.

### Mathematical weaknesses

- Incorrect shape gradient sign.
- Missing `-log(x_i)` in the stochastic shape gradient.
- Missing $\alpha g_\alpha$ in the shape-coordinate update.
- Missing $\beta g_\beta$ in the rate-coordinate update.
- Averaging or not averaging gradients inconsistently.

### Reference-fit weaknesses

- Calling a poor BFGS fit a numerical MLE.
- Ignoring a nonzero convergence code.
- Starting MLE optimization in a poor region.
- Using a different loss normalization than SGD.
- Comparing normalized and unnormalized likelihoods.

### Experimental weaknesses

- Using one generated sample for general claims.
- Confusing sampling variation with optimizer variability.
- Using differing data quantities across batch sizes.
- Calling 20 shuffle seeds a 20-dataset experiment.
- Comparing different learning-rate conventions.
- Reporting elapsed runtime from a cold or noisy environment without caveats.

### Interpretation weaknesses

- Overinterpreting small differences.
- Using the generating parameters as the sample-specific target.
- Calling SGD successful solely because it is close to truth.
- Failing to report the loss gap.
- Omitting convergence code or non-finite diagnostics.

---

## 9. Prioritization and Dependencies

## Critical path

1. Learn Gamma density and moments.
2. Derive the log-likelihood and gradients.
3. Implement likelihood and gradient components.
4. Validate gradients by finite differences.
5. Implement and test SGD.
6. Compute an independent MLE reference.
7. Generate core convergence figures.
8. Interpret SGD–MLE–truth distinctions.
9. Assemble and validate the report.

### Mathematical dependencies

These topics must come before implementation:

- Gamma shape and rate.
- Log-likelihood derivation.
- Digamma function.
- Partial derivatives.
- Chain rule.
- Log-parameterization.

### Implementation dependencies

- SGD must not begin before gradient verification succeeds.
- MLE can be tested independently once the likelihood is implemented.
- Plotting depends on both MLE and SGD history.
- Mini-batches depend on a validated baseline SGD implementation.

### Independent work

The following can proceed separately:

- Data simulation and histogram.
- Derivation of moments.
- MLE reference implementation.
- Figure styling and layout.
- Literature review.

### Optional extension priority

Perform mini-batches and Monte Carlo sampling studies only after:

- The 30-epoch baseline is correct.
- All core tests pass.
- The MLE reference is convergent.
- The main report has a draft structure.

---

## 10. Suggested Completion Sequence

1. **Foundation**
   - Gamma mathematics.
   - Likelihood derivation.
   - Learning objectives.

2. **Simulation**
   - Seeded sample.
   - Moment checks.
   - Histogram.

3. **Gradient implementation and validation**
   - Analytical gradients.
   - Finite differences.
   - Sign and scale checks.

4. **Baseline SGD**
   - Log-space updates.
   - Shuffle.
   - 30 epochs.
   - 500-update history.

5. **Independent MLE**
   - BFGS objective.
   - Convergence checks.
   - Loss and parameter reference.

6. **Core analysis**
   - Parameter trajectories.
   - Loss curve.
   - Contour plot.
   - Final-estimate comparison.

7. **Interpretation**
   - Optimization error.
   - Sampling variation.
   - Central conclusion.

8. **Optional experiments**
   - Mini-batches.
   - Shuffle seeds.
   - Runtime and loss distributions.

9. **Reproduction and release**
   - Seed documentation.
   - R version and package versions.
   - Tables and figures.
   - Release notes.

---

## 11. Expected Deliverables

### Academic report

- Mathematical derivations.
- Reproducibility methodology.
- Baseline SGD results.
- Numerical MLE comparison.
- Interpretation of differences.
- Limitations.
- Optional mini-batch findings.

### Research tables

- Theoretical moments.
- Sample moments.
- Generating parameters.
- Numerical MLE.
- Final SGD estimates.
- Loss gap.
- Convergence diagnostics.

### Figures

- Histogram and theoretical density.
- Shape trajectory.
- Rate trajectory.
- Loss curve.
- Loss contour.
- Final-estimate comparison.
- Optional mini-batch summary.

### Reproducible software

- Modular R components.
- Tests or validation scripts.
- Numbered experiment scripts.
- Reproduction instructions.
- Seed and schedule documentation.

---

## 12. Final Completion Checklist

### Core mathematics

- [ ] Gamma density and moments are explained.
- [ ] Rate and scale are distinguished.
- [ ] Log-likelihood is derived correctly.
- [ ] Both per-observation gradients are derived.
- [ ] Full-sample gradients are derived.
- [ ] Chain-rule factors are explained.
- [ ] Log-space gradient update is correct.

### Core experiment

- [ ] The seed-42 sample is fixed.
- [ ] SGD starts from $(\alpha_0,\beta_0)=(1,1)$.
- [ ] Observations are shuffled per epoch.
- [ ] The baseline uses 30 epochs.
- [ ] The trial learning-rate schedule is documented as suggested.
- [ ] History is saved every 500 updates.
- [ ] BFGS MLE is independent.
- [ ] BFGS convergence is checked.

### Analysis

- [ ] Shape and rate trajectories are plotted.
- [ ] Full-sample loss is plotted against updates.
- [ ] Loss contour is plotted with trajectory and reference.
- [ ] Final estimates are compared against truth and MLE.
- [ ] Loss gap is reported.
- [ ] One-sample sampling limitations are stated.

### Validation

- [ ] Reproducibility tests pass.
- [ ] Finite-difference tests pass.
- [ ] Positive parameter tests pass.
- [ ] MLE convergence tests pass.
- [ ] Identical-seed runs match.
- [ ] Non-finite states are detected and explained.

### Academic quality

- [ ] No invented or prematurely assumed results are presented.
- [ ] Differences are attributed to the correct source.
- [ ] The conclusion answers both central questions.
- [ ] The limitations are explicit.
- [ ] Suggested settings are not described as theoretically optimal.
- [ ] Optional experiments do not replace the core assignment.
