# Estimating Gamma parameters with stochastic gradient descent

**Alki Leka · Monte Carlo Methods · WS 2026/27 · Topic 11**  
Project plan · R · Base R graphics or ggplot2

Can stochastic gradient descent (SGD) recover the shape and rate of a Gamma distribution from 10,000 observations? How close does it get to the maximum likelihood estimate (MLE) for that particular sample?

These questions have different answers. The sample MLE can differ from the generating parameters even when optimization is perfect. Comparing SGD with both helps separate sampling variation from optimization error.

## Mini-plan

| Session | Study | Build | Checkpoint |
|---|---|---|---|
| 1 | Gamma shape, rate and scale | Generate one reproducible sample | Check its mean and variance |
| 2 | Likelihood, logarithms and the digamma function | Write the loss and its gradient | Check derivatives numerically |
| 3 | SGD, learning rates and epochs | Implement updates from a fixed start | Save the optimization history |
| 4 | Convergence and sampling variation | Fit a reference model and plot results | Explain the gap between estimates |
| 5 · Optional | Mini-batches and gradient noise | Compare batch sizes across seeds | Report variability at equal data budgets |

## 1. Simulate the data

The assignment specifies 10,000 observations. The parameter values, seed and optimizer settings below are suggested starting choices.

```r
set.seed(42)
x <- rgamma(10000, shape = 3, rate = 2)
c(sample_mean = mean(x), sample_variance = var(x))
```

Here $\alpha$ is shape and $\beta$ is **rate**. Scale is $1/\beta$. Expect a sample mean near $\alpha/\beta = 1.5$ and variance near $\alpha/\beta^2 = 0.75$. Save the sample and reuse it for every optimizer comparison.

## 2. Derive the objective

For independent positive observations, the likelihood is

$$
L(\alpha,\beta)=\prod_{i=1}^{n}
\frac{\beta^\alpha}{\Gamma(\alpha)}x_i^{\alpha-1}e^{-\beta x_i}.
$$

Taking logs gives

$$
\ell=n\alpha\log\beta-n\log\Gamma(\alpha)
+(\alpha-1)\sum_i\log x_i-\beta\sum_i x_i.
$$

Minimize the average negative log-likelihood $J=-\ell/n$. Use R's `lgamma()` for numerical stability. For a randomly selected observation $x_i$, the gradient of its negative log-likelihood is

$$
g_\alpha=\psi(\alpha)-\log\beta-\log x_i,
\qquad g_\beta=x_i-\alpha/\beta.
$$

Here $\psi$ is the derivative of $\log\Gamma$, available as `digamma()`. Check the average gradient against central finite differences of $J$ at several positive parameter pairs.

## 3. Implement SGD from scratch

- [ ] Start at $(\alpha_0,\beta_0)=(1,1)$. Optimize $u=\log\alpha$ and $v=\log\beta$ to keep both parameters positive.
- [ ] Shuffle the observations at the start of each epoch. One epoch is one complete pass through the sample.
- [ ] For each observation, recover $\alpha=e^u$ and $\beta=e^v$. Compute both gradients before changing either parameter.
- [ ] Apply the chain rule and update both log parameters together.

$$
(u,v)\leftarrow(u,v)-\eta_t(\alpha g_\alpha,\beta g_\beta).
$$

- [ ] Try 30 epochs with $\eta_t=0.01/(1+t/10000)$, where $t$ counts updates from zero across all epochs. Treat this as a trial setting.
- [ ] Record the initial state and then save the step, shape, rate and full-sample loss every 500 updates. If values become nonfinite, check signs and gradients before reducing the learning rate.

## 4. Validate and visualize

Use a separate full-sample fit as a numerical reference. This check can run independently of the SGD code.

```r
loss <- function(z) {
  a <- exp(z[1])
  b <- exp(z[2])
  -mean(dgamma(x, shape = a, rate = b, log = TRUE))
}
fit <- optim(c(0, 0), loss, method = "BFGS")
stopifnot(fit$convergence == 0)
exp(fit$par)
```

| Figure | What to show | What to explain |
|---|---|---|
| Parameter paths | Shape and rate in separate panels against updates, with truth and reference lines | Which parameter settles first? |
| Loss curve | Full-sample loss against updates and the reference loss | Does the gap shrink or plateau? |
| Contour plot | SGD path over the loss surface with start and reference marked | Does the trajectory follow a narrow valley? |

Record the final estimates and the loss gap $J_{\mathrm{SGD}}-J_{\mathrm{ref}}$. A noticeably negative gap calls for checking the reference fit and the loss implementations.

## 5. Optional portfolio experiment

Compare batch sizes 1, 32 and 256 on the same sample over 20 shuffle seeds. Average the gradients within each batch. Keep the starting point and number of passes fixed. Index the learning rate by observations processed so that it decays on the same schedule. Report median final loss gap, interquartile range and elapsed time. State that the comparison uses one shared schedule.

Changing the shuffle seed measures optimizer variability. To study sampling variability, generate fresh datasets and refit the reference model for each one.

## Conclusion template

> Starting from (1, 1), SGD estimated the shape as ___ and the rate as ___ after ___ epochs. The full-sample reference estimates were ___ and ___. The final average loss gap was ___. The trajectory showed ___. Based on these results, I would ___.

If SGD closely matches the reference but both differ from (3, 2), discuss sampling variation. If SGD remains far from the reference, investigate the gradient, learning rate and number of passes. One dataset cannot establish that an optimizer is generally superior.

## Planned repository files

- `01_simulate.R` generates and saves the sample.
- `02_sgd.R` defines the gradient, numerical checks and training loop.
- `03_evaluate.R` computes the reference fit and exports the figures.
- `results/` holds the optimization history, plots and final comparison.

## Planed Project Structure

sgd-maximum-likelihood/
├── .github/
│   └── workflows/
│       └── tests.yml
├── R/
│   ├── gamma.R
│   ├── likelihood.R
│   ├── gradient.R
│   ├── sgd.R
│   └── visualization.R
├── experiments/
│   ├── convergence.R
│   ├── learning_rates.R
│   └── monte_carlo.R
├── tests/
├── results/
│   ├── figures/
│   └── tables/
├── docs/
│   ├── mathematics.md
│   ├── research.pdf
│   └── presentation.pdf
├── Dockerfile
├── renv.lock
├── CHANGELOG.md
├── LICENSE
└── README.md

**Course source** — *Presentation Topics Monte Carlo*, WS 2026/27, Topic 11, parts (a)–(d).
