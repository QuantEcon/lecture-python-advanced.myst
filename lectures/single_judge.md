---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.17.1
kernelspec:
  display_name: Python 3 (ipykernel)
  language: python
  name: python3
---

(single_judge)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# A Single-Judge Solution to Beauty Contests

```{contents} Contents
:depth: 2
```

## Overview

{cite:t}`Keynes1936` (p. 156) described professional investment as a beauty contest in which each competitor must pick the faces that the other competitors will pick:

> It is not a case of choosing those which, to the best of one's judgment, are really the prettiest, nor even those which average opinion genuinely thinks the prettiest. We have reached the third degree where we devote our intelligences to anticipating what average opinion expects the average opinion to be. And there are some, I believe, who practise the fourth, fifth and higher degrees.

In a linear beauty contest, an agent's action depends on its forecast of a fundamental and on its forecast of the average action of others.

The average action depends on others' forecasts, so the agent must forecast the forecasts of others, the forecasts of the forecasts of others, and so on.

When information is dispersed and persistent, these higher-order expectations have rich dynamics, and recording all of them requires infinitely many state variables.

{cite:t}`townsend` confronted this problem in the industry equilibrium studied in {doc}`knowing_forecasts_of_others`.

The preceding lecture, {doc}`noisy_rational_expectations`, studies a static asset market in which investors extract information from prices that aggregate the private information of others.

{cite:t}`HuoPedroni2020` show that for any linear Gaussian signal process the problem has a simple solution, and that when signals are exogenous computing it requires no fixed point.

The equilibrium strategy of an agent in a beauty contest equals the rule that a single agent would use to forecast the fundamental alone, ignoring others, if the precision of every idiosyncratic shock in its signals were multiplied by $1 - \alpha$, where $\alpha$ measures strategic complementarity.

Huo and Pedroni (p. 527) restate Keynes's description in these terms:

> In Keynes' language, our results imply that the nature of the optimal strategy, in a sense, is still to choose the prettiest based on the best of one's judgment while downplaying any idiosyncrasies in one's taste.

They do not claim that higher-order beliefs are unimportant (p. 527):

> This result does not imply that higher-order beliefs are not important, but it does imply that the computation of equilibrium can be greatly simplified.

In this lecture we

* derive the single-judge solution in a static beauty contest,
* compute higher-order expectations in a dynamic beauty contest with a frequency-domain recursion and show that their weighted sum equals a single agent's forecast with a less precise signal,
* state and prove Huo and Pedroni's general equivalence result,
* compute equilibria with a Kalman filter for the modified signals,
* describe applications to inertia in aggregate outcomes and to identification, and extensions to forward-looking complementarity, and
* describe what the result says when signals contain endogenous variables.

The next lecture, {doc}`algebraic_equilibria`, studies beauty contests in which agents see noisy signals of the aggregate action.

With such endogenous signals the equilibrium law of motion generally has no finite-state representation, and {cite:t}`Huo2026algebraic` shows that it is an algebraic function of the lag operator.

This lecture uses the Wiener–Kolmogorov formulas and the annihilation operator of {doc}`classical_filtering` and the Kalman filter of {doc}`intermediate:kalman`.

We use the following imports.

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.signal import lfilter
```

## A static beauty contest

{cite:t}`HuoPedroni2020` begin with the beauty contest of {cite:t}`MorrisShin2002`.

A continuum of agents indexed by $i \in [0, 1]$ has payoffs

$$
U(y_i, y, \theta) = -(1 - \alpha)(y_i - \theta)^2 - \alpha (y_i - y)^2 ,
$$

where $y_i$ is agent $i$'s action, $y = \int y_i \, di$ is the average action, $\theta$ is a fundamental, and $\alpha \in (-1, 1)$.

Agent $i$'s best response is

```{math}
:label: sj-br-static

y_i = (1 - \alpha) E_i[\theta] + \alpha E_i[y] .
```

Actions are strategic complements when $\alpha > 0$ and strategic substitutes when $\alpha < 0$.

The fundamental has prior $\theta \sim {\mathcal N}(0, \tau_\theta^{-1})$.

Agent $i$ sees a public signal $Z$ and a private signal $x_i$,

$$
Z = \theta + \varepsilon, \qquad x_i = \theta + \nu_i ,
$$

where $\varepsilon \sim {\mathcal N}(0, \tau_\varepsilon^{-1})$ is common to all agents and $\nu_i \sim {\mathcal N}(0, \tau_\nu^{-1})$ is independent across agents.

### Higher-order expectations

Define average expectations of order $k$ recursively by $\bar E^0[\theta] = \theta$ and $\bar E^k[\theta] = \int E_i[\bar E^{k-1}[\theta]] \, di$.

Substituting {eq}`sj-br-static` into itself expresses agent $i$'s action as a weighted sum of its expectations of average expectations of every order:

$$
y_i = (1 - \alpha) \sum_{k=0}^\infty \alpha^k E_i \big[ \bar E^k[\theta] \big] .
$$

An agent's action depends on its own forecast of the fundamental, on its forecast of the average forecast, and so on.

### Equilibrium

A linear equilibrium is a pair of weights $(h_1, h_2)$ such that $y_i = h_1 Z + h_2 x_i$ satisfies {eq}`sj-br-static`.

The method of undetermined coefficients gives

```{math}
:label: sj-static-eq

y_i = \frac{\tau_\varepsilon}{\tau_\theta + \tau_\varepsilon + (1 - \alpha) \tau_\nu} Z + \frac{(1 - \alpha) \tau_\nu}{\tau_\theta + \tau_\varepsilon + (1 - \alpha) \tau_\nu} x_i .
```

The Bayesian forecast of the fundamental is

```{math}
:label: sj-static-forecast

E_i[\theta] = \frac{\tau_\varepsilon}{\tau_\theta + \tau_\varepsilon + \tau_\nu} Z + \frac{\tau_\nu}{\tau_\theta + \tau_\varepsilon + \tau_\nu} x_i .
```

The two rules differ only in the precision attached to the private signal.

The equilibrium rule {eq}`sj-static-eq` is the Bayesian forecast of $\theta$ that an agent would make if the precision of its private noise were $(1 - \alpha)\tau_\nu$ instead of $\tau_\nu$.

With $\alpha > 0$, agents put more weight on the public signal than a Bayesian forecaster would, because the public signal also predicts what others will do.

Huo and Pedroni call the problem of forecasting $\theta$ from the modified signals

$$
Z = \theta + \varepsilon, \qquad \tilde x_i = \theta + \tilde \nu_i, \qquad \tilde \nu_i \sim {\mathcal N}\big(0, ((1 - \alpha) \tau_\nu)^{-1}\big)
$$

the **single-agent problem**.

The next cell computes the equilibrium by iterating on the best-response map for the weights and compares the result with the single-agent forecast.

An agent forecasts $\theta$ with weights $(a_1, a_2)$ from {eq}`sj-static-forecast`, and it forecasts another agent's private signal by its forecast of $\theta$, so $E_i[y] = h_1 Z + h_2 (a_1 Z + a_2 x_i)$.

```{code-cell} ipython3
τ_θ, τ_ε, τ_ν, α = 1.0, 0.5, 2.0, 0.6

a1, a2 = np.array([τ_ε, τ_ν]) / (τ_θ + τ_ε + τ_ν)   # Bayesian forecast weights

h = np.zeros(2)
for _ in range(500):
    h = (1 - α) * np.array([a1, a2]) + α * np.array([h[0] + h[1] * a1, h[1] * a2])

h_single = np.array([τ_ε, (1 - α) * τ_ν]) / (τ_θ + τ_ε + (1 - α) * τ_ν)
print("equilibrium weights :", np.round(h, 10))
print("single-agent weights:", np.round(h_single, 10))
```

### Where the discount comes from

Huo and Pedroni explain the discount with the case $\tau_\varepsilon = 0$.

Then every agent's forecast is $E_i[\theta] = \kappa x_i$ with $\kappa = \tau_\nu/(\tau_\theta + \tau_\nu)$, and averaging gives

$$
\bar E^1[\theta] = \kappa \theta, \qquad \bar E^k[\theta] = \kappa \bar E^{k-1}[\theta] = \kappa^k \theta .
$$

The average action is therefore

$$
y = (1 - \alpha) \sum_{k=0}^\infty \alpha^k \bar E^{k+1}[\theta] = (1 - \alpha) \kappa \sum_{k=0}^\infty (\alpha \kappa)^k \theta .
$$

In an economy in which all agents see one common noisy signal $s = \theta + e$ and share the forecast $\tilde \kappa s$, every higher-order expectation equals the first-order expectation, and

$$
y = (1 - \alpha) \tilde \kappa \sum_{k=0}^\infty \alpha^k s = \tilde \kappa s = \tilde \kappa \theta + \tilde \kappa e .
$$

The two economies have the same response of $y$ to $\theta$ when $\tilde \kappa = (1 - \alpha) \kappa / (1 - \alpha \kappa)$, that is, when

$$
\tilde \kappa = \frac{(1 - \alpha) \tau_\nu}{\tau_\theta + (1 - \alpha) \tau_\nu} ,
$$

the forecast weight of a single agent whose signal precision has been multiplied by $1 - \alpha$.

With dispersed information, each additional order of expectation adds a factor $\kappa$; with common information, every order equals the first.

Multiplying the precision of private noise by $1 - \alpha$ reproduces the total discount.

## A dynamic beauty contest

### The economy

Let the fundamental follow

$$
\theta_t = \rho \theta_{t-1} + \eta_t, \qquad \eta_t \sim {\mathcal N}(0, 1), \qquad \rho \in (0, 1) ,
$$

and let agent $i$ see the history of a private signal

$$
x_{it} = \theta_t + \nu_{it}, \qquad \nu_{it} \sim {\mathcal N}(0, \sigma^2) ,
$$

where $\sigma^2 = \tau_\nu^{-1}$.

The best response is

```{math}
:label: sj-br

y_{it} = (1 - \alpha) E_{it}[\theta_t] + \alpha E_{it}[y_t], \qquad y_t = \int y_{it} \, di ,
```

so that

$$
y_{it} = (1 - \alpha) \sum_{k=0}^\infty \alpha^k E_{it} \big[ \bar E_t^k[\theta_t] \big], \qquad y_t = (1 - \alpha) \sum_{k=0}^\infty \alpha^k \bar E_t^{k+1}[\theta_t] .
$$

Each average expectation $\bar E_t^k[\theta_t]$ is a moving average of current and past $\eta$'s, and its dynamics differ from order to order.

Huo and Pedroni (p. 535) explain why this makes the dynamic model hard:

> In contrast to the static case, the standard method of undetermined coefficients is not useful because, in principle, an infinite number of coefficients needs to be solved for.

### First-order expectations

The covariance generating function of $x_{it}$ is

$$
\frac{1}{(1 - \rho z)(1 - \rho z^{-1})} + \sigma^2 = \sigma_w^2 \frac{(1 - \lambda z)(1 - \lambda z^{-1})}{(1 - \rho z)(1 - \rho z^{-1})} ,
$$

where $\lambda \in (0, \rho)$ is the smaller root of

$$
\lambda + \lambda^{-1} = \frac{1}{\rho \sigma^2} + \rho + \frac{1}{\rho}
$$

and $\sigma_w^2 = \rho \sigma^2 / \lambda$.

The Wold representation of the signal is therefore $x_{it} = \frac{1 - \lambda L}{1 - \rho L} w_{it}$, where $w_{it}$ is agent $i$'s one-step-ahead forecast error, with variance $\sigma_w^2$.

The factorization is the scalar case of the spectral factorization identity of {doc}`intermediate:kalman_filter_var`, with $A = \rho$, $C = G = 1$, and $R = \sigma^2$.

In that lecture's notation, $\sigma_w^2$ is the innovation variance $G \Sigma G^\top + R$, and $\lambda = A - KG$, where $K$ is the steady-state Kalman gain.

Let $f(L) \eta_t$ be any one-sided moving average of the aggregate shocks.

Its cross-covariance generating function with $x_{it}$ is $f(z)/(1 - \rho z^{-1})$.

In the notation of {doc}`classical_filtering`, whose Wold innovation has unit variance, $c(z) = \sigma_w (1 - \lambda z)/(1 - \rho z)$ and $g_{YX}(z) = f(z)/(1 - \rho z^{-1})$, so the Wiener–Kolmogorov formula gives

$$
E_{it}[f(L) \eta_t] = \frac{1}{\sigma_w^2} \left[ \frac{f(z)}{1 - \lambda z^{-1}} \right]_+ \frac{1 - \rho L}{1 - \lambda L} \, x_{it} ,
$$

where $[\,\cdot\,]_+$ deletes negative powers of $z$ and the bracket is then evaluated at $z = L$.

The formula of {cite:t}`HanSar1980` evaluates the bracket:

$$
\left[ \frac{f(z)}{1 - \lambda z^{-1}} \right]_+ = \frac{z f(z) - \lambda f(\lambda)}{z - \lambda} .
$$

Averaging across agents replaces $x_{it}$ by $\theta_t = \eta_t / (1 - \rho L)$, so the average forecast of $f(L)\eta_t$ is $(\mathcal T f)(L) \eta_t$, where

```{math}
:label: sj-T

(\mathcal T f)(z) = \frac{1}{\sigma_w^2} \, \frac{z f(z) - \lambda f(\lambda)}{(z - \lambda)(1 - \lambda z)} .
```

Applying $\mathcal T$ to $f(z) = 1/(1 - \rho z)$ gives the average first-order expectation of $\theta_t$,

$$
\bar E_t^1[\theta_t] = \frac{\phi}{1 - (1 - \phi) \rho L} \theta_t, \qquad \phi = 1 - \frac{\lambda}{\rho} ,
$$

where $\phi$ is the steady-state Kalman gain in the updating form of the filter and $(1 - \phi)\rho = \lambda$, so the gain $K$ of the innovations form above is $K = \rho - \lambda = \rho \phi$.

Agent $i$'s own forecast applies the same filter to its signal, $E_{it}[\theta_t] = \phi \, x_{it} / (1 - \lambda L)$.

When $\rho = 1$, $\theta_t$ is a random walk, $x_{it}$ is a random walk plus noise, and $E_{it}[\theta_t] = \phi \sum_{j \geq 0} (1 - \phi)^j x_{i,t-j}$.

This is the exponential smoothing scheme {eq}`expectations` of {doc}`muth_kalman` with $K = \phi$, and the random walk plus noise is the process for which {cite:t}`Muth1960` showed that the scheme is optimal.

### Higher-order expectations

The operator $\mathcal T$ maps the transfer function of any average expectation into the transfer function of the average expectation of it.

Iterating it from $f^{(0)}(z) = 1/(1 - \rho z)$ produces the transfer functions $f^{(k)} = \mathcal T^k f^{(0)}$ of $\bar E_t^k[\theta_t]$ for $k = 1, 2, \ldots$.

Each application of $\mathcal T$ adds a pole at $z = \lambda^{-1}$, so $f^{(k)}$ is a ratio of a polynomial of degree $k - 1$ to $(1 - \rho z)(1 - \lambda z)^k$.

Huo and Pedroni (p. 534) state the implication: "the $k$th order higher-order expectation follows an ARMA($k + 1$, $k - 1$) process."

The next code computes $f_k$ by acting on impulse response coefficients.

If $f(z) = \sum_j f_j z^j$, the bracket $[f(z)/(1 - \lambda z^{-1})]_+$ has coefficients $\sum_{m \geq 0} f_{j+m} \lambda^m$, and dividing by $1 - \lambda z$ is a first-order recursive filter.

```{code-cell} ipython3
def kalman_root(ρ, σ2):
    "Smaller root λ of λ + 1/λ = 1/(ρσ²) + ρ + 1/ρ."
    s = 1 / (ρ * σ2) + ρ + 1 / ρ
    return 0.5 * (s - np.sqrt(s**2 - 4))


def average_expectation(f, ρ, σ2):
    "Apply the operator T to impulse response coefficients f."
    λ = kalman_root(ρ, σ2)
    σ_w2 = ρ * σ2 / λ
    n = len(f)
    bracket = np.array([np.sum(f[j:] * λ**np.arange(n - j)) for j in range(n)])
    return lfilter([1.0], [1.0, -λ], bracket) / σ_w2


def higher_order_expectations(ρ, σ2, K, n=400):
    "Impulse responses of the average expectations of orders 1, ..., K."
    f = ρ**np.arange(n)
    out = []
    for _ in range(K):
        f = average_expectation(f, ρ, σ2)
        out.append(f)
    return out
```

We use Huo and Pedroni's parameter values $\rho = 0.95$, $\tau_\nu = 0.25$, and $\alpha = 0.8$.

The next cell confirms the ARMA($k+1$, $k-1$) structure: applying $(1 - \rho L)(1 - \lambda L)^k$ to the impulse response of $\bar E^k_t[\theta_t]$ leaves nonzero coefficients only at lags $0, \ldots, k-1$.

```{code-cell} ipython3
ρ, τ_ν, α = 0.95, 0.25, 0.8
σ2 = 1 / τ_ν
λ = kalman_root(ρ, σ2)
hoe = higher_order_expectations(ρ, σ2, K=150, n=800)

for k in range(1, 6):
    ar = np.array([1.0, -ρ])
    for _ in range(k):
        ar = np.convolve(ar, [1.0, -λ])
    ma = lfilter(ar, [1.0], hoe[k - 1])
    print(f"order {k}: nonzero moving-average lags {np.flatnonzero(np.abs(ma[:30]) > 1e-12)}")
```

### The single judge

The single-judge solution says that the aggregate action equals the average forecast of $\theta_t$ that agents would make if the precision of their private noise were $(1 - \alpha)\tau_\nu$.

With the modified noise variance $\tilde \sigma^2 = \sigma^2/(1 - \alpha)$, the modified Kalman root is $\tilde \lambda$, the smaller root of $\tilde \lambda + \tilde \lambda^{-1} = (1 - \alpha)/(\rho \sigma^2) + \rho + 1/\rho$, and

```{math}
:label: sj-ar2

y_t = (1 - \tilde \phi) \rho \, y_{t-1} + \tilde \phi \, \theta_t, \qquad \tilde \phi = 1 - \frac{\tilde \lambda}{\rho} .
```

The aggregate action follows an AR(2) process in $\eta_t$, whose transfer function has poles at $\rho^{-1}$ and $\tilde \lambda^{-1}$, where $\tilde \lambda = (1 - \tilde \phi)\rho$.

The next cell computes $(1 - \alpha) \sum_{k} \alpha^k \bar E_t^{k+1}[\theta_t]$ from 150 orders of higher-order expectations and compares it with {eq}`sj-ar2`.

```{code-cell} ipython3
n = len(hoe[0])
y_hoe = (1 - α) * sum(α**k * hoe[k] for k in range(len(hoe)))

λ_tilde = kalman_root(ρ, σ2 / (1 - α))
φ_tilde = 1 - λ_tilde / ρ
y_single = φ_tilde * lfilter([1.0], np.convolve([1, -λ_tilde], [1, -ρ]),
                             np.r_[1.0, np.zeros(n - 1)])

print(f"λ = {λ:.4f},  λ̃ = {λ_tilde:.4f},  φ̃ = {φ_tilde:.4f}")
print("max |weighted sum of HOEs - single judge| =",
      np.max(np.abs(y_hoe - y_single)))
```

The two agree to within rounding error: the weight $\alpha^{150}$ on the omitted orders is $3 \times 10^{-15}$, and the impulse responses are long enough for $\rho^{800}$ to be negligible.

The next figure plots $\theta_t$, $y_t$, and the first four orders of higher-order expectations, as in Huo and Pedroni's Figure 1.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Responses of higher-order expectations
    name: fig-sj-hoe
---
T = 31
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(ρ**np.arange(T), 'k', lw=2, label=r'$\theta_t$')
ax.plot(y_single[:T], lw=3, label=r'$y_t$')
for k in range(4):
    ax.plot(hoe[k][:T], lw=1.5, ls='--', label=f'order {k + 1} expectation')
ax.set_xlabel('periods after shock')
ax.set_ylabel(r'response to $\eta_0 = 1$')
ax.legend()
plt.show()
```

Higher orders of expectation respond less on impact, reach lower and later peaks, and approach the path of $\theta_t$ more slowly.

The $k$th order needs $k + 1$ state variables, so recording all of them needs infinitely many.

Their weighted sum needs two, $\theta_t$ and $y_{t-1}$.

{doc}`intermediate:linear_models` quotes the dictum that *finding the state is an art*.

The single-judge representation finds a two-dimensional state for an aggregate that, written as a weighted sum of higher-order expectations, appears to need infinitely many state variables.

None of the higher-order expectations has a pole at $\tilde \lambda^{-1}$; the pole appears only in the infinite weighted sum.

Huo and Pedroni (p. 528) state the computational implication:

> even though recording all higher-order expectations would require an infinite number of state variables, solving for the optimal action only requires a finite number of state variables.

They also explain why a less precise signal reproduces both the dampening and the persistence (p. 534):

> To see why this is possible, note that the optimal forecast about the fundamental under Bayesian learning is a weighted average of its prior mean and the new signal. With a less precise signal, agents lower the weight attached to the new signal, and simultaneously increase the weight put on the prior mean. The former reduces the amplitude of the direct effect of a shock to $\theta_t$, and the latter increases its persistence.

## The general result

### Signals and the modified signal process

Agent $i$ sees a vector of signals

$$
x_{it} = M_t(L) \zeta_{it} ,
$$

where $M_t(L)$ is a one-sided matrix lag polynomial with square-summable coefficients that may change over time.

The shock vector $\zeta_{it}$ has independent Gaussian elements with diagonal covariance matrix $D$.

Its first elements form a vector $\eta_t$ of aggregate shocks common to all agents; its remaining elements form a vector $\nu_{it}$ of idiosyncratic shocks with $\int \nu_{it} \, di = 0$.

The fundamental is driven by the aggregate shocks, $\theta_t = \psi_t(L)' \eta_t$.

Agent $i$'s information at $t$ is the history of its signals and the structure of the processes.

This setup allows public and private signals, persistent and transitory noise, nonstationary processes, and time-varying parameters.

The best response is {eq}`sj-br` with $\alpha \in (-1, 1)$.

Huo and Pedroni define the **$\alpha$-modified signal process**

$$
\tilde x_{it} = M_t(L) \tilde \zeta_{it} ,
$$

in which the variance of every idiosyncratic shock is divided by $1 - \alpha$ and the variance of every aggregate shock is unchanged.

The modification sorts shocks into idiosyncratic and common ones: a private signal can contain common shocks, and those keep their variances.

The **single-agent problem** is to forecast $\theta_t$ from the history of $\tilde x_{it}$, ignoring other agents.

```{prf:theorem} Huo and Pedroni's Theorem 1 (single-judge solution)
:label: sj-theorem1
:nonumber:

Let $h_t(L)$ be the equilibrium strategy, $y_{it} = h_t(L)' x_{it}$.
The same $h_t(L)$ solves the single-agent problem: $\tilde E_{it}[\theta_t] = h_t(L)' \tilde x_{it}$, where $\tilde E_{it}$ denotes the expectation conditional on the history of $\tilde x_{it}$.
```

Huo and Pedroni's Proposition 1, which collects results already established in the literature, states that the equilibrium exists, is unique, and is linear.

Theorem 1 replaces the equilibrium fixed point by a forecasting problem.

{doc}`intermediate:lq_mean_field_games` proves a counterpart for control problems: the equilibrium of a linear-quadratic mean field game solves a single agent's regulator problem in which strategic interaction enters only through modified curvatures of the return function, which that lecture calls effective curvatures.

In Theorem 1, strategic interaction enters only through modified variances of the idiosyncratic shocks.

The agent applies the forecasting rule $h_t(L)$ to its actual signals $x_{it}$.

### Why the modification works

Huo and Pedroni prove the theorem by truncating the fundamental at an MA($q$) process, each signal at an MA($p$) process, and the history of signals at $N$ lags, and then letting $q$, $p$, and $N$ grow.

With these truncations, all shocks that matter at $t$ form one finite Gaussian vector $\upsilon_i$ with diagonal covariance $D$, and the argument is a static projection.

Write the fundamental and signals as $\theta = a' \upsilon_i$ and $x_i = B \upsilon_i$.

Let $\Lambda$ be the diagonal matrix with ones in the positions of aggregate shocks and zeros elsewhere.

Because the fundamental contains no idiosyncratic shocks, $\Lambda a = a$.

If agents use the rule $y_i = h' x_i$, the average action is $y = h' B \Lambda \upsilon_i$, because idiosyncratic shocks average to zero.

Optimal forecasting requires $y_i$ to be the projection of $(1-\alpha)\theta + \alpha y$ on $x_i$.

By the orthogonal projection theorem ({prf:ref}`opt` in {doc}`orth_proj`), the projection is the linear function of $x_i$ whose error is orthogonal to $x_i$:

$$
h' B D B' = (1 - \alpha) a' D B' + \alpha h' B \Lambda D B' .
$$

Rearranging gives

$$
h' B (I - \alpha \Lambda) D B' = (1 - \alpha) a' D B' .
$$

Let $\Gamma = \Lambda + (1 - \alpha)^{-1}(I - \Lambda)$, the diagonal matrix that leaves aggregate shocks alone and multiplies the variance of each idiosyncratic shock by $(1 - \alpha)^{-1}$.

Then $I - \alpha \Lambda = (1 - \alpha) \Gamma$, and $a' D B' = a' \Gamma D B'$ because $\Gamma$ and $D$ are diagonal and $\Gamma a = a$.

Our $\Gamma$ scales variances; Huo and Pedroni's $\Gamma$ scales shocks, so our $\Gamma$ is their $\Gamma^2$.

Dividing by $1 - \alpha$ gives

$$
h' = a' (\Gamma D) B' \big( B (\Gamma D) B' \big)^{-1} ,
$$

the coefficient vector in the projection of $\theta = a'\tilde\upsilon_i$ on $\tilde x_i = B \tilde \upsilon_i$, where $\tilde \upsilon_i$ has covariance $\Gamma D$.

The whole proof rests on the identity $I - \alpha \Lambda = (1 - \alpha) \Gamma$.

Agents care about the average action, which loads only on aggregate shocks, so strategic complementarity scales the weight on aggregate shocks by $1 - \alpha$ relative to idiosyncratic shocks.

Scaling the variance of idiosyncratic shocks by $(1-\alpha)^{-1}$ does the same thing.

The rest of the proof shows that the equivalence survives as $q, p, N \to \infty$ (their Proposition 9).

Huo and Pedroni (p. 565) note what the proof needs: $I - \alpha \Lambda$ must be a real, symmetric, positive semidefinite matrix, so that it can be read as a covariance matrix.

With dynamic complementarities it is not, which is why the forward-looking case below needs a different argument and a discount that depends on the equilibrium.

### Aggregates and higher-order expectations

Idiosyncratic shocks average to zero, so the aggregate action in the beauty contest equals the average forecast in the single-agent problem (Huo and Pedroni's Corollary 1):

$$
y_t = \int \tilde E_{it}[\theta_t] \, di .
$$

Combining Theorem 1 with the higher-order expectation representation of $y_{it}$ gives Huo and Pedroni's Corollary 2:

$$
(1 - \alpha) \sum_{k=0}^\infty \alpha^k E_{it}\big[ \bar E_t^k[\theta_t] \big] = h_t(L)' x_{it}, \qquad \text{where} \quad \tilde E_{it}[\theta_t] = h_t(L)' \tilde x_{it} .
$$

In their words (p. 544), "a geometric sum of infinite higher-order expectations is equivalent to a particular first-order expectation."

The corollary is a statement about linear projections with Gaussian signals; it does not depend on the beauty contest, and Huo and Pedroni show that it holds for any $\alpha$, real or complex, with $|\alpha| < 1$.

The computation in the dynamic example, which compares a weighted sum of 150 orders of average expectations with the single-judge AR(2), checks the aggregate form of the corollary.

Individual actions differ between the two problems, because the beauty-contest agent applies $h_t(L)$ to signals with less idiosyncratic noise than the single agent faces.

### Recursive computation

When the signals have a state-space representation, Huo and Pedroni's Proposition 2 computes the equilibrium with a Kalman filter.

We state a steady-state version of it, with measurement noise kept separate from the state; Huo and Pedroni put all noise in the state and allow time-varying gains.

Let the state $s_{it}$, which includes both aggregate and idiosyncratic components, evolve as $s_{it} = F s_{i,t-1} + \omega_{it}$ with $\operatorname{Var}(\omega_{it}) = Q$, and let $x_{it} = H s_{it} + e_{it}$ with $\operatorname{Var}(e_{it}) = R$, where $e_{it}$ is measurement noise, and $\theta_t = G s_{it}$.

Divide by $1 - \alpha$ the variances of the idiosyncratic parts of $Q$ and $R$ to get $\tilde Q$ and $\tilde R$, and compute the steady-state Kalman gain $\tilde K$ for $(F, H, \tilde Q, \tilde R)$.

The equilibrium strategy is

$$
\hat s_{it} = (I - \tilde K H) F \hat s_{i,t-1} + \tilde K x_{it}, \qquad y_{it} = G \hat s_{it} .
$$

The aggregate action obeys the same recursion with $x_{it}$ replaced by its common part.

The transfer function from the common part of the signals to $y_t$ is $G\big(I - (I - \tilde K H) F L\big)^{-1} \tilde K$, a rational function whose poles are among the reciprocals of the nonzero eigenvalues of $(I - \tilde K H) F$ (Huo and Pedroni's Proposition 5).

The Kalman gain for the $\alpha$-modified signals therefore determines how strongly $y_t$ depends on its own past.

With exogenous signals that follow finite-order ARMA processes, the equilibrium therefore has a finite-state representation, in agreement with Corollary 1 of {cite:t}`HuoTakayama2025`.

The code below implements the recipe.

```{code-cell} ipython3
def steady_state_kalman(F, Q, H, R, P=None, tol=1e-13, max_iter=50_000):
    "Steady-state Kalman gain K and prior covariance P."
    P = np.eye(F.shape[0]) if P is None else P
    for _ in range(max_iter):
        K = P @ H.T @ np.linalg.pinv(H @ P @ H.T + R)
        P_new = F @ (P - K @ H @ P) @ F.T + Q
        if np.max(np.abs(P_new - P)) < tol:
            P = P_new
            break
        P = P_new
    K = P @ H.T @ np.linalg.pinv(H @ P @ H.T + R)
    return K, P


def single_judge_gain(F, H, Q_agg, Q_idio, R_agg, R_idio, α):
    "Kalman gain for the α-modified signals."
    K, _ = steady_state_kalman(F, Q_agg + Q_idio / (1 - α), H,
                               R_agg + R_idio / (1 - α))
    return K


def aggregate_response(F, H, G, K, s0, T):
    """
    Response of the aggregate action when an aggregate shock sets the
    state to s0 at t = 0; idiosyncratic components of s0 are zero.
    """
    s, s_hat, out = s0.copy(), np.zeros(len(s0)), []
    for t in range(T):
        if t > 0:
            s = F @ s
        s_hat = (np.eye(len(s0)) - K @ H) @ F @ s_hat + K @ (H @ s)
        out.append(G @ s_hat)
    return np.array(out)
```

For the dynamic example, the state is $\theta_t$, and the private noise is idiosyncratic measurement noise.

```{code-cell} ipython3
F, H, G = np.array([[ρ]]), np.array([[1.0]]), np.array([1.0])
K = single_judge_gain(F, H, np.array([[1.0]]), np.zeros((1, 1)),
                      np.zeros((1, 1)), np.array([[σ2]]), α)
y_kalman = aggregate_response(F, H, G, K, np.array([1.0]), 40)
print("Kalman gain:", K[0, 0], "  φ̃:", φ_tilde)
print("max difference from the AR(2) formula:", np.max(np.abs(y_kalman - y_single[:40])))
```

## Applications

### Inertia

In the dynamic example, {eq}`sj-ar2` makes the aggregate action depend on its own past, with coefficient $\tilde \lambda = (1 - \tilde \phi)\rho$, even though no agent's payoff depends on the past.

In the single-agent problem, a forecast is a weighted average of the prior mean $\rho \tilde E_{i,t-1}[\theta_{t-1}]$ and the new signal, and a less precise signal shifts weight toward the prior mean.

Stronger complementarity lowers the effective precision $(1 - \alpha)\tau_\nu$, so it lowers the impact response $\tilde \phi$ and raises the persistence $\tilde \lambda$.

When $\rho = 1$, {eq}`sj-ar2` becomes $y_t = \tilde \phi \sum_{j \geq 0} (1 - \tilde \phi)^j \theta_{t-j}$, the exponential smoothing scheme of {doc}`muth_kalman` with the gain $\tilde \phi$ in place of $\phi$.

The aggregate action is then the average forecast of Muth forecasters whose private noise has precision $(1 - \alpha)\tau_\nu$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Aggregate responses and strategic complementarity
    name: fig-sj-inertia
---
fig, ax = plt.subplots(figsize=(8, 4.5))
for α_ in (0.0, 0.5, 0.8, 0.9):
    λ_ = kalman_root(ρ, σ2 / (1 - α_))
    irf = (1 - λ_ / ρ) * lfilter([1.0], np.convolve([1, -λ_], [1, -ρ]),
                                 np.r_[1.0, np.zeros(T - 1)])
    ax.plot(irf, lw=2, label=fr'$\alpha = {α_}$, $\tilde\lambda = {λ_:.3f}$')
ax.plot(ρ**np.arange(T), 'k--', lw=1, label=r'$\theta_t$')
ax.set_xlabel('periods after shock')
ax.set_ylabel(r'response of $y_t$ to $\eta_0 = 1$')
ax.legend()
plt.show()
```


### Public and private signals

Add a public signal $Z_t = \theta_t + \varepsilon_t$, with $\varepsilon_t \sim {\mathcal N}(0, \tau_\varepsilon^{-1})$ common to all agents.

For a single agent with public precision $\tau_\varepsilon$ and private precision $\tau$, the two signals combine each period into the sufficient statistic $(\tau_\varepsilon Z_t + \tau x_{it})/(\tau_\varepsilon + \tau)$, a signal of $\theta_t$ with noise variance $\sigma_s^2 = 1/(\tau_\varepsilon + \tau)$.

Applying the one-signal formula of the dynamic example to it and using $\lambda = \sigma_s^2 (\rho - \lambda)(1 - \rho\lambda)$, which follows from the equation for $\lambda$ with $\sigma^2 = \sigma_s^2$, gives

$$
E_{it}[\theta_t] = \frac{\lambda}{\rho (1 - \rho \lambda)} \cdot \frac{\tau_\varepsilon Z_t + \tau x_{it}}{1 - \lambda L}, \qquad \lambda = \mathcal L(\tau_\varepsilon, \tau) ,
$$

where $\mathcal L(\tau_\varepsilon, \tau)$ is the smaller root of $\lambda + \lambda^{-1} = (\tau_\varepsilon + \tau + 1)/\rho + \rho$.

The equilibrium strategy sets $\tau = (1 - \alpha) \tau_\nu$.

Complementarity lowers the weight on the private signal relative to the public signal, and it raises the persistence $\lambda$.

### Identification

By Corollary 1, aggregate outcomes depend on $\alpha$ and the precisions of idiosyncratic shocks only through their products; in the dynamic example, only through $(1 - \alpha)\tau_\nu$.

Aggregate time series cannot separate strategic complementarity from the precision of private information, and a single-agent economy with no strategic interaction and private precision $(1 - \alpha)\tau_\nu$ reproduces them.

Cross-sectional moments can separate them, because individual actions differ across economies with the same aggregate outcomes.

{ref}`sj_ex1` computes the difference.

The linear-quadratic mean field games of {doc}`intermediate:lq_mean_field_games` assign the two kinds of data the opposite roles.

There, deviations of individual outcomes from cross-sectional means contain no information about strategic interaction, and aggregate time series, combined with micro data, identify it.

### Further applications

Huo and Pedroni also apply the single-judge solution to

* comparative statics: for the best response {eq}`sj-br`, the variance of $y_t$ and its covariance with $\theta_t$ fall as $\alpha$ rises, and $\operatorname{Var}(y_t) \leq \operatorname{Var}(\bar E_t^1[\theta_t])$ when $\alpha > 0$, because $y_t = \int \tilde E_{it}[\theta_t] \, di$ is the average forecast from signals that grow noisier as $\alpha$ rises (Proposition 6),
* best responses with independent values, $y_{it} = \gamma E_{it}[\theta_{it}] + \alpha E_{it}[y_t]$, whose equilibrium Proposition 3 characterizes; when $\gamma = 1 - \alpha$ and agents observe their own $\theta_{it}$, the aggregate action is $y_t = (1 - \alpha)\theta_t + \alpha \tilde E_t[\theta_t]$ (their eq. 21), where $\tilde E_t[\theta_t]$ is the average modified forecast of the aggregate fundamental, so incomplete information attenuates general-equilibrium effects (Proposition 6),
* agents who choose several actions with a matrix of complementarities, where the strategy is a combination of single-agent forecasts with different modified signals (Proposition 4),
* network games with heterogeneous payoffs and information, where equilibrium actions are weighted averages of forecasts of the fundamental from different modified signals (Theorem 2); in a ring network, one poorly informed agent dampens the responses of all others, a pattern that they compare to the "tyranny of the least informed", and
* the social value of public information, where they use the Kalman recursion to compute welfare along transition paths.

On the last application, they write (p. 529):

> In a static setting, Morris and Shin (2002) proves that increasing the precision of public information can be detrimental to social welfare. We first extend this finding to dynamic information when comparing steady-state welfare. The result is actually strengthened in the sense that a more persistent fundamental leads to a wider range of public information precision levels for which more precise information can be detrimental. However, we also show that comparing steady states can be misleading since welfare can be improved for quite a long time during the transition before decreasing toward a lower level in the new steady state.

## Forward-looking complementarity

Huo and Pedroni (Section VI.B) study a best response that depends on the expected future aggregate action,

$$
y_{it} = \gamma E_{it}[\theta_t] + \alpha E_{it}[y_t] + \beta E_{it}[y_{t+1}], \qquad \gamma = 1 - \alpha - \rho \beta ,
$$

where the normalization of $\gamma$ makes $y_t = \theta_t$ under full information.

With an AR(1) fundamental, a public signal with precision $\tau_\varepsilon$, and a private signal with precision $\tau_\nu$, their Proposition 8 shows that, if $|\beta/(1 - \alpha)| < 1$, the equilibrium strategy is the single-agent forecast with private precision

$$
\tilde \tau_\nu = (1 - \alpha - \tilde \lambda \beta) \tau_\nu ,
$$

where $\tilde \lambda = \mathcal L(\tau_\varepsilon, \tilde \tau_\nu)$.

The discount on private information now depends on the persistence $\tilde \lambda$ of the equilibrium, so a scalar fixed point determines it.

Huo and Pedroni give an example with backward-looking complementarity (in their online appendix) in which no single-agent solution of this form holds, and they state that the result may fail when the fundamental follows a more complicated process.

{ref}`sj_ex3` checks Proposition 8 against a brute-force computation.

## Endogenous information

Huo and Pedroni (Section V) allow signals to depend on the aggregate action,

$$
x_{it} = M(L) \zeta_{it} + p(L) y_t .
$$

An equilibrium is a strategy and a law of motion $y_t = \mathcal H(L)' \eta_t$ such that the strategy solves the agent's problem when the signals are generated by $\mathcal H(L)$, and the strategy aggregates to $\mathcal H(L)$.

Given $\mathcal H(L)$, the signals are an exogenous process from each agent's point of view, so Theorem 1 applies: the equilibrium strategy solves the single-agent problem for the $\alpha$-modified version of the signal process that $\mathcal H(L)$ implies (Proposition 7).

The law of motion $\mathcal H(L)$ itself still solves a fixed-point problem.

Agents use a perceived law of motion $\mathcal H(L)$ to interpret their signals, their strategies aggregate to an actual law of motion, and an equilibrium equates the two, the fixed point that defines a rational expectations equilibrium in {doc}`intermediate:rational_expectations`.

Huo and Pedroni (p. 554) describe the computation:

> When computing these types of models, obtaining the signal process requires a recursive algorithm that solves an exogenous information equilibrium in each iteration.

They add (p. 554, n. 33) that "Proposition 7 does not establish the existence of an equilibrium, but a property that an equilibrium must satisfy if it exists."

Huo and Pedroni also note (p. 539, n. 16): "With endogenous information, the uniqueness is no longer guaranteed. The online Appendix provides an example with multiple linear equilibria."

{cite:t}`HuoTakayama2025` (Proposition 10) prove that in a simple economy of this kind the law of motion never has a finite-state representation.

The next lecture, {doc}`algebraic_equilibria`, describes the method of {cite:t}`Huo2026algebraic`, which shows that the fixed point is an algebraic function of the lag operator and computes it.

## Exercises

```{exercise}
:label: sj_ex1

Take the dynamic example with $\rho = 0.95$.

1. Compare two economies: one with $\alpha = 0.8$ and $\tau_\nu = 0.25$, and one with $\alpha = 0$ and $\tau_\nu = 0.05$.
   Show that their aggregate impulse responses are identical.
1. In each economy, compute the cross-sectional variance of actions, $\operatorname{Var}(y_{it} - y_t)$.
1. Explain how an econometrician with panel data on individual actions could tell the two economies apart.
```

```{solution-start} sj_ex1
:class: dropdown
```

The two economies have the same $(1 - \alpha)\tau_\nu = 0.05$, so the single-judge solution predicts the same aggregate response.

To check the prediction without using it, compute each economy's aggregate response from its own higher-order expectations.

In the economy with $\alpha = 0.8$, the aggregate action is $(1 - \alpha) \sum_k \alpha^k \bar E_t^{k+1}[\theta_t]$ with private noise variance $4$; in the economy with $\alpha = 0$, it is the average first-order expectation with private noise variance $20$.

```{code-cell} ipython3
ρ_e, n_e = 0.95, 800
y_strategic = (1 - 0.8) * sum(0.8**k * f for k, f in
                              enumerate(higher_order_expectations(ρ_e, 4.0, K=150, n=n_e)))
y_single_agent = average_expectation(ρ_e**np.arange(n_e), ρ_e, 20.0)
print("max |difference| between the aggregate responses:",
      np.max(np.abs(y_strategic - y_single_agent)))
```

An agent's deviation from the average is $y_{it} - y_t = \frac{\tilde \phi}{1 - \tilde \lambda L} \nu_{it}$, because the agent applies the rule $\tilde \phi/(1 - \tilde \lambda L)$ to its actual signal.

Its variance is $\tilde \phi^2 \tau_\nu^{-1}/(1 - \tilde \lambda^2)$.

```{code-cell} ipython3
for α_e, τ_e in [(0.8, 0.25), (0.0, 0.05)]:
    λ_e = kalman_root(ρ_e, 1 / ((1 - α_e) * τ_e))
    φ_e = 1 - λ_e / ρ_e
    dispersion = φ_e**2 / τ_e / (1 - λ_e**2)
    print(f"α = {α_e}, τ_ν = {τ_e}:  Var(y_it - y_t) = {dispersion:.4f}")
```

The aggregate responses coincide.

The cross-sectional variance of actions is five times larger in the economy without strategic interaction, because its agents apply the same rule to signals whose noise variance is five times larger.

Panel data on individual actions, or on individual forecasts as in surveys of forecasters, therefore identify $\alpha$ and $\tau_\nu$ separately.

```{solution-end}
```

```{exercise}
:label: sj_ex2

Theorem 1 holds for persistent noise and for signals that mix aggregate and idiosyncratic shocks.

Let $\theta_t = 0.8\,\theta_{t-1} + \eta_t$, and let agent $i$ see

$$
x_{1it} = \theta_t + c_t, \qquad x_{2it} = \theta_t + n_{it},
$$

where $c_t = 0.5\, c_{t-1} + \xi_t$ is a persistent aggregate noise and $n_{it} = 0.7\, n_{i,t-1} + u_{it}$ is a persistent idiosyncratic noise, with $\operatorname{Var}(\eta_t) = \operatorname{Var}(\xi_t) = 1$, $\operatorname{Var}(u_{it}) = 1.5^2$, and $\alpha = 0.6$.

1. Use `single_judge_gain` and `aggregate_response` to compute the responses of $y_t$ to $\eta_t$ and to $\xi_t$.
1. Compute the equilibrium by brute force.
   Truncate the law of motion at $N = 80$ lags, $y_t = \sum_{j<N} (g_{\eta j} \eta_{t-j} + g_{\xi j} \xi_{t-j})$, let each agent filter a state that contains the lags of $\eta$ and $\xi$ and its own $n_{it}$, set $y_{it} = E_{it}[(1-\alpha)\theta_t + \alpha y_t]$, and iterate on $(g_\eta, g_\xi)$ until it reproduces itself.
1. Compare the two answers.
```

```{solution-start} sj_ex2
:class: dropdown
```

The single-agent state is $s_{it} = (\theta_t, c_t, n_{it})$, and $x_{2it}$ is the only place where an idiosyncratic shock enters.

```{code-cell} ipython3
ρ1, ρ2, ρ3, α2, σ_u = 0.8, 0.5, 0.7, 0.6, 1.5
F2 = np.diag([ρ1, ρ2, ρ3])
H2 = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
G2 = np.array([1.0, 0.0, 0.0])
K2 = single_judge_gain(F2, H2, np.diag([1.0, 1.0, 0.0]), np.diag([0.0, 0.0, σ_u**2]),
                       np.zeros((2, 2)), np.zeros((2, 2)), α2)
T2 = 40
y_η = aggregate_response(F2, H2, G2, K2, np.array([1.0, 0.0, 0.0]), T2)
y_ξ = aggregate_response(F2, H2, G2, K2, np.array([0.0, 1.0, 0.0]), T2)
```

For the brute-force computation, the state is $(\eta_t, \ldots, \eta_{t-N+1}, \xi_t, \ldots, \xi_{t-N+1}, n_{it})$, and the agent's target is $(1-\alpha)\theta_t + \alpha y_t$.

```{code-cell} ipython3
N2 = 80
dim = 2 * N2 + 1
F_b = np.zeros((dim, dim))
F_b[1:N2, :N2 - 1] = np.eye(N2 - 1)
F_b[N2 + 1:2 * N2, N2:2 * N2 - 1] = np.eye(N2 - 1)
F_b[-1, -1] = ρ3
Q_b = np.zeros((dim, dim))
Q_b[0, 0], Q_b[N2, N2], Q_b[-1, -1] = 1.0, 1.0, σ_u**2
θ_row = np.concatenate([ρ1**np.arange(N2), np.zeros(N2), [0.0]])
c_row = np.concatenate([np.zeros(N2), ρ2**np.arange(N2), [0.0]])
H_b = np.vstack([θ_row + c_row, θ_row + np.eye(dim)[-1]])

K_b, _ = steady_state_kalman(F_b, Q_b, H_b, np.zeros((2, 2)))   # signals are exogenous
g_η, g_ξ = 0.3 * ρ1**np.arange(N2), np.zeros(N2)
for _ in range(2000):
    w = (1 - α2) * θ_row + α2 * np.concatenate([g_η, g_ξ, [0.0]])
    new = []
    for first in (0, N2):                       # η_0 = 1, then ξ_0 = 1
        m, resp = np.zeros(dim), np.zeros(N2)
        for t in range(N2):
            s = np.eye(dim)[first + t]
            m_pred = F_b @ m
            m = m_pred + K_b @ (H_b @ s - H_b @ m_pred)
            resp[t] = w @ m
        new.append(resp)
    change = max(np.max(np.abs(new[0] - g_η)), np.max(np.abs(new[1] - g_ξ)))
    g_η, g_ξ = 0.5 * g_η + 0.5 * new[0], 0.5 * g_ξ + 0.5 * new[1]
    if change < 1e-10:
        break

print("max difference, response to η:", np.max(np.abs(g_η[:T2] - y_η)))
print("max difference, response to ξ:", np.max(np.abs(g_ξ[:T2] - y_ξ)))
```

The single-agent Kalman filter with a three-dimensional state reproduces the brute-force equilibrium, which needs a 161-dimensional state and a fixed-point iteration.

The modification divides the variance of $u_{it}$ by $1 - \alpha$ and leaves the variances of $\eta_t$ and $\xi_t$ alone, even though $\xi_t$ is noise.

The modification depends on whether a shock is common, not on whether it is informative about $\theta_t$.

```{solution-end}
```

```{exercise}
:label: sj_ex3

Take the forward-looking best response with $\rho = 0.9$, $\alpha = 0.5$, $\beta = 0.3$, $\tau_\varepsilon = 0.5$, and $\tau_\nu = 1$.

1. Solve the fixed point $\tilde \lambda = \mathcal L(\tau_\varepsilon, (1 - \alpha - \tilde \lambda \beta)\tau_\nu)$ and compute the aggregate responses to $\eta_t$ and to the public noise $\varepsilon_t$ that Proposition 8 implies.
1. Check the answer by brute force: truncate $y_t$ at 120 lags of $\eta$ and $\varepsilon$, use $E_{it}[y_{t+1}] = \sum_{j \geq 1} (g_{\eta j} E_{it}[\eta_{t+1-j}] + g_{\varepsilon j} E_{it}[\varepsilon_{t+1-j}])$, and iterate.
```

```{solution-start} sj_ex3
:class: dropdown
```

Averaging the strategy across agents replaces $x_{it}$ by $\theta_t$, so the aggregate responses are $\frac{\tilde\lambda (\tau_\varepsilon + \tilde \tau_\nu)}{\rho(1 - \rho\tilde\lambda)} \frac{1}{1 - \tilde \lambda L}\theta_t$ and $\frac{\tilde\lambda \tau_\varepsilon}{\rho(1 - \rho\tilde\lambda)} \frac{1}{1 - \tilde \lambda L}\varepsilon_t$.

```{code-cell} ipython3
ρ_f, α_f, β_f, τ_ε_f, τ_ν_f = 0.9, 0.5, 0.3, 0.5, 1.0
γ_f = 1 - α_f - ρ_f * β_f

def root_L(τ_pub, τ_priv):
    "Smaller root λ for public and private precisions, via kalman_root."
    return kalman_root(ρ_f, 1 / (τ_pub + τ_priv))


λ_f = brentq(lambda l: l - root_L(τ_ε_f, (1 - α_f - l * β_f) * τ_ν_f), 1e-9, ρ_f - 1e-9)
τ_ν_tilde = (1 - α_f - λ_f * β_f) * τ_ν_f
scale = λ_f / (ρ_f * (1 - ρ_f * λ_f))
N3 = 120
irf_η = scale * (τ_ε_f + τ_ν_tilde) * lfilter([1.0], np.convolve([1, -λ_f], [1, -ρ_f]),
                                             np.r_[1.0, np.zeros(N3 - 1)])
irf_ε = scale * τ_ε_f * λ_f**np.arange(N3)
print(f"λ̃ = {λ_f:.6f},  τ̃_ν = {τ_ν_tilde:.6f}")
```

For the brute-force computation, the state holds 120 lags of $\eta$ and of $\varepsilon$, the public signal $Z_t = \theta_t + \varepsilon_t$ has no measurement noise, and the private signal has idiosyncratic measurement noise with variance $\tau_\nu^{-1}$.

```{code-cell} ipython3
dim3 = 2 * N3
F3 = np.zeros((dim3, dim3))
F3[1:N3, :N3 - 1] = np.eye(N3 - 1)
F3[N3 + 1:, N3:-1] = np.eye(N3 - 1)
Q3 = np.zeros((dim3, dim3))
Q3[0, 0], Q3[N3, N3] = 1.0, 1 / τ_ε_f
θ_row3 = np.concatenate([ρ_f**np.arange(N3), np.zeros(N3)])
H3 = np.vstack([θ_row3 + np.eye(dim3)[N3], θ_row3])
R3 = np.diag([0.0, 1 / τ_ν_f])

K3, _ = steady_state_kalman(F3, Q3, H3, R3)   # signals are exogenous
g_η3, g_ε3 = 0.3 * ρ_f**np.arange(N3), np.zeros(N3)
for _ in range(3000):
    g3 = np.concatenate([g_η3, g_ε3])
    lead = np.concatenate([g_η3[1:], [0.0], g_ε3[1:], [0.0]])
    w3 = γ_f * θ_row3 + α_f * g3 + β_f * lead
    new = []
    for first in (0, N3):
        m, resp = np.zeros(dim3), np.zeros(N3)
        for t in range(N3):
            s = np.eye(dim3)[first + t]
            m_pred = F3 @ m
            m = m_pred + K3 @ (H3 @ s - H3 @ m_pred)
            resp[t] = w3 @ m
        new.append(resp)
    change = max(np.max(np.abs(new[0] - g_η3)), np.max(np.abs(new[1] - g_ε3)))
    g_η3, g_ε3 = 0.5 * g_η3 + 0.5 * new[0], 0.5 * g_ε3 + 0.5 * new[1]
    if change < 1e-11:
        break

print("max difference, response to η:", np.max(np.abs(g_η3[:40] - irf_η[:40])))
print("max difference, response to ε:", np.max(np.abs(g_ε3[:40] - irf_ε[:40])))
```

The brute-force equilibrium matches Proposition 8.

The private precision is multiplied by $1 - \alpha - \tilde\lambda\beta = 0.385$, not by the factor $1 - \alpha = 0.5$ that a static beauty contest with the same $\alpha$ implies.

Huo and Pedroni (p. 529) explain: "Because of the forward-looking behavior, the required discounting of private signals is not simply the degree of strategic complementarity anymore but also hinges on the details of the information structure."

```{solution-end}
```
