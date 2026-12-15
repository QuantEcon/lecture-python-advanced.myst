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

(algebraic_equilibria)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Algebraic Equilibria with Endogenous Information

```{contents} Contents
:depth: 2
```

## Overview

The lecture {doc}`knowing_forecasts_of_others` studies a version of a model of {cite:t}`townsend` in which firms in two industries want to forecast a hidden demand shock.

A firm sees a noisy signal of the shock and the price in the other industry.

That price reveals the signal that firms in the other industry see, so firms in effect pool their information and share a common forecast, and the equilibrium has a low-dimensional state, as {cite:t}`Pearlman_Sargent2005` showed.

Townsend wanted to study economies in which prices do not reveal what others know.

In such an economy, a decision maker who wants to forecast an aggregate outcome must forecast the forecasts of others.

Those forecasts depend on the entire history of each decision maker's private signals, and an endogenous price that decision makers use to forecast depends on those forecasts.

Townsend concluded that such an equilibrium requires an infinite-dimensional state.

He computed an approximating equilibrium in which the hidden shock becomes public after a fixed number of periods.

{cite:t}`sargent91_equilibrium` posited that an equilibrium law of motion could be represented as a vector autoregressive moving average process, that is, as a matrix of ratios of polynomials in the lag operator $L$, and computed low-order ARMA laws of motion that approximately reproduce themselves.

As {doc}`knowing_forecasts_of_others` recounts, {cite:t}`kasa` worked in the frequency domain and showed how to find the orders of the numerator and denominator polynomials.

Later papers proved that in many such environments no finite-order ARMA representation exists, among them {cite:t}`MakarovRytchkov2012`, {cite:t}`HuoTakayama2025`, {cite:t}`HuoPedroni2023`, and {cite:t}`ChahrourJurado2025`.

{cite:t}`Huo2026algebraic` describes what an equilibrium law of motion is when it is not a ratio of polynomials in $L$:

> We show that equilibrium laws of motion are algebraic functions: they satisfy explicit polynomial equations, although they need not be rational functions. Our method yields a finite-dimensional equilibrium characterization even when its dynamics in the time domain do not admit a finite-order ARMA representation.

A rational transfer function $g(z)$ solves a linear equation $f_1(z) g(z) + f_0(z) = 0$ whose coefficients $f_0(z)$ and $f_1(z)$ are polynomials in $z$.

An algebraic transfer function solves a polynomial equation $f_n(z) g(z)^n + \cdots + f_1(z) g(z) + f_0(z) = 0$ of some degree $n \geq 1$ in $g$, with coefficients $f_k(z)$ that are polynomials in $z$.

Huo shows that when $m$ aggregate shocks drive the economy, each equilibrium transfer function solves such an equation with $n \leq m + 2$.

The coefficients $f_k(z)$ depend on the model's primitives and on finitely many unknown constants.

The constants are typically unconditional moments of equilibrium outcomes, and they solve a finite system of equations.

In this lecture we

* describe rational and algebraic transfer functions,
* derive Huo's characterization step by step in a beauty-contest economy in which agents see a noisy signal of the aggregate action,
* compute the equilibrium of that economy and check it against a brute-force time-domain computation,
* describe what an algebraic transfer function implies about impulse response coefficients,
* state Huo's general characterization,
* describe Huo's applications to comparative statics, to Townsend's industry equilibrium, to asset prices, and to multiple equilibria, and
* relate Huo's results to earlier work.

The preceding lecture, {doc}`single_judge`, studies dynamic beauty contests with exogenous signals, where the equilibrium is rational even though higher-order expectations matter, and its last section describes what changes when signals are endogenous.

This lecture follows Huo's notation: it writes $a$ for actions and $u$ for private noise where {doc}`single_judge` writes $y$ and $\nu$, and here $\varepsilon_{it}$ denotes the idiosyncratic noise in the endogenous signal, not public noise.

The lecture draws on tools from {doc}`classical_filtering`, especially the Wiener–Kolmogorov formulas and the annihilation operator, and on the Kalman filter of {doc}`intermediate:kalman`.

We use the following imports.

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
import mpmath as mp
from scipy.optimize import fsolve
from scipy.signal import lfilter
from scipy.special import binom
```

## Rational and algebraic transfer functions

Let $\eta_t$ be a serially uncorrelated shock with unit variance, and let

$$
a_t = g(L) \eta_t = \sum_{j=0}^\infty g_j \eta_{t-j}, \qquad g(z) = \sum_{j=0}^\infty g_j z^j .
$$

We call $g(z)$ the **transfer function** from $\eta_t$ to $a_t$.

The coefficients $g_j$ form the impulse response of $a_t$ to $\eta_t$.

When the impulse response is square summable, $g(z)$ is analytic inside the unit circle.

The transfer function $g(z)$ is **rational** if $g(z) = -f_0(z)/f_1(z)$ for polynomials $f_0(z)$ and $f_1(z)$.

Then $f_1(L) a_t = -f_0(L) \eta_t$, an ARMA process of the form {eq}`arma_lag1` in {doc}`arma`, and $a_t$ has a finite-dimensional linear state-space representation.

For large $j$, the impulse response of a rational $g$ satisfies the constant-coefficient difference equation $f_1(L) g_j = 0$, so it is a finite sum of terms $p_k(j) \mu_k^j$, where the $\mu_k^{-1}$ are zeros of $f_1(z)$ and the $p_k(j)$ are polynomials in $j$.

The transfer function $g(z)$ is **algebraic of degree $n$** if it solves

$$
f_n(z) g(z)^n + f_{n-1}(z) g(z)^{n-1} + \cdots + f_1(z) g(z) + f_0(z) = 0
$$

for polynomials or rational functions $f_k(z)$, and if it solves no such equation of lower degree.

A rational function is algebraic of degree one.

An algebraic function of degree $n \geq 2$ is not rational.

{cite:t}`Huo2026algebraic` (p. 3) states the distinction:

> A rational transfer function describes a process that can be represented by a finite linear state-space system. A non-rational algebraic function does not have such a representation, even though a polynomial equation with finitely many coefficients describes it exactly. This distinction explains how an economy can require infinitely many states while retaining a tractable analytical structure. It also explains why a finite-ARMA approximation can provide a highly accurate yet not exact solution.

A polynomial equation of degree $n$ in $g$ has $n$ roots for each $z$.

These roots form $n$ **branches**, functions of $z$ that can collide at isolated points.

A collision at which a branch cannot be continued analytically is a **branch point**.

An equilibrium transfer function must be one branch that is analytic inside the unit circle.

The equilibrium conditions select that branch.

(ae_example)=
## A beauty contest with an endogenous signal

{cite:t}`Huo2026algebraic` builds his method on an example from Section 5.1 of {cite:t}`HuoTakayama2025`.

The example adds a noisy signal of the aggregate action to a dynamic version of the beauty contest of {cite:t}`MorrisShin2002` and {cite:t}`Woodford2003imperfect`.

### The economy

A continuum of agents indexed by $i \in [0, 1]$ lives in discrete time.

An aggregate fundamental $\theta_t$ follows

$$
\theta_t = \rho \theta_{t-1} + \eta_t = \frac{1}{1 - \rho L} \eta_t, \qquad \eta_t \sim {\mathcal N}(0, 1), \quad \rho \in (0, 1) .
$$

Each period, agent $i$ chooses an action $a_{it}$ according to the best response

```{math}
:label: ae-br

a_{it} = (1 - \alpha) E_{it} [\theta_t] + \alpha E_{it} [a_t], \qquad a_t = \int_0^1 a_{it} \, di ,
```

where $E_{it}$ is the expectation conditional on agent $i$'s information at $t$ and $\alpha \in (-1, 1)$ measures strategic complementarity.

Agent $i$ sees the histories of two signals,

```{math}
:label: ae-signals

\begin{aligned}
x_{1it} & = \eta_t + u_{it}, & u_{it} & \sim {\mathcal N}(0, \tau_u^{-1}), \\
x_{2it} & = a_t + \varepsilon_{it}, & \varepsilon_{it} & \sim {\mathcal N}(0, \tau_\varepsilon^{-1}),
\end{aligned}
```

where the noises $u_{it}$ and $\varepsilon_{it}$ are independent across agents and over time and average to zero across agents.

The signal $x_{1it}$ is a noisy signal of the innovation to the fundamental.

The signal $x_{2it}$ is a noisy signal of the aggregate action.

The precision $\tau_\varepsilon$ of the second signal is exogenous, but its information about $\eta_t, \eta_{t-1}, \ldots$ depends on how the aggregate action responds to those shocks, and that response is an equilibrium outcome.

An equilibrium is a pair of one-sided lag distributions $k_1(L), k_2(L)$ and a law of motion $a_t = g(L)\eta_t$ such that

* the strategy $a_{it} = k_1(L) x_{1it} + k_2(L) x_{2it}$ solves {eq}`ae-br` when $x_{2it}$ is generated by $a_t = g(L) \eta_t$, and
* averaging the strategy across agents gives back the law of motion $a_t = g(L) \eta_t$.

Each agent takes the law of motion of $a_t$ as given, as in the big $Y$, little $y$ device of {doc}`intermediate:rational_expectations`.

The first condition treats $g(L)$ as a perceived law of motion that agents use to interpret $x_{2it}$, and the second equates it to the actual law of motion that their strategies generate, the fixed point that defines a rational expectations equilibrium in that lecture.

We restrict attention to linear equilibria with square-summable $g$, $k_1$, and $k_2$.

### Exogenous information

Suppose first that agents see only $x_{1it}$.

Because the $\eta_t$'s are independent, the history $x_{1i,t-j}$, $j \geq 1$, contains no information about $\eta_t$, so agent $i$ learns about each innovation $\eta_{t-j}$ only from $x_{1i,t-j}$.

The equilibrium then reduces to a sequence of static beauty contests, one for each innovation, and

```{math}
:label: ae-exog

a_t = \chi \theta_t, \qquad \chi = \frac{(1 - \alpha) \tau_u}{1 + (1 - \alpha) \tau_u} .
```

The aggregate action is a dampened copy of the fundamental, and its transfer function $\chi/(1 - \rho z)$ is rational.

### Rational guesses fail

With the endogenous signal $x_{2it}$, the aggregate action $a_t$ contains information about all past innovations, so inferences about different innovations become linked.

{cite:t}`HuoTakayama2025` (Proposition 10) prove that in this economy the aggregate action never has a finite-state representation.

{cite:t}`Huo2026algebraic` (p. 6) describes the reason:

> Intuitively, under a guess-and-verify approach, any conjectured rational form for the equilibrium process generates an actual law of motion represented by a different rational function. Hence, the conjecture-to-outcome mapping has no fixed point within the class of rational functions.

{cite:t}`HuoTakayama2025` (p. 3168) locate the source of the difficulty:

> It is important to note that the infinite-state result is not due to higher-order expectations per se. If the perceived law of motion for $a_t$ follows a finite-order process, Theorem 1 implies the actual law of motion also follows a finite-order process, despite the dependence on higher-order expectations. With endogenous information, the additional complication lies in that the signal process itself cannot be represented as a finite-order process.

{cite:t}`Huo2026algebraic` (pp. 1–2) describes the obstacle that the endogenous signal creates for the usual frequency-domain method:

> The main hurdle is that the equilibrium law of motion determines both the object agents wish to forecast and the information available to forecast it. With exogenous information, the covariance structure of signals is known, and its spectral factorization provides a convenient route to the optimal forecasting rule. With endogenous information, this covariance structure depends on the unknown equilibrium process, so the factorization must itself be determined as part of the equilibrium.

Huo proceeds in four steps.

### Step 1: Wiener–Hopf conditions

Averaging the strategy $a_{it} = k_1(L) x_{1it} + k_2(L) x_{2it}$ across agents gives $a_t = k_1(L) \eta_t + k_2(L) a_t$, so

```{math}
:label: ae-agg

g(z) = k_1(z) + k_2(z) g(z) .
```

Agent $i$ wants to forecast the target $d_t = (1-\alpha)\theta_t + \alpha a_t$.

The forecast error is

$$
d_t - a_{it} = (1 - \alpha) \left[ \frac{1}{1 - \rho L} - g(L) \right] \eta_t - k_1(L) u_{it} - k_2(L) \varepsilon_{it} ,
$$

because the common part of $a_{it}$ is $g(L) \eta_t$ and $d_t - g(L)\eta_t = (1-\alpha)[(1 - \rho L)^{-1} - g(L)]\eta_t$.

Optimal inference requires the forecast error to be orthogonal to $x_{1i,t-j}$ and $x_{2i,t-j}$ for all $j \geq 0$.

For one-sided $f(L)$ and $h(L)$, the generating function of the covariances $E[f(L)\eta_t \cdot h(L)\eta_{t-j}]$, $j \in {\mathbb Z}$, is $f(z) h(z^{-1})$.

The annihilation operator $[\, \cdot \,]_+$ of {doc}`classical_filtering` deletes negative powers of $z$.

The orthogonality conditions are therefore the causal Wiener–Hopf equations

$$
\begin{aligned}
\left[ (1 - \alpha) \left( \frac{1}{1 - \rho z} - g(z) \right) - \tau_u^{-1} k_1(z) \right]_+ & = 0, \\
\left[ (1 - \alpha) \left( \frac{1}{1 - \rho z} - g(z) \right) g(z^{-1}) - \tau_\varepsilon^{-1} k_2(z) \right]_+ & = 0 .
\end{aligned}
$$

Written in the time domain, each equation becomes a sequence of equations in covariances, one for each lag $j \geq 0$.

{doc}`intermediate:info_projection` writes the Wiener–Hopf equations that way for a single signal that follows an MA(1) process, and solves them with a spectral factor whose root solves a quadratic like the one that determines $\lambda$ in {doc}`single_judge`.

The first bracket contains only nonnegative powers of $z$, so

$$
k_1(z) = (1 - \alpha) \tau_u \left( \frac{1}{1 - \rho z} - g(z) \right) .
$$

The second bracket contains the reflection $g(z^{-1})$, a series in negative powers of $z$.

Direct calculation evaluates the causal part of a product of a rational function and a reflection:

$$
\left[ \frac{g(z^{-1})}{1 - \rho z} \right]_+ = \sum_{h=0}^\infty \left( \sum_{j=0}^\infty g_j \rho^{j+h} \right) z^h = \frac{g(\rho)}{1 - \rho z} .
$$

The unknown function $g$ enters this rational function only through its value $g(\rho)$ at one point.

Since $\theta_t = \sum_j \rho^j \eta_{t-j}$, the constant $g(\rho) = \sum_j g_j \rho^j$ equals $\operatorname{Cov}(a_t, \theta_t)$.

The remaining term is the causal part of the autocovariance generating function of $a_t$,

$$
c(z) = [ g(z) g(z^{-1}) ]_+ = \sum_{j=0}^\infty c_j z^j, \qquad c_j = E[a_t a_{t-j}] .
$$

The second Wiener–Hopf equation therefore gives

$$
k_2(z) = (1 - \alpha) \tau_\varepsilon \left( \frac{g(\rho)}{1 - \rho z} - c(z) \right) .
$$

These $k_1$ and $k_2$ are the Wiener–Hopf solutions of a single agent who forecasts $\theta_t$ alone with noise precisions $(1-\alpha)\tau_u$ and $(1-\alpha)\tau_\varepsilon$, as the endogenous-information section of {doc}`single_judge` says they must be, given $g$.

Substituting $k_1$ and $k_2$ into the aggregation condition {eq}`ae-agg` and dividing by $(1-\alpha)\tau_\varepsilon$ gives the first part of Huo's Lemma 2.1:

```{math}
:label: ae-qg

q(z) g(z) = \frac{\tau_u / \tau_\varepsilon}{1 - \rho z}, \qquad q(z) \equiv c(z) + b - \frac{g(\rho)}{1 - \rho z}, \qquad b \equiv \frac{1 + (1 - \alpha) \tau_u}{(1 - \alpha) \tau_\varepsilon} .
```

The second part restates the definition of $c(z)$: because $g(z) g(z^{-1})$ is symmetric in $z$ and $z^{-1}$,

```{math}
:label: ae-cc

c(z) + c(z^{-1}) = g(z) g(z^{-1}) + c_0 ,
```

where $c_0 = \operatorname{Var}(a_t)$.

Equations {eq}`ae-qg` and {eq}`ae-cc` are two equations in two unknown functions, $g(z)$ and $c(z)$.

With exogenous information, one would factor the spectral density matrix of the signals as $\Sigma_{xx}(z) = \Gamma(z) \Gamma(z^{-1})'$, with $\Gamma(z)$ causal and invertible, and apply the Wiener–Kolmogorov formula

$$
k(z) = \left[ \Sigma_{dx}(z) \Gamma'(z^{-1})^{-1} \right]_+ \Gamma(z)^{-1} .
$$

When the signals have a state-space representation, the steady-state Kalman filter delivers the factor $\Gamma(z)$, as the spectral factorization identity of {doc}`intermediate:kalman_filter_var` shows.

The cross-spectrum $\Sigma_{dx}$ still contains $g$, because the target $d_t$ contains $\alpha a_t$, but the resulting fixed-point condition is linear in $g$ with rational coefficients, so the equilibrium is rational.

With the endogenous signal, $\Sigma_{xx}(z)$ contains $g(z) g(z^{-1})$, and factoring it requires knowing $g$, or imposing structure on it, in advance.

Huo avoids factoring it.

### Step 2: a reflection invariant

Huo eliminates the reflections $g(z^{-1})$ and $q(z^{-1})$ by constructing a function that is unchanged when $z$ is replaced by $z^{-1}$.

Define

```{math}
:label: ae-invariant

\mathcal I(z) = q(z) q(z^{-1}) - \frac{\tau_u / \tau_\varepsilon}{1 - \rho z^{-1}} g(z) - \frac{\tau_u / \tau_\varepsilon}{1 - \rho z} g(z^{-1}) .
```

By construction, $\mathcal I(z) = \mathcal I(z^{-1})$.

Adding $q(z)$ and $q(z^{-1})$ and using {eq}`ae-cc` gives

```{math}
:label: ae-qq

q(z) + q(z^{-1}) = g(z) g(z^{-1}) + r(z), \qquad r(z) = c_0 + 2b - g(\rho) \left( \frac{1}{1 - \rho z} + \frac{1}{1 - \rho z^{-1}} \right) .
```

The function $r(z)$ is rational and contains two unknown constants, $c_0$ and $g(\rho)$.

Substitute $q(z^{-1}) = g(z) g(z^{-1}) + r(z) - q(z)$ into {eq}`ae-invariant`, and use {eq}`ae-qg` to replace $q(z) g(z)$ by $(\tau_u/\tau_\varepsilon)/(1-\rho z)$.

The terms in $g(z^{-1})$ cancel, and

```{math}
:label: ae-invariant2

\mathcal I(z) = - q(z)^2 + q(z) r(z) - \frac{\tau_u / \tau_\varepsilon}{1 - \rho z^{-1}} g(z) .
```

Representation {eq}`ae-invariant2` contains no reflected unknown functions.

Because $q(z)$ and $g(z)$ are analytic inside the unit circle, {eq}`ae-invariant2` shows that inside the unit circle $\mathcal I(z)$ has only a simple pole at $z = \rho$, which comes from $r(z)$ and from $(1 - \rho z^{-1})^{-1} = z/(z - \rho)$.

By the symmetry $\mathcal I(z) = \mathcal I(z^{-1})$, outside the unit circle $\mathcal I(z)$ has only a simple pole at $z = \rho^{-1}$.

Multiply by $T(z) \equiv (1 - \rho z)(1 - \rho z^{-1})$ to remove both poles.

Inside the unit circle, the Laurent expansion of $T(z) \mathcal I(z)$ has no power of $z$ below $z^{-1}$, because $T(z)$ contributes $z^{-1}$.

The function $T(z) \mathcal I(z)$ is symmetric in $z$ and $z^{-1}$, so in its Laurent expansion on the unit circle the coefficients on $z^j$ and $z^{-j}$ are equal, and the expansion therefore has no power above $z^{1}$.

Huo's proof uses the square summability of $g$ and $q$ on the unit circle to make this argument rigorous.

Huo's Lemma 2.2 concludes that $\mathcal I(z)$ is a rational function of a known form,

```{math}
:label: ae-lemma22

\mathcal I(z) = \frac{s_0 + s_1 (z + z^{-1})}{(1 - \rho z)(1 - \rho z^{-1})} ,
```

with coefficients

$$
s_1 = - \rho \frac{\tau_u}{\tau_\varepsilon} \frac{b}{g(0)}, \qquad s_0 = - (\rho + \rho^{-1}) s_1 - \frac{\tau_u}{\tau_\varepsilon} \left[ 1 + (1 - \rho^2) g(\rho) \right] .
$$

The coefficient $s_1$ comes from evaluating $\mathcal I(0) = -s_1/\rho$ with {eq}`ae-invariant2`: at $z = 0$ the last term of {eq}`ae-invariant2` vanishes and $r(0) - q(0) = b$, so $\mathcal I(0) = b q(0) = b (\tau_u/\tau_\varepsilon)/g(0)$.

The coefficient $s_0$ comes from the residue of $\mathcal I(z)$ at $z = \rho$: $\lim_{z \to \rho} (1 - \rho z^{-1}) \mathcal I(z) = -g(\rho)\big[q(\rho) + \tau_u/\tau_\varepsilon\big]$, and {eq}`ae-qg` gives $q(\rho) g(\rho) = (\tau_u/\tau_\varepsilon)/(1 - \rho^2)$.

The functions $q(z)$ and $g(z)$ need not be rational, but the combination $\mathcal I(z)$ is rational and depends on only two unknown constants, $g(0)$ and $g(\rho)$.

Huo (p. 9) contrasts $\mathcal I(z)$ with an asymmetric alternative:

> To see the role of the reflection invariant, consider an alternative construction $\tilde{\mathcal I}(z) = q(z)q(1/z) - \frac{\tau_u/\tau_\varepsilon}{1-\rho z} g(1/z)$: this function can also remove the dependence on $g(1/z)$ and $q(1/z)$, but it leaves an unknown analytic remainder. The symmetry of $\mathcal I(z)$ supplies the additional restriction: its behavior outside the unit circle is determined by its behavior inside, which further implies rationality.

#### A rational combination of spectra

Huo (p. 2) traces the rationality of $\mathcal I(z)$ to a restriction that optimal inference imposes on second moments:

> The economic insight is that, although the spectrum of individual actions or the aggregate outcome may be nonrational, a particular combination of their spectra is necessarily rational.

Let $\Sigma_k(z)$ be the covariance generating function of an individual action $a_{it}$ and $\Sigma_g(z) = g(z) g(z^{-1})$ that of the aggregate action $a_t$.

The forecast error $d_t - a_{it}$ is orthogonal to $a_{i,t-j}$ for $j \geq 0$, because $a_{i,t-j}$ is a function of agent $i$'s signals at $t-j$ and earlier.

Therefore

$$
\operatorname{Cov}(a_{it}, a_{i,t-j}) - \alpha \operatorname{Cov}(a_t, a_{t-j}) = (1-\alpha) \operatorname{Cov}(\theta_t, a_{t-j}) = (1 - \alpha) \rho^j g(\rho), \qquad j \geq 0 .
$$

The first equality uses $\operatorname{Cov}(d_t - a_{it}, a_{i,t-j}) = 0$ and replaces $a_{i,t-j}$ by $a_{t-j}$ in covariances with the aggregate variables $\theta_t$ and $a_t$, because idiosyncratic noise is independent of them.

The second equality uses $\operatorname{Cov}(\theta_t, a_{t-j}) = \rho^j \operatorname{Cov}(\theta_{t-j}, a_{t-j})$.

The causal part of $\Sigma_k(z) - \alpha \Sigma_g(z)$ is therefore $(1-\alpha) g(\rho)/(1 - \rho z)$.

Both $\Sigma_k$ and $\Sigma_g$ are symmetric in $z$ and $z^{-1}$, so if $\Sigma_+(z) = (1-\alpha) g(\rho)/(1 - \rho z)$ denotes the causal part, the whole function is $\Sigma_+(z) + \Sigma_+(z^{-1}) - \Sigma_+(0)$, and Huo's Proposition 2.1 follows:

```{math}
:label: ae-spectra

\Sigma_k(z) - \alpha \Sigma_g(z) = \frac{(1 - \alpha)(1 - \rho^2) g(\rho)}{(1 - \rho z)(1 - \rho z^{-1})} .
```

The right side is $(1-\alpha)\kappa$ times the covariance generating function $1/T(z)$ of $\theta_t$, where

$$
\kappa \equiv (1 - \rho^2) g(\rho) = \frac{\operatorname{Cov}(a_t, \theta_t)}{\operatorname{Var}(\theta_t)}
$$

is the coefficient in a population regression of $a_t$ on $\theta_t$.

At each frequency, the spectral density of an individual action minus $\alpha$ times the spectral density of the aggregate action is proportional to the spectral density of the fundamental.

Neither spectral density needs to be rational for this to hold.

Huo (p. 10) shows that

$$
\mathcal I(z) = \frac{\Sigma_k(z) - \alpha \Sigma_g(z)}{(1 - \alpha)^2 \tau_\varepsilon} - \frac{\tau_u/\tau_\varepsilon}{T(z)} - b \big( b - r(z) \big) .
$$

The key step uses $k_2(z) = (1 - \alpha) \tau_\varepsilon \big( b - q(z) \big)$, which follows from the formulas for $k_2$ and $q$ in Step 1.

Substituting {eq}`ae-spectra` into this identity is another route to {eq}`ae-lemma22`.

### Step 3: a cubic equation

Equate the two representations {eq}`ae-invariant2` and {eq}`ae-lemma22` of $\mathcal I(z)$, and use {eq}`ae-qg` to replace $q(z)$ by $(\tau_u/\tau_\varepsilon)/((1 - \rho z) g(z))$.

Multiplying through by $-g(z)^2 \tau_\varepsilon / \tau_u$ gives Huo's Proposition 2.2:

```{math}
:label: ae-cubic-g

\frac{1}{1 - \rho z^{-1}} g(z)^3 + \frac{\tau_\varepsilon}{\tau_u} \frac{s_0 + s_1 (z + z^{-1})}{(1 - \rho z)(1 - \rho z^{-1})} g(z)^2 - \frac{r(z)}{1 - \rho z} g(z) + \frac{\tau_u/\tau_\varepsilon}{(1 - \rho z)^2} = 0 .
```

The coefficients of this cubic in $g(z)$ are rational functions of $z$ that contain three unknown constants, $g(0)$, $g(\rho)$, and $c_0$.

Evaluating {eq}`ae-qg` at $z = 0$ gives $c_0 + b - g(\rho) = (\tau_u/\tau_\varepsilon)/g(0)$, which expresses $\operatorname{Var}(a_t) = c_0$ in terms of $g(0)$ and $g(\rho)$, so only two constants remain: the impact response $\omega \equiv g(0)$ of $a_t$ to $\eta_t$ and the regression coefficient $\kappa = (1 - \rho^2) g(\rho)$ of {eq}`ae-spectra`.

Huo (p. 10) draws the conclusion:

> This proposition establishes that the equilibrium transfer function $g(z)$ is an algebraic function of degree three. This is a necessary condition for the equilibrium, but it has already implied that no rational function can be the equilibrium process.

A change of variables simplifies the cubic.

Let

$$
v(z) \equiv (1 - \rho z) g(z), \qquad \zeta \equiv T(z) = (1 - \rho z)(1 - \rho z^{-1}) .
$$

The function $v(z)$ is the transfer function from the fundamental to the aggregate action, $a_t = v(L) \theta_t$.

With exogenous information, $v(z) = \chi$ is a constant.

Values of $v$ at two points are the two constants: $v(0) = \omega$ and $v(\rho) = \kappa$.

Because $z + z^{-1} = (1 + \rho^2 - \zeta)/\rho$, both $r(z)$ and $\mathcal I(z)$ depend on $z$ only through $\zeta$:

$$
r(z) = \frac{\tau_u/\tau_\varepsilon}{\omega} + b - \frac{\kappa}{\zeta}, \qquad
\frac{\tau_\varepsilon}{\tau_u} \mathcal I(z) = \frac{b}{\omega} - \frac{1 + \kappa}{\zeta} .
$$

Substituting these expressions and $g = v/(1 - \rho z)$ into {eq}`ae-cubic-g`, multiplying by $\omega (1 - \rho z)^2 \zeta$, and using $b \chi = \tau_u/\tau_\varepsilon$ gives

```{math}
:label: ae-cubic

F(v, \zeta) \equiv \omega \, v (v - 1)(v - \kappa) + b \, \zeta \, (v - \omega)(v - \chi) = 0 .
```

Huo uses this form in the proof of his Proposition 2.4.

A cubic can have a rational root, so the degree alone does not establish Huo's conclusion; the form {eq}`ae-cubic` establishes it.

As a polynomial in $v$ and $\zeta$, $F$ is linear in $\zeta$, and its two coefficients $\omega v (v - 1)(v - \kappa)$ and $b (v - \omega)(v - \chi)$ have no common root when $0 < \chi < \omega < \kappa < 1$ (Proposition 2.4 below), so $F$ is irreducible.

A root $v$ of $F(\cdot, \zeta)$ therefore generates an extension of degree three of the field of rational functions of $\zeta$.

Because $\zeta = T(z)$ has degree two in $z$, the field of rational functions of $z$ is an extension of degree two of the field of rational functions of $\zeta$, and three does not divide two.

No root of $F(\cdot, T(z))$ is a rational function of $z$, so neither $v$ nor $g$ is rational.

The cubic {eq}`ae-cubic` depends on $z$ only through $\zeta = T(z)$.

On the unit circle, $z = e^{i\phi}$ and $\zeta = |1 - \rho e^{i\phi}|^2 = 1 - 2 \rho \cos \phi + \rho^2$ is the reciprocal of the spectral density of $\theta_t$ at frequency $\phi$, the AR(1) spectral density {eq}`ar1_sd_ed` of {doc}`arma` with $\sigma = 1$ and autoregressive coefficient $\rho$.

The value of $v$ at frequency $\phi$ is a root of a cubic whose coefficients depend on the spectral density of the fundamental at $\phi$ and on two constants $\omega$ and $\kappa$.

The cubic {eq}`ae-cubic` also displays three limits.

* As $\tau_\varepsilon \to 0$, $b \to \infty$, and for each $\zeta \neq 0$ two roots of $F(\cdot, \zeta)$ approach $\omega$ and $\chi$ while the third diverges, and $\omega \to \chi$; the equilibrium is $v = \chi$, as in {eq}`ae-exog`.
* At $z = \rho$, $\zeta = 0$, and the roots are $0$, $\kappa$, and $1$; the equilibrium branch passes through $v(\rho) = \kappa$.
* As $z \to 0$, $|\zeta| \to \infty$, and two roots approach $\omega$ and $\chi$; the equilibrium branch passes through $v(0) = \omega$.

### Step 4: a finite system for the constants

On the unit circle $z^{-1} = \bar z$, the complex conjugate of $z$.

Because $v$ has real Taylor coefficients, $v(z^{-1}) = \overline{v(z)}$ there, and because $T(z) = T(z^{-1})$ is real there, both $v(z)$ and $v(z^{-1})$ are roots of the same real cubic $F(\cdot, T(z))$.

The third root follows from the product of the roots, $-F(0, \zeta)/\omega = -b \chi \zeta = -(\tau_u/\tau_\varepsilon) \zeta$, and from $v(z) v(z^{-1}) = \zeta \, g(z) g(z^{-1})$.

Written in terms of $v$, Huo's root decomposition of the cubic is, for $z$ on the unit circle,

$$
F(v, T(z)) = \omega \, \big(v - v(z)\big) \big(v - v(z^{-1})\big) \left( v + \frac{\tau_u/\tau_\varepsilon}{g(z) g(z^{-1})} \right) .
$$

At $z = 1$ and $z = -1$, $z = z^{-1}$, so the first two roots coincide, and $F(\cdot, \zeta_\pm)$ has a double root $v_\pm \equiv v(\pm 1)$ at

$$
\zeta_+ = T(1) = (1 - \rho)^2, \qquad \zeta_- = T(-1) = (1 + \rho)^2 .
$$

A double root is a root of both $F$ and its derivative $F_v$.

Huo's Proposition 2.3 imposes these conditions:

```{math}
:label: ae-endpoints

F(v_+, \zeta_+) = 0, \quad F_v(v_+, \zeta_+) = 0, \quad F(v_-, \zeta_-) = 0, \quad F_v(v_-, \zeta_-) = 0 .
```

These four equations pin down the four unknowns $\omega$, $\kappa$, $v_+$, and $v_-$, possibly with several solutions.

They express that the equilibrium branch meets its reflection at $z = \pm 1$.

Huo's Proposition 2.4 restricts the constants and the branch.

```{prf:theorem} Equilibrium constants and branch
:label: ae-prop24
:nonumber:

1. Every stationary equilibrium determines a pair $\omega = g(0)$ and $\kappa = (1 - \rho^2) g(\rho)$ with $\chi < \omega < \kappa < 1$, and each of $F(\cdot, \zeta_+)$ and $F(\cdot, \zeta_-)$ has a positive double root.
2. For every pair $(\omega, \kappa)$ that satisfies these conditions, a unique function $v(z)$ analytic inside the unit circle satisfies $F(v(z), T(z)) = 0$, $v(0) = \omega$, and $v(\rho) = \kappa$.
```

Huo's proof shows that the double roots satisfy $\chi < v_- < \omega < \kappa < v_+ < 1$.

The proof also gives a rule for selecting the branch.

For real $z$, the selected root is the root in $(v_-, \omega)$ when $z \in (-1, 0)$, in $(\omega, \kappa)$ when $z \in (0, \rho)$, and in $(\kappa, v_+)$ when $z \in (\rho, 1)$, so the branch increases from $v_-$ to $v_+$ along the real diameter.

When $z$ lies in the upper half of the unit disk, the selected root is the unique root in the upper half of the complex plane.

Part of the proof rests on a variance decomposition.

Orthogonality of $a_{it}$ and the forecast error gives $\operatorname{Var}(a_{it}) = (1-\alpha) \operatorname{Cov}(a_{it}, \theta_t) + \alpha \operatorname{Cov}(a_{it}, a_t)$.

Writing $a_{it} = a_t + e_{it}$, where $e_{it}$ collects agent $i$'s idiosyncratic noise, and averaging over agents gives

$$
(1 - \alpha) \left[ \operatorname{Cov}(a_t, \theta_t) - \operatorname{Var}(a_t) \right] = \operatorname{Var}(e_{it}) > 0 .
$$

The covariance of the aggregate action with the fundamental exceeds the variance of the aggregate action, and Huo uses this inequality to show that $\kappa < 1$.

Evaluating {eq}`ae-qg` at $z = 0$ gives $\operatorname{Cov}(a_t, \theta_t) - \operatorname{Var}(a_t) = g(\rho) - c_0 = b - (\tau_u/\tau_\varepsilon)/\omega$, so the same inequality and $b\chi = \tau_u/\tau_\varepsilon$ give $\omega > \chi$.

Proposition 2.4 guides computation.

The four equations {eq}`ae-endpoints` pin down two unconditional moments of the equilibrium, and the cubic {eq}`ae-cubic` then delivers the whole impulse response.

Different admissible solutions of {eq}`ae-endpoints` correspond to different candidate equilibria.

### Computing the equilibrium

We use Huo's parameter values $\rho = 0.7$, $\alpha = 0.4$, $\tau_u = 0.4$, and $\tau_\varepsilon = 3$.

The first function computes $\chi$ and $b$.

The next functions evaluate $F$, its derivative, and the four endpoint conditions {eq}`ae-endpoints`.

```{code-cell} ipython3
def primitives(ρ, α, τ_u, τ_ε):
    "Return χ, the impact response with exogenous information, and b."
    χ = (1 - α) * τ_u / (1 + (1 - α) * τ_u)
    b = (1 + (1 - α) * τ_u) / ((1 - α) * τ_ε)
    return χ, b


def F(v, ζ, ω, κ, χ, b):
    return ω * v * (v - 1) * (v - κ) + b * ζ * (v - ω) * (v - χ)


def F_v(v, ζ, ω, κ, χ, b):
    return ω * (3 * v**2 - 2 * (1 + κ) * v + κ) + b * ζ * (2 * v - ω - χ)


def endpoint_conditions(x, ρ, χ, b):
    ω, κ, v_p, v_m = x
    ζ_p, ζ_m = (1 - ρ)**2, (1 + ρ)**2
    return [F(v_p, ζ_p, ω, κ, χ, b), F_v(v_p, ζ_p, ω, κ, χ, b),
            F(v_m, ζ_m, ω, κ, χ, b), F_v(v_m, ζ_m, ω, κ, χ, b)]
```

The system {eq}`ae-endpoints` can have several solutions, some of which violate the restrictions of Proposition 2.4.

The next function starts a nonlinear equation solver from many points in the admissible region and keeps the distinct admissible solutions.

```{code-cell} ipython3
def solve_constants(ρ, α, τ_u, τ_ε, n_starts=300, seed=0):
    """
    Return the distinct solutions (ω, κ, v_+, v_-) of the endpoint
    conditions that satisfy χ < v_- < ω < κ < v_+ < 1, sorted by ω.
    """
    χ, b = primitives(ρ, α, τ_u, τ_ε)
    rng = np.random.default_rng(seed)
    solutions = []
    for _ in range(n_starts):
        ω0 = rng.uniform(χ, 1)
        κ0 = rng.uniform(ω0, 1)
        x0 = [ω0, κ0, rng.uniform(κ0, 1), rng.uniform(χ, ω0)]
        x, info, ier, msg = fsolve(endpoint_conditions, x0, args=(ρ, χ, b),
                                   full_output=True, xtol=1e-13)
        ω, κ, v_p, v_m = x
        converged = (ier == 1 and
                     np.max(np.abs(endpoint_conditions(x, ρ, χ, b))) < 1e-11)
        admissible = χ < v_m < ω < κ < v_p < 1
        new = all(np.max(np.abs(x - y)) > 1e-7 for y in solutions)
        if converged and admissible and new:
            solutions.append(x)
    return sorted(solutions, key=lambda x: x[0])
```

Once $\omega$ and $\kappa$ are known, the Taylor coefficients $v_j$ of the selected branch follow from the cubic.

Multiplying $F(v, T(z))$ by $z$ gives a polynomial in $z$ and $v$,

$$
H(z, v) = \omega \, z \, v (v - 1)(v - \kappa) + b \, (1 - \rho z)(z - \rho)(v - \omega)(v - \chi) .
$$

At $z = 0$, $H(0, v) = - \rho b (v - \omega)(v - \chi)$ has a simple root at $v = \omega$ because $\omega > \chi$.

By the implicit function theorem, exactly one analytic function $v(z) = \sum_j v_j z^j$ with $v_0 = \omega$ solves $H(z, v(z)) = 0$ near $z = 0$.

Setting the coefficient on $z^n$ in $H(z, v(z))$ to zero gives a linear equation for $v_n$ in terms of $v_0, \ldots, v_{n-1}$, because $v_n$ enters that coefficient only through $H_v(0, \omega) \, v_n = - \rho b (\omega - \chi) v_n$.

```{code-cell} ipython3
def taylor_coefficients(ω, κ, ρ, χ, b, n):
    "Return the first n Taylor coefficients of the branch with v(0) = ω."
    v = np.zeros(n)
    v[0] = ω
    for k in range(1, n):
        w = v[:k+1].copy()                        # w[k] = 0 is a placeholder
        w2 = np.convolve(w, w)[:k+1]
        w3 = np.convolve(w2, w)[:k+1]
        quad = w2 - (ω + χ) * w                   # (v - ω)(v - χ)
        quad[0] += ω * χ
        cubic = w3 - (1 + κ) * w2 + κ * w         # v (v - 1)(v - κ)
        resid = ω * cubic[k-1] + b * (-ρ * quad[k] + (1 + ρ**2) * quad[k-1]
                                      - (ρ * quad[k-2] if k >= 2 else 0.0))
        v[k] = resid / (ρ * b * (ω - χ))
    return v


def impulse_response(v, ρ):
    "Coefficients of g(z) = v(z) / (1 - ρ z)."
    return lfilter([1.0], [1.0, -ρ], v)
```

We solve for the constants and the impulse response.

```{code-cell} ipython3
ρ, α, τ_u, τ_ε = 0.7, 0.4, 0.4, 3.0
χ, b = primitives(ρ, α, τ_u, τ_ε)

solutions = solve_constants(ρ, α, τ_u, τ_ε)
print(f"number of admissible solutions: {len(solutions)}")

ω, κ, v_p, v_m = solutions[0]
g_ρ = κ / (1 - ρ**2)
var_a = (τ_u / τ_ε) / ω - b + g_ρ

print(f"χ = {χ:.4f},  ω = g(0) = {ω:.4f},  κ = {κ:.4f},  "
      f"v_- = {v_m:.4f},  v_+ = {v_p:.4f}")
print(f"Cov(a, θ) = g(ρ) = {g_ρ:.4f},  Var(a) = {var_a:.4f}")

J = 80
v = taylor_coefficients(ω, κ, ρ, χ, b, J)
g = impulse_response(v, ρ)
```

The solver finds one admissible solution, and it satisfies $\operatorname{Cov}(a_t, \theta_t) > \operatorname{Var}(a_t)$.

The left panel of the next figure plots the real roots of $F(\cdot, T(z))$ for real $z \in [-1, 1]$ that lie in the plotted range.

For real $z$, $T(z)$ is positive on $(-1, 0)$ and $(\rho, 1)$ and negative on $(0, \rho)$.

The selected branch passes through $v_-$ at $z = -1$, $\omega$ at $z = 0$, $\kappa$ at $z = \rho$, and $v_+$ at $z = 1$; at $z = -1$ and $z = 1$ it touches another root.

The third root diverges as $z \to 0$, because $|T(z)|$ diverges there; it lies below the plotted range for $z < 0$ and above it for $z > 0$ near zero.

The right panel plots impulse responses to a unit innovation $\eta_0 = 1$ of the fundamental $\theta_t$, of the aggregate action with exogenous information, and of the aggregate action in the equilibrium with the endogenous signal.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Equilibrium branch and impulse responses
    name: fig-ae-branch
---
def real_roots(z, ω, κ, ρ, χ, b):
    ζ = (1 - ρ * z) * (1 - ρ / z)
    r = np.roots([ω, b * ζ - ω * (1 + κ), ω * κ - b * ζ * (ω + χ), b * ζ * ω * χ])
    return np.sort(r.real[np.abs(r.imag) < 1e-9])


def selected_root(z, ω, κ, ρ, χ, b, v_p, v_m):
    lo, hi = (v_m, ω) if z < 0 else ((ω, κ) if z < ρ else (κ, v_p))
    r = real_roots(z, ω, κ, ρ, χ, b)
    return r[(r >= lo - 1e-9) & (r <= hi + 1e-9)][0]


z_grid = np.concatenate([np.linspace(-0.999, -0.01, 200),
                         np.linspace(0.01, 0.999, 200)])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

ax = axes[0]
for z in z_grid:
    ax.plot([z] * 3, real_roots(z, ω, κ, ρ, χ, b), '.', color='0.7', ms=2)
sel = [selected_root(z, ω, κ, ρ, χ, b, v_p, v_m) for z in z_grid]
ax.plot(z_grid[:200], sel[:200], 'k', lw=2, label='selected branch $v(z)$')
ax.plot(z_grid[200:], sel[200:], 'k', lw=2)
ax.plot([-1, 0, ρ, 1], [v_m, ω, κ, v_p], 'o', color='C3')
for x_, y_, s in [(-1, v_m, '$v_-$'), (0, ω, r'$\omega$'),
                  (ρ, κ, r'$\kappa$'), (1, v_p, '$v_+$')]:
    ax.annotate(s, (x_, y_), textcoords='offset points', xytext=(5, -14))
ax.plot([], [], '.', color='0.7', label='other real roots')
ax.set_ylim(-0.6, 1.6)
ax.set_xlabel('$z$')
ax.set_ylabel('$v$')
ax.legend(loc='upper left')

ax = axes[1]
h = np.arange(21)
ax.plot(h, ρ**h, lw=2, label=r'fundamental $\theta_t$')
ax.plot(h, g[:21], lw=2, label='$a_t$, endogenous information')
ax.plot(h, χ * ρ**h, lw=2, ls='--', label='$a_t$, exogenous information')
ax.set_xlabel('periods after shock')
ax.set_ylabel('response to $\\eta_0 = 1$')
ax.legend()

plt.tight_layout()
plt.show()
```

With exogenous information, the aggregate action responds in proportion to the fundamental, and its impulse response is $\chi$ times that of $\theta_t$.

With the endogenous signal, the impact response rises from $\chi = 0.19$ to $\omega = 0.43$, and the response is hump shaped.

Agents learn about past innovations from the history of the endogenous signal, and they act on what they learn.

### A check by brute force

Townsend and Sargent computed equilibria in the time domain with finite-dimensional state vectors.

We can do the same here by truncating the impulse response at $N$ lags.

With $a_t = \sum_{j<N} g_j \eta_{t-j}$, the state $\xi_t = (\eta_t, \eta_{t-1}, \ldots, \eta_{t-N+1})'$ follows $\xi_{t+1} = S \xi_t + e_1 \eta_{t+1}$, where the matrix $S$ shifts the vector down one place.

Agent $i$'s signals are $x_{it} = G \xi_t + $ noise, where the rows of $G$ are $e_1'$ and $(g_0, \ldots, g_{N-1})$.

Agent $i$ applies the steady-state Kalman filter of {doc}`intermediate:kalman` to form $\hat \xi_{it} = E_{it} \xi_t$ and sets $a_{it} = w' \hat \xi_{it}$, where the vector $w$ holds the coefficients of $d_t = (1-\alpha)\theta_t + \alpha a_t$ on $\xi_t$.

The filter is $\hat \xi_{it} = S \hat \xi_{i,t-1} + K (x_{it} - G S \hat \xi_{i,t-1})$.

Idiosyncratic noise averages to zero across agents, so the cross-section average $\bar \xi_t$ of the filtered states obeys $\bar \xi_t = S \bar \xi_{t-1} + K (G \xi_t - G S \bar \xi_{t-1})$, and $a_t = w' \bar \xi_t$.

Feeding in $\eta_0 = 1$ gives a new impulse response.

We iterate, replacing the old impulse response by the average of the old and new ones, until the impulse response that agents use to interpret $x_{2it}$ reproduces itself.

The iteration is the relaxation algorithm of {doc}`intermediate:bounded_rationality` with relaxation parameter $\frac{1}{2}$, applied to the map from a perceived impulse response to the actual impulse response that agents' filtering generates.

The function below also handles two variants that the exercises use: a first signal on the level $\theta_t$ in place of the innovation $\eta_t$, and Townsend's device of making $\eta_{t-j}$ public at $t$.

```{code-cell} ipython3
def kalman_equilibrium(ρ, α, τ_u, τ_ε, N=60, signal='innovation', reveal=None,
                       g_init=None, tol=1e-10, max_iter=3000):
    """
    Iterate on a truncated law of motion a_t = Σ_{j<N} g_j η_{t-j}.

    signal = 'innovation' : x_1 = η_t + noise
    signal = 'level'      : x_1 = θ_t + noise
    reveal = j            : η_{t-j} becomes public at t
    """
    S = np.eye(N, k=-1)                          # shifts ξ_t = (η_t, ..., η_{t-N+1})
    V = np.zeros((N, N))                         # covariance of the shock to ξ
    V[0, 0] = 1.0
    θ_coef = ρ**np.arange(N)
    x1_row = np.eye(N)[0] if signal == 'innovation' else θ_coef
    g = 0.5 * θ_coef if g_init is None else g_init.copy()
    P = np.eye(N)
    for _ in range(max_iter):
        rows, noise = [x1_row, g], [1 / τ_u, 1 / τ_ε]
        if reveal is not None:
            rows.append(np.eye(N)[reveal])
            noise.append(0.0)
        G, R = np.array(rows), np.diag(noise)
        for _ in range(20_000):                  # Riccati equation
            K = P @ G.T @ np.linalg.pinv(G @ P @ G.T + R)
            P_new = S @ (P - K @ G @ P) @ S.T + V
            converged = np.max(np.abs(P_new - P)) < 1e-13
            P = P_new
            if converged:
                break
        K = P @ G.T @ np.linalg.pinv(G @ P @ G.T + R)
        w = (1 - α) * θ_coef + α * g             # target d_t on the state
        ξ_bar, g_new = np.zeros(N), np.zeros(N)
        for j in range(N):                       # average filtered state
            ξ = np.eye(N)[j]                     # η_0 = 1 sits in position j
            ξ_pred = S @ ξ_bar
            ξ_bar = ξ_pred + K @ (G @ ξ - G @ ξ_pred)
            g_new[j] = w @ ξ_bar
        if np.max(np.abs(g_new - g)) < tol:
            return g_new
        g = 0.5 * g + 0.5 * g_new
    raise RuntimeError('no convergence')


g_kalman = kalman_equilibrium(ρ, α, τ_u, τ_ε)
print("max |algebraic - Kalman| over 40 lags:",
      np.max(np.abs(g[:40] - g_kalman[:40])))
```

The algebraic solution and the brute-force solution agree to within $10^{-9}$.

The brute-force method needs a 60-dimensional state, and it gives an approximation because it truncates the impulse response.

The algebraic method computes the exact equilibrium from two constants and a cubic equation.

We also check the spectral restriction {eq}`ae-spectra` and the aggregation condition {eq}`ae-agg`.

From Step 1, the strategy is $k_1(z) = (1-\alpha)\tau_u[(1-\rho z)^{-1} - g(z)]$ and $k_2(z) = (1-\alpha)\tau_\varepsilon[g(\rho)/(1-\rho z) - c(z)]$, and the spectral density of an individual action is $\Sigma_k = |g|^2 + \tau_u^{-1}|k_1|^2 + \tau_\varepsilon^{-1}|k_2|^2$ on the unit circle.

```{code-cell} ipython3
c = np.array([np.sum(g[j:] * g[:J-j]) for j in range(J)])   # autocovariances
k1 = (1 - α) * τ_u * (ρ**np.arange(J) - g)
k2 = (1 - α) * τ_ε * (g_ρ * ρ**np.arange(J) - c)

φ = np.linspace(0, np.pi, 6)
z = np.exp(1j * φ)
at = lambda coef: np.polyval(coef[::-1], z)
Σ_g = np.abs(at(g))**2
Σ_k = Σ_g + np.abs(at(k1))**2 / τ_u + np.abs(at(k2))**2 / τ_ε

print("Σ_k - α Σ_g           :", np.round(Σ_k - α * Σ_g, 6))
print("(1-α) κ / |1-ρz|^2    :", np.round((1 - α) * κ / np.abs(1 - ρ * z)**2, 6))
print("aggregation residual   :",
      np.max(np.abs(k1[:40] + np.convolve(k2, g)[:40] - g[:40])))
```

## Algebraic impulse responses

Huo's paper characterizes the transfer function $g(z)$.

This section goes beyond the paper and describes what algebraicity implies for the impulse response coefficients.

Singularities of a branch of an algebraic function are poles and branch points.

The coefficients of a function analytic in a disk of radius $R$ decay at rate $R^{-j}$, where $R$ is the modulus of the singularity nearest the origin.

The type of that singularity determines a power of $j$ that multiplies $R^{-j}$.

A pole of order $k$ at $z^*$ contributes a term $p(j) (z^*)^{-j}$ with $p$ a polynomial of degree $k - 1$.

A square-root branch point at $z^*$, near which $v(z) \approx v(z^*) + C_* (1 - z/z^*)^{1/2}$, contributes a term

$$
v_j \approx \frac{-C_*}{2 \sqrt{\pi}} \, j^{-3/2} (z^*)^{-j}
$$

(see {cite:t}`FlajoletSedgewick2009`, Chapter VI).

The power $j^{-3/2}$ is not a polynomial in $j$, so no finite sum of terms $p_k(j)\mu_k^j$ can reproduce it for all large $j$.

The simplest example is $v(z) = (1 - z/R)^{1/2}$, which solves the degree-two equation $v^2 - (1 - z/R) = 0$.

Its coefficients are $\binom{1/2}{j} (-R)^{-j}$, and $j^{3/2} R^j |v_j|$ converges to $1/(2\sqrt{\pi}) \approx 0.282$.

```{code-cell} ipython3
R_ex = 1.5
jj = np.array([5, 10, 20, 40, 80, 160])
print(np.round(jj**1.5 * R_ex**jj * np.abs(binom(0.5, jj) * (-1 / R_ex)**jj), 4))
```

### Branch points of the equilibrium cubic

Two roots of the cubic $F(\cdot, \zeta)$ coincide where its discriminant vanishes.

The coefficients of $F$ in $v$ are linear in $\zeta$, so the discriminant is a polynomial in $\zeta$ of degree at most four, and its coefficient on $\zeta^4$ is $b^4 (\omega - \chi)^2 \neq 0$, so the degree is exactly four.

Two of its zeros are $\zeta_+$ and $\zeta_-$, where the selected branch touches its reflection at $z = \pm 1$.

Those points are not singularities of $v(z)$, because $T(z) - \zeta_\pm$ has a double zero at $z = \pm 1$, so a square root of $T(z) - \zeta_\pm$ is analytic in $z$.

At these parameter values, the other two zeros form a complex conjugate pair $\zeta^*, \bar \zeta^*$.

Each value of $\zeta$ corresponds to two values of $z$, related by $z \mapsto z^{-1}$, that solve $\rho z^2 - (1 + \rho^2 - \zeta) z + \rho = 0$.

```{code-cell} ipython3
def discriminant_roots(ω, κ, χ, b):
    "Zeros in ζ of the discriminant of F(·, ζ)."
    P = np.polynomial.polynomial
    a3, a2 = np.array([ω]), np.array([-ω * (1 + κ), b])
    a1, a0 = np.array([ω * κ, -b * (ω + χ)]), np.array([0.0, b * ω * χ])
    m = P.polymul
    terms = [18 * m(m(a3, a2), m(a1, a0)), -4 * m(m(m(a2, a2), a2), a0),
             m(m(a2, a2), m(a1, a1)), -4 * m(a3, m(m(a1, a1), a1)),
             -27 * m(m(a3, a3), m(a0, a0))]
    Δ = terms[0]
    for term in terms[1:]:
        Δ = P.polyadd(Δ, term)
    return P.polyroots(Δ)


ζ_roots = discriminant_roots(ω, κ, χ, b)
print("ζ_+ =", (1 - ρ)**2, ",  ζ_- =", (1 + ρ)**2)
for ζ0 in ζ_roots:
    zs = np.roots([ρ, -(1 + ρ**2 - ζ0), ρ])
    print(f"ζ = {ζ0:.5f}:  z = {np.round(zs, 4)},  |z| = {np.round(np.abs(zs), 4)}")
```

The complex zeros $\zeta^*, \bar \zeta^*$ map into two pairs of points, one pair inside the unit circle and one pair outside.

The discriminant has a simple zero at $\zeta^*$, and $T'$ vanishes neither at $z^*$ nor at its reciprocal, so at each of these points two roots meet like $\pm\sqrt{z - z_0}$, and neither of the two meeting roots is analytic there.

The selected branch is analytic inside the unit circle, so the collision inside the circle involves the other two roots.

The leading coefficient $\omega$ of $F$ never vanishes, so no branch has a pole at any $z \neq 0$, and a branch can be singular only where two roots collide or at $z = 0$.

The possible singularities of the selected branch are therefore $z = 0$, $z = \pm 1$, $z^*$, $\bar z^*$, and the reciprocals of $z^*$ and $\bar z^*$.

The branch is analytic inside the unit circle and at $z = \pm 1$, which rules out all but $z^*$ and $\bar z^*$.

If it were also analytic at $z^*$ and $\bar z^*$, it would be an entire algebraic function and hence a polynomial, and $g$ would be rational, which the irreducibility of $F$ rules out.

The pair outside the circle, at $z^*$ and $\bar z^*$ with $R = |z^*| \approx 1.50$, is therefore a pair of square-root branch points of the selected branch.

The two conjugate branch points contribute conjugate terms, so

$$
v_j \approx C \, j^{-3/2} R^{-j} \cos(j \arg z^* + \varphi)
$$

for constants $C$ and $\varphi$.

To display this decay we need $v_j$ for $j$ up to 140, where $|v_j|$ falls below $10^{-27}$.

Rounding errors of order $10^{-16}$ in the recursion do not die out, because $H_v$ vanishes where the branch meets another root at $z = \pm 1$, and they swamp coefficients that small, so we redo the computation with 60 significant digits using `mpmath`.

```{code-cell} ipython3
mp.mp.dps = 60

def taylor_coefficients_mp(ρ, α, τ_u, τ_ε, guess, n):
    "High-precision constants and Taylor coefficients of the selected branch."
    ρ, α, τ_u, τ_ε = (mp.mpf(x) for x in (ρ, α, τ_u, τ_ε))
    χ = (1 - α) * τ_u / (1 + (1 - α) * τ_u)
    b = (1 + (1 - α) * τ_u) / ((1 - α) * τ_ε)
    F_ = lambda v, ζ, ω, κ: ω * v * (v - 1) * (v - κ) + b * ζ * (v - ω) * (v - χ)
    F_v_ = lambda v, ζ, ω, κ: (ω * (3 * v**2 - 2 * (1 + κ) * v + κ)
                               + b * ζ * (2 * v - ω - χ))
    ζ_p, ζ_m = (1 - ρ)**2, (1 + ρ)**2
    guess = tuple(mp.mpf(float(x)) for x in guess)
    ω, κ, v_p, v_m = mp.findroot(
        lambda ω, κ, a, c: [F_(a, ζ_p, ω, κ), F_v_(a, ζ_p, ω, κ),
                            F_(c, ζ_m, ω, κ), F_v_(c, ζ_m, ω, κ)], guess)
    v = [ω] + [mp.mpf(0)] * (n - 1)        # coefficients of v, v^2, v^3
    v2 = [ω**2] + [mp.mpf(0)] * (n - 1)
    v3 = [ω**3] + [mp.mpf(0)] * (n - 1)
    conv = lambda x, y, k: mp.fsum(x[i] * y[k - i] for i in range(k + 1))
    quad = lambda j: 0 if j < 0 else v2[j] - (ω + χ) * v[j] + (ω * χ if j == 0 else 0)
    for k in range(1, n):
        v[k] = mp.mpf(0)
        v2[k] = conv(v, v, k)
        resid = (ω * (v3[k-1] - (1 + κ) * v2[k-1] + κ * v[k-1])
                 + b * (-ρ * quad(k) + (1 + ρ**2) * quad(k-1) - ρ * quad(k-2)))
        v[k] = resid / (ρ * b * (ω - χ))
        v2[k] = conv(v, v, k)
        v3[k] = conv(v2, v, k)
    return v


n_mp = 141
v_mp = taylor_coefficients_mp(ρ, α, τ_u, τ_ε, tuple(solutions[0]), n_mp)

ζ_star = ζ_roots[np.argmax(ζ_roots.imag)]
z_star = np.roots([ρ, -(1 + ρ**2 - ζ_star), ρ])
z_star = z_star[np.argmax(np.abs(z_star))]
R = np.abs(z_star)
print(f"z* = {z_star:.4f},  R = |z*| = {R:.4f},  arg z* = {np.angle(z_star):.4f}")
```

The next figure plots $R^j v_j$ and $j^{3/2} R^j v_j$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Scaled Taylor coefficients of the branch
    name: fig-ae-decay
---
j = np.arange(10, n_mp)
scaled = np.array([float(v_mp[k] * mp.mpf(R)**k) for k in j])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(j, scaled, lw=1.5)
axes[0].set_ylabel('$R^j v_j$')
axes[1].plot(j, j**1.5 * scaled, lw=1.5)
axes[1].set_ylabel('$j^{3/2} R^j v_j$')
for ax in axes:
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('$j$')
plt.tight_layout()
plt.show()
```

The sequence $R^j v_j$ oscillates with an amplitude that shrinks like $j^{-3/2}$, and the amplitude of $j^{3/2} R^j v_j$ settles down near $0.5$.

The coefficients $v_j$ of the transfer function from $\theta_t$ to $a_t$ therefore decay like $j^{-3/2} R^{-j}$ times a cosine, a pattern that no finite-order ARMA process produces.

At $j = 20$, $|v_{20}| = 1.7 \times 10^{-6}$.

In this economy, rapid geometric decay of this kind lets an ARMA process with poles near $z^*$ and $\bar z^*$ approximate the impulse response closely.

The impulse response of $a_t$ to $\eta_t$ is $g(z) = v(z)/(1 - \rho z)$, which has a pole at $z = \rho^{-1} \approx 1.43$, inside the circle of radius $R$.

At $z = \rho^{-1}$, $\zeta = T(\rho^{-1}) = 0$, so $v(\rho^{-1})$ is one of the roots $0$, $\kappa$, and $1$ of $F(\cdot, 0)$.

Along the real axis, the branch increases through $v_+$ at $z = 1$ and continues as the root of $F(\cdot, T(z))$ that lies in $(v_+, 1)$.

As $z$ rises from $1$ to $\rho^{-1}$, $T(z)$ falls from $\zeta_+$ to zero, and that root rises to $1$, so $v(\rho^{-1}) = 1$.

The partial sums $\sum_{j \leq n} v_j \rho^{-j}$ of the high-precision coefficients confirm it.

```{code-cell} ipython3
for n_ in (20, 40, 80, 140):
    partial = mp.fsum(v_mp[k] * mp.mpf(ρ)**(-k) for k in range(n_ + 1))
    print(f"n = {n_:3d}:  partial sum = {mp.nstr(partial, 10)}")
```

Because $v(\rho^{-1}) = 1$, the function $g(z) - (1 - \rho z)^{-1} = (v(z) - 1)/(1 - \rho z)$ has no pole at $\rho^{-1}$ and is analytic for $|z| < R$.

The aggregate response $g_j$ to an innovation $j$ periods old therefore approaches the full-information response $\rho^j$, and the gap $g_j - \rho^j$ decays like $j^{-3/2} R^{-j}$, faster than $\rho^j$.

This conclusion uses $\rho^{-1} < R$, which holds at these parameter values but not in general.

In the economy with multiple equilibria {ref}`below <ae-multiple>`, where $\rho^{-1} \approx 1.89$, the branch points of all three equilibria lie inside the circle of radius $\rho^{-1}$, so there the gap decays more slowly than $\rho^j$.

The gap $g_j - \rho^j$ also explains the accuracy of Townsend's device in {ref}`ae_ex1`: making $\eta_{t-j}$ public imposes $g_s = \rho^s$ for $s \geq j$, and the errors at $j = 10$ and $j = 20$, $1.6 \times 10^{-4}$ and $1.1 \times 10^{-6}$, have a ratio of about 150, close to the ratio $R^{10} \, 2^{3/2} \approx 166$ that a gap of order $j^{-3/2} R^{-j}$ predicts.

## The general framework

{cite:t}`Huo2026algebraic` (Section 3) extends the construction to a class of linear economies with dynamic best responses, many signals, and many aggregate shocks.

### The economy

Agent $i$'s best response is

```{math}
:label: ae-general-br

a_{it} = E_{it} \left[ \theta_t + \beta(L) a_{it} + \gamma(L) a_t \right] ,
```

where $\beta(L)$ and $\gamma(L)$ can contain both positive and negative powers of $L$, so that an agent's action can depend on expected past and future values of its own and others' actions.

Special cases include

* the static beauty contest of {cite:t}`Woodford2003imperfect` with $\beta(L) = 0$ and $\gamma(L) = \gamma$,
* the forward-looking model of {cite:t}`AngeletosHuo2021` with $\beta(L) = \beta L^{-1}$ and $\gamma(L) = \gamma L^{-1}$, and
* the investment problem of {cite:t}`townsend` with $\beta(L) = \beta L$ and $\gamma(L) = 0$.

The fundamental is $\theta_t = \mathbf A(L) \boldsymbol \eta_t$, where $\boldsymbol \eta_t$ is an $m \times 1$ vector of independent standard normal aggregate shocks.

Agent $i$ sees a vector of signals

```{math}
:label: ae-general-signals

\mathbf x_{it} = \mathbf M_1(L) \boldsymbol \eta_t + \mathbf M_2(L) \boldsymbol \nu_{it} + \mathbf M_3(L) a_t ,
```

where $\boldsymbol \nu_{it}$ is a vector of idiosyncratic shocks.

The matrix $\mathbf M_1(L)$ determines how aggregate shocks impinge on signals; $\mathbf M_2(L)$ determines how idiosyncratic noise impinges on them; $\mathbf M_3(L)$ determines how the aggregate action impinges on them.

An equilibrium is a strategy $a_{it} = \mathbf k(L) \mathbf x_{it}$ and a law of motion $a_t = \mathbf g(L) \boldsymbol \eta_t$ such that the strategy solves {eq}`ae-general-br` when signals are generated by $\mathbf g(L)$, and

$$
\mathbf g(L) = \mathbf k(L) \mathbf M_1(L) + \mathbf k(L) \mathbf M_3(L) \mathbf g(L) .
$$

Huo calls an equilibrium **algebraic** if its transfer function $\mathbf g(z)$ is algebraic.

Huo's Assumption 1 requires $\beta(z)$ and $\gamma(z)$ to be rational and the elements of $\mathbf A(z)$ and $\mathbf M_k(z)$ to be causal rational functions with no poles in the closed unit disk.

Assumption 2 requires $\boldsymbol \Omega(z) = \mathbf M_2(z) \mathbf M_2'(z^{-1})$ to be positive definite and $\mathbf M_3(z) \neq 0$, so that endogenous signals are present and contain enough private noise.

Assumption 3 requires the eigenvalues of $\boldsymbol \Gamma_2(1)$ and $\boldsymbol \Gamma_2(-1)$, a matrix defined below, to be disjoint on the unit circle, which makes the matrix $q(z) \mathbf I_m + \boldsymbol \Gamma_2(z)$ below invertible.

### Characterization

Huo's Lemma 3.1 generalizes the formula of {cite:t}`HanSar1980`:

> For any rational function $Q(z)$ which does not contain poles on the unit circle and a causal function $f(z)$ which is analytic inside the unit circle, $[Q(z) f(1/z)]_+$ and $[Q(z) f(z)]_-$ are rational functions.

The unknown $f$ enters these rational functions only through its values, and the values of its derivatives, at finitely many points: for $[Q(z) f(z)]_-$, the poles of $Q$ inside the unit circle; for $[Q(z) f(1/z)]_+$, the reciprocals of the poles of $Q$ outside the unit circle.

The formula $[g(z^{-1})/(1 - \rho z)]_+ = g(\rho)/(1 - \rho z)$ of Step 1 is an example: $Q(z) = 1/(1 - \rho z)$ has a pole at $\rho^{-1}$, and $g$ enters through $g(\rho)$.

Let $\Delta_1(L) = 1 - \beta(L) - \gamma(L)$ and $\Delta_2(L) = 1 - \beta(L)$.

The forecast error for agent $i$'s target $d_{it} = \theta_t + \beta(L) a_{it} + \gamma(L) a_t$ is

$$
d_{it} - a_{it} = \left[ \mathbf A(L) - \Delta_1(L) \mathbf g(L) \right] \boldsymbol \eta_t - \Delta_2(L) \mathbf k(L) \mathbf M_2(L) \boldsymbol \nu_{it} .
$$

With $c(z) = [\mathbf g(z) \mathbf g'(z^{-1})]_+$, the Wiener–Hopf conditions become

$$
\Delta_1(z) \mathbf g(z) \mathbf M_1'(z^{-1}) + \Delta_1(z) c(z) \mathbf M_3'(z^{-1}) + \Delta_2(z) \mathbf k(z) \boldsymbol \Omega(z) = \mathcal J(z) ,
$$

where, by Lemma 3.1, $\mathcal J(z)$ is a rational function that contains known primitives and the values of equilibrium functions at finitely many points.

The functions $q$, $r$, and $\mathcal I$ of this section differ from those of Steps 1 and 2; the relation between them appears below.

Huo defines the auxiliary function

$$
q(z) = \frac{\Delta_2(z)}{\Delta_1(z)} \left( 1 - \mathbf k(z) \mathbf M_3(z) \right)
$$

and combines the Wiener–Hopf conditions with the aggregation condition to get

```{math}
:label: ae-general-system

\left[ \mathbf g(z) + \boldsymbol \Gamma_1(z) \right] \left[ q(z) \mathbf I_m + \boldsymbol \Gamma_2(z) \right] = \boldsymbol \Gamma_3(z) ,
```

where

$$
\begin{aligned}
\boldsymbol \Gamma_1(z) & = \frac{\mathbf M_3'(z^{-1}) \boldsymbol \Omega(z)^{-1} \mathbf M_1(z)}{\mathbf M_3'(z^{-1}) \boldsymbol \Omega(z)^{-1} \mathbf M_3(z)}, \\
\boldsymbol \Gamma_2(z) & = \mathbf M_1'(z^{-1}) \boldsymbol \Omega(z)^{-1} \mathbf M_1(z) - \mathbf M_1'(z^{-1}) \boldsymbol \Omega(z)^{-1} \mathbf M_3(z) \boldsymbol \Gamma_1(z), \\
\boldsymbol \Gamma_3(z) & = \frac{\mathcal J(z) \boldsymbol \Omega(z)^{-1} \mathbf M_1(z)}{\Delta_1(z)} + \frac{\Delta_2(z) - \mathcal J(z) \boldsymbol \Omega(z)^{-1} \mathbf M_3(z)}{\Delta_1(z)} \boldsymbol \Gamma_1(z) + \boldsymbol \Gamma_1(z) \boldsymbol \Gamma_2(z) .
\end{aligned}
$$

Let $\mathbf h(z) = \mathbf g(z) + \boldsymbol \Gamma_1(z)$.

The definition of $c(z)$ implies

$$
q(z) + q(z^{-1}) = s(z) \mathbf h(z) \mathbf h'(z^{-1}) + r(z) ,
$$

where $s(z) = \mathbf M_3'(z^{-1}) \boldsymbol \Omega(z)^{-1} \mathbf M_3(z)$, $\ell(z) = [\Delta_2(z) - \mathcal J(z) \boldsymbol \Omega(z)^{-1} \mathbf M_3(z)]/\Delta_1(z)$, and $r(z) = s(z) c(0) - s(z) \boldsymbol \Gamma_1(z) \boldsymbol \Gamma_1'(z^{-1}) + \ell(z) + \ell'(z^{-1})$.

The reflection invariant is

$$
\mathcal I(z) = q(z) q(z^{-1}) - s(z) \left( \boldsymbol \Gamma_3(z) \mathbf h'(z^{-1}) + \mathbf h(z) \boldsymbol \Gamma_3'(z^{-1}) \right) + s(z) \mathbf h(z) \boldsymbol \Gamma_2(z) \mathbf h'(z^{-1}) .
$$

Using {eq}`ae-general-system` to eliminate the reflections gives

$$
\mathcal I(z) = q(z) \big( r(z) - q(z) \big) - s(z) \mathbf h(z) \boldsymbol \Gamma_3'(z^{-1}) .
$$

As in the example, this representation and the symmetry of $\mathcal I$ imply that $\mathcal I(z)$ is rational, and the locations and orders of its poles, which come from the primitives, determine its form up to finitely many constants.

The economy of {ref}`ae_example` is the special case with fundamental $(1 - \alpha)\theta_t$, so that $\mathbf A(z) = (1-\alpha)/(1 - \rho z)$, and with $\beta(L) = 0$, $\gamma(L) = \alpha$, $\mathbf M_1 = e_1$, $\mathbf M_3 = e_2$, and $\boldsymbol \Omega = \operatorname{diag}(\tau_u^{-1}, \tau_\varepsilon^{-1})$.

Then $\boldsymbol \Gamma_1 = 0$, $\boldsymbol \Gamma_2 = \tau_u$, $s = \tau_\varepsilon$, and $\boldsymbol \Gamma_3(z) = \tau_u/(1 - \rho z)$.

In the example, the auxiliary function of this section equals $\tau_\varepsilon q(z) - \tau_u$, its $r(z)$ equals $\tau_\varepsilon r(z) - 2\tau_u$, and its invariant equals $\tau_\varepsilon^2 \mathcal I(z) - \tau_\varepsilon \tau_u r(z) + \tau_u^2$, where $q$, $r$, and $\mathcal I$ on the right are the functions of Steps 1 and 2.

With these substitutions, {eq}`ae-general-system` reduces to {eq}`ae-qg`.

Huo's Proposition 3.1 traces the rationality of $\mathcal I$ to the orthogonality condition

$$
\operatorname{Cov}(a_{it} - \beta(L) a_{it} - \gamma(L) a_t, a_{i,t-j}) = \operatorname{Cov}(\theta_t, a_{t-j}), \qquad j \geq 0 ,
$$

which implies $[(1 - \beta(z)) \Sigma_k(z) - \gamma(z) \Sigma_g(z)]_+ = [\mathbf A(z) \mathbf g'(z^{-1})]_+$, a rational function by Lemma 3.1.

When $\beta$ or $\gamma$ depend on $L$, the function $(1 - \beta(z)) \Sigma_k(z) - \gamma(z) \Sigma_g(z)$ is not symmetric in $z$ and $z^{-1}$, and Huo shows that the combination

$$
\mathcal W(z) = \Delta_1(z) \Delta_2(z^{-1}) c(z) + \Delta_1(z^{-1}) \Delta_2(z) c(z^{-1}) + \Delta_2(z) \Delta_2(z^{-1}) \big( \Sigma_k(z) - \Sigma_g(z) \big)
$$

is both symmetric and rational.

In the example, $\mathcal W(z) = \Sigma_k(z) - \alpha \Sigma_g(z) + (1 - \alpha) c_0$, the combination in {eq}`ae-spectra` plus a constant.

Substituting the rational form of $\mathcal I(z)$ back into its representation gives Huo's main result.

```{prf:theorem} Algebraic equilibrium
:label: ae-prop32
:nonumber:

Under Assumptions 1–3, any causal and stationary equilibrium has an associated function $q(z)$ that satisfies the polynomial equation

$$
\det \left[ \mathbf I_m q(z) + \boldsymbol \Gamma_2(z) \right] \left[ q(z)^2 - q(z) r(z) + \mathcal I(z) \right] + s(z) \boldsymbol \Gamma_3(z) \operatorname{adj} \left[ \mathbf I_m q(z) + \boldsymbol \Gamma_2(z) \right] \boldsymbol \Gamma_3'(z^{-1}) = 0 .
$$

The equilibrium transfer function is

$$
\mathbf g(z) = \boldsymbol \Gamma_3(z) \left[ \mathbf I_m q(z) + \boldsymbol \Gamma_2(z) \right]^{-1} - \boldsymbol \Gamma_1(z) ,
$$

and its components are algebraic functions of degree at most $m + 2$.
```

The degree bound comes from counting powers of $q$.

The determinant of the $m \times m$ matrix $\mathbf I_m q + \boldsymbol \Gamma_2$ is a polynomial of degree $m$ in $q$, the bracket $q^2 - q r + \mathcal I$ adds two more, and the adjugate term has degree $m - 1$.

The transfer function $\mathbf g(z)$ is a rational function of $q(z)$ with rational coefficients, so it inherits the bound.

The bound $m + 2$ does not depend on the number of signals, on the order of the fundamental's ARMA process, or on the dynamics in $\beta(L)$ and $\gamma(L)$.

Those features enter through the rational coefficients.

With one aggregate shock, $m = 1$, the equilibrium transfer function solves a cubic.

Huo (p. 18) describes the implication for earlier work:

> This proposition reveals that the nature of the equilibrium with dispersed endogenous information is algebraic. The literature has searched for solutions in the space of rational functions, which is too limited for the types of dynamics in this environment.

The theorem states necessary conditions.

Solving for an equilibrium requires three further steps:

1. determine the finitely many unknown constants from conditions such as the double-root conditions at $z = \pm 1$ and conditions for analytic crossings of branches inside the unit circle,
1. select a branch of the polynomial that is analytic inside the unit circle and consistent with the constants, and
1. compute the Taylor coefficients of the branch.

Different solutions for the constants can deliver different equilibria.

## Applications

### Comparative statics

{cite:t}`Huo2026algebraic` (Section 4.1) studies the beauty contest {eq}`ae-br` with signals

$$
x_{1it} = \theta_t + \tau_u^{-1/2} u_{it}, \qquad x_{2it} = a_t + \tau_\varepsilon^{-1/2} \varepsilon_{it} ,
$$

so that the exogenous signal concerns the level of the fundamental.

Here $u_{it}$ and $\varepsilon_{it}$ have unit variance, so $\tau_u$ and $\tau_\varepsilon$ are again the precisions of the noise terms.

With only the exogenous signal, $\tau_\varepsilon = 0$, the aggregate action follows an AR(2) process in $\eta_t$,

```{math}
:label: ae-ar2

a_t = \left( 1 - \frac{\vartheta}{\rho} \right) \frac{1}{1 - \vartheta L} \theta_t ,
```

where $\vartheta \in (0, \rho)$ is the smaller root of $\rho \vartheta^2 - (1 + \rho^2 + (1-\alpha)\tau_u) \vartheta + \rho = 0$.

Filtering a persistent fundamental observed with noise produces the AR(2) form even when $\alpha = 0$; higher-order expectations enter only through the factor $1 - \alpha$ on $\tau_u$ in the equation for $\vartheta$.

In the notation of {doc}`single_judge`, $\vartheta$ is $\tilde \lambda$ with $\tau_\nu = \tau_u$, $1 - \vartheta/\rho$ is $\tilde \phi$, and {eq}`ae-ar2` is the single-judge AR(2) of that lecture.

{cite:t}`Woodford2003imperfect` computed this equilibrium by guessing and verifying, and {cite:t}`HuoPedroni2020` derived it from their single-judge representation, which {doc}`single_judge` describes.

With the endogenous signal, Huo's Proposition 4.1 shows that an auxiliary function $q(z)$ solves a cubic whose coefficients contain two unknown constants, $g(\rho)$ and $q(0)$, and that double-root conditions at $z = \pm 1$ determine them together with the endpoint values $q(1)$ and $q(-1)$.

Huo's Proposition 4.2 describes how the equilibrium changes as the precision $\tau_\varepsilon$ of the endogenous signal rises from zero:

$$
\left. \frac{\partial g_j}{\partial \tau_\varepsilon} \right|_{\tau_\varepsilon = 0} = c_\vartheta \, \vartheta^j (j + 1) \left[ \psi + \frac{j}{2} (1 - \vartheta^2)(1 - \rho \vartheta) \right], \qquad \psi = 1 - 2 \rho \vartheta + \rho \vartheta^3 ,
$$

where $c_\vartheta = (1 - \alpha) \vartheta^2 (1 - \vartheta/\rho)^2 / [\rho^2 (1 - \rho \vartheta)(1 - \vartheta^2)^3] > 0$.

Huo's Proposition 4.2 states the derivative up to the factor $c_\vartheta$; his Appendix A.12 gives the factor and the covariance derivative below, and writes $\omega$ and $\chi$ for our $\psi$ and $c_\vartheta$.

The covariance $\operatorname{Cov}(a_t, \theta_t) = g(\rho)$ always rises, with derivative $c_\vartheta/(1 - \rho\vartheta)$.

The response at long horizons always rises, because the term in $j/2$ eventually dominates.

The impact response falls when $\psi < 0$.

Huo (p. 22) describes the mechanism:

> When $(1-\alpha)\tau_u$ is small and $\rho$ is relatively large, $\omega$ [our $\psi$] tends to be negative. The exogenous-information impulse response is then hump-shaped, so aggregate activity loads more heavily on some past innovations than on the current innovation. As agents place greater weight on the endogenous signal, their responses can therefore shift toward past innovations and away from the current one.

The next figure uses Huo's values $\alpha = 0.8$, $\rho = 0.95$, and $\tau_u = 0.05$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Exogenous-information response and its derivative
    name: fig-ae-compstat
---
def ar2_root(ρ, α, τ_u):
    s = (1 + ρ**2 + (1 - α) * τ_u) / ρ
    return 0.5 * (s - np.sqrt(s**2 - 4))


def exog_irf(ρ, α, τ_u, n):
    ϑ = ar2_root(ρ, α, τ_u)
    return (1 - ϑ / ρ) * lfilter([1.0], np.convolve([1, -ϑ], [1, -ρ]), np.eye(n)[0])


def irf_derivative(ρ, α, τ_u, n):
    ϑ = ar2_root(ρ, α, τ_u)
    ψ = 1 - 2 * ρ * ϑ + ρ * ϑ**3
    c_ϑ = (1 - α) * ϑ**2 * (1 - ϑ / ρ)**2 / (ρ**2 * (1 - ρ * ϑ) * (1 - ϑ**2)**3)
    j = np.arange(n)
    return c_ϑ * ϑ**j * (j + 1) * (ψ + j / 2 * (1 - ϑ**2) * (1 - ρ * ϑ)), ψ


α_c, ρ_c, τ_u_c = 0.8, 0.95, 0.05
n = 41
dg, ψ = irf_derivative(ρ_c, α_c, τ_u_c, n)
print(f"ϑ = {ar2_root(ρ_c, α_c, τ_u_c):.4f},  ψ = {ψ:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(exog_irf(ρ_c, α_c, τ_u_c, n), lw=2)
axes[0].set_ylabel(r'$g_j$ at $\tau_\varepsilon = 0$')
axes[1].plot(dg, lw=2)
axes[1].axhline(0, color='k', lw=0.5)
axes[1].set_ylabel(r'$\partial g_j / \partial \tau_\varepsilon$ at $\tau_\varepsilon = 0$')
for ax in axes:
    ax.set_xlabel('periods after shock $j$')
plt.tight_layout()
plt.show()
```

The exogenous-information impulse response is hump shaped.

A small increase in $\tau_\varepsilon$ lowers the response on impact and one period later and raises the responses at all later horizons.

Huo's Figure 2 shows that at $\tau_\varepsilon = 0.2$ the hump is more pronounced and peaks later than with exogenous information.

### Townsend's industry equilibrium

{cite:t}`Huo2026algebraic` (Section 4.2) studies a version of Townsend's model with a continuum of industries indexed by $i$, each with a continuum of identical firms.

The model of {doc}`knowing_forecasts_of_others` has two industries.

Here, firms in industry $i$ see the price in their own industry,

$$
p_{it} = \theta_t + \tau_u^{-1/2} u_{it} - b_1 f_0 K_{it} ,
$$

where $K_{it}$ is the industry's capital stock, $b_1 f_0$ corresponds to $b f$ in {doc}`knowing_forecasts_of_others`, and $u_{it}$ is an industry-specific demand shock that corresponds to $\epsilon^i_t$ there.

They also see an aggregate price index measured with a common error,

$$
\int p_{it} \, di + \tau_\varepsilon^{-1/2} \varepsilon_t = \theta_t - b_1 f_0 K_t + \tau_\varepsilon^{-1/2} \varepsilon_t .
$$

The demand shock $\theta_t$ follows $\theta_t = \rho \theta_{t-1} + \eta_t$.

A firm's investment rule has the form $k_{i,t+1} = h_1 k_{it} + h_2 K_{it} + h_3 E_{it}[\theta_t]$, where $h_1$, $h_2$, and $h_3$ are composite structural parameters.

Imposing $k_{it} = K_{it}$ and defining $a_{it} = k_{i,t+1}/h_3$ gives the best response

$$
a_{it} = E_{it}[\theta_t] + \delta a_{i,t-1}, \qquad \delta = h_1 + h_2 ,
$$

a case of {eq}`ae-general-br` with $\beta(L) = \delta L$ and $\gamma(L) = 0$.

A firm knows its own industry's capital, so its signals are

$$
x_{1it} = \theta_t + \tau_u^{-1/2} u_{it}, \qquad x_{2it} = \theta_t - \kappa_T a_{t-1} + \tau_\varepsilon^{-1/2} \varepsilon_t ,
$$

where $\kappa_T = b_1 f_0 h_3$.

The second signal is public, and it contains the lagged aggregate action.

Two aggregate shocks, $\eta_t$ and $\varepsilon_t$, drive the economy, and the law of motion is $a_t = g_\eta(L) \eta_t + g_\varepsilon(L) \varepsilon_t$.

The price index carries a common measurement error that never becomes public, so the price index never reveals $\theta_t$, and firms in different industries never come to share a common forecast.

The public signal violates Assumption 2, but Huo derives the system {eq}`ae-general-system` by another argument, and his results still hold.

Huo's Proposition 4.3 shows that $g_\eta(z)$ and $g_\varepsilon(z)$ are algebraic functions of degree three, one less than the bound $m + 2 = 4$ for $m = 2$ aggregate shocks.

The constants $g_\eta(\rho)$, $\operatorname{Var}(a_t)$, $q(1)$, and $q(-1)$ solve double-root conditions at $z = \pm 1$.

Huo writes $g_1$ and $g_2$ for $g_\eta$ and $g_\varepsilon$ and draws the lesson for Sargent's approximation (p. 25):

> This proposition shows that the equilibrium response functions $g_1(z)$ and $g_2(z)$ are algebraic functions of degree 3. This result explains why there are no finite-ARMA representations for them. A finite ARMA approximation as in Sargent (1991) can be arbitrarily close to the true equilibrium but can never exactly replicate it.

Huo computes the response of aggregate capital to the measurement error $\varepsilon_t$ at Townsend's parameter values for high and low adjustment costs.

He compares the exact algebraic solution with Townsend's approximations in which shocks become public after $j = 2$ and $j = 20$ periods.

The differences between the exact solution and the $j = 20$ approximation are negligible, so Townsend's approximation is accurate, which also confirms the numerical findings of {cite:t}`sargent91_equilibrium`.

The result is consistent with {cite:t}`ChahrourJurado2025`, who proved that this equilibrium has no finite-state representation.

{ref}`ae_ex1` applies Townsend's device to the economy of {ref}`ae_example`.

### Asset prices

{cite:t}`Huo2026algebraic` (Section 4.3) studies the version of the asset-pricing models of {cite:t}`Futia1981` and {cite:t}`singleton87` that {cite:t}`Nimark2017` uses.

The price satisfies

$$
p_t = \beta \int E_{it} [p_{t+1}] \, di - \theta_t - \tau_\varepsilon^{-1/2} \varepsilon_t ,
$$

where $\theta_t = \rho\theta_{t-1} + \eta_t$ is a persistent fundamental and $\varepsilon_t$ is an i.i.d. noise-trader shock.

Traders see a private signal $x_{1it} = \theta_t + \tau_u^{-1/2} u_{it}$ and the price $p_t$.

The noise-trader shock keeps the price from revealing $\theta_t$, as a noisy supply of the risky asset does in the model of {cite:t}`GrossmanStiglitz1980` studied in {doc}`grossman_stiglitz` and in the economy with many assets of {doc}`noisy_rational_expectations`.

Defining $a_{it} = E_{it}[p_{t+1}]$ and $a_t = \int a_{it} \, di$ gives $p_t = \beta a_t - \theta_t - \tau_\varepsilon^{-1/2} \varepsilon_t$.

Because $E_{it}[\theta_{t+1}] = \rho E_{it}[\theta_t]$ and $E_{it}[\varepsilon_{t+1}] = 0$, the best response is $a_{it} = E_{it}[-\rho \theta_t + \beta a_{t+1}]$.

This is a case of {eq}`ae-general-br` with fundamental $-\rho\theta_t$, $\beta(L) = 0$, and $\gamma(L) = \beta L^{-1}$, where the $\beta$ in $\gamma(L)$ is the discount factor, a forward-looking strategic complementarity.

Let $\bar E_t = \int E_{it} \, di$ denote the average expectation.

Iterating the pricing equation forward gives

$$
p_t = -\theta_t - \tau_\varepsilon^{-1/2} \varepsilon_t - \beta \bar E_t[\theta_{t+1}] - \beta^2 \bar E_t\big[\bar E_{t+1}[\theta_{t+2}]\big] - \cdots ,
$$

and the law of iterated expectations does not reduce $\bar E_t\big[\bar E_{t+1}[\theta_{t+2}]\big]$ to $\bar E_t[\theta_{t+2}]$, because traders have different information.

{doc}`intermediate:adam_marcet` studies the same failure of the law of iterated expectations when investors hold different probability models instead of different information.

The law of motion is $a_t = g_\eta(L) \eta_t + g_\varepsilon(L) \varepsilon_t$.

As in Townsend's model, a public signal, here the price, violates Assumption 2, and Huo's results still hold.

Huo's Proposition 4.4 shows that $g_\eta(z)$ and $g_\varepsilon(z)$, and therefore the transfer functions from $\eta_t$ and $\varepsilon_t$ to the price, are algebraic of degree at most three.

In this application the double-root conditions at $z = \pm 1$ do not determine the three unknown constants $g_\eta(\rho)$, $g_\varepsilon(0)$, and $g_\varepsilon(\beta)$.

Huo considers equilibrium branches that pass through a double root of his cubic at some point $z_c \in (-1, 1)$, where the cubic and its derivatives with respect to the unknown function and with respect to $z$ all vanish, and he uses arithmetic-genus accounting to explain why such points are natural to expect.

These conditions add three equations and two unknowns, $z_c$ and the value of the branch there, so that seven equations determine seven unknowns: the three constants, the endpoint values at $z = \pm 1$, and the two new unknowns.

Huo (p. 28) describes the price responses to the two shocks:

> Under incomplete information, the response to $\eta_t$ is initially dampened and exhibits momentum as agents gradually learn about the fundamental. In contrast, the response to $\varepsilon_t$ is amplified because agents attribute part of the observed price movement to persistent changes in fundamentals, causing them to overreact to the transitory disturbance.

Huo's Proposition 4.5 shows that the price $p_t$ has a rational spectral density and is observationally equivalent to the ARMA(1,1) process

$$
p_t = \rho p_{t-1} + \upsilon_t - \lambda \upsilon_{t-1}, \qquad \upsilon_t \sim {\mathcal N}(0, \sigma_\upsilon^2) ,
$$

where $\lambda \in (-1, 1)$, $\sigma_\upsilon^2 (1 + \lambda^2) = (1 + \rho^2) \varpi_1 + \varpi_2$, and $\sigma_\upsilon^2 \lambda = \rho \varpi_1$.

The constants $\varpi_1 = \tau_\varepsilon^{-1} - \beta \tau_\varepsilon^{-1/2} g_\varepsilon(0)$ and $\varpi_2 = [1 - \beta (1 - \rho^2) g_\eta(\rho)]/(1 - \beta\rho)$, which Huo writes $\omega_1$ and $\omega_2$, contain only two of the unknown equilibrium moments, $g_\eta(\rho) = \operatorname{Cov}(a_t, \theta_t)$ and $g_\varepsilon(0) = \operatorname{Cov}(a_t, \varepsilon_t)$.

With perfect information, the price is also ARMA(1,1) with autoregressive coefficient $\rho$.

Huo's Figure 5 shows that the two univariate representations have similar impulse responses: "Although informational frictions substantially alter the responses to the underlying shocks, the unconditional price dynamics remain similar" (pp. 29–30).

Huo (p. 29) explains why the price process is simple:

> Although heterogeneous beliefs and learning from prices generate infinite-dimensional responses to individual shocks, prices themselves are publicly observed. Their history therefore forms part of agents' common information, which, in this model, restricts the complexity of unconditional price dynamics and delivers a rational spectrum. This property need not survive when agents observe prices with idiosyncratic noise.

An econometrician who sees only prices can fit a low-order ARMA model, but cannot recover the structural responses from it.

The innovation $\upsilon_t$ is a one-sided distributed lag of current and past $\eta_t$ and $\varepsilon_t$, and one innovation cannot reveal two shocks.

{doc}`supply_demand_var`, {doc}`hs_invertibility_example`, and {doc}`cons_news` study other economies in which the shocks that agents see differ from the innovations in an econometrician's data.

(ae-multiple)=
### Multiple equilibria

As Step 4 explains, each admissible solution of {eq}`ae-endpoints` delivers a distinct candidate equilibrium.

{cite:t}`Huo2026algebraic` (Section 4.4) uses this property to construct multiple equilibria in the economy of {ref}`ae_example` with $\alpha = 0.5$, $\tau_u = 0.1$, and $\tau_\varepsilon = 7$.

For $\rho$ between about $0.48$ and $0.535$, the endpoint conditions have three admissible solutions.

Huo notes that each solution for the constants delivers a candidate that must still satisfy the remaining equilibrium conditions.

The code below verifies each candidate by starting the brute-force iteration of `kalman_equilibrium` from the candidate's impulse response and checking that one step of the iteration leaves it unchanged.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Impulse responses in three equilibria
    name: fig-ae-multiple
---
ρ_m, α_m, τ_u_m, τ_ε_m = 0.53, 0.5, 0.1, 7.0
χ_m, b_m = primitives(ρ_m, α_m, τ_u_m, τ_ε_m)
sols_m = solve_constants(ρ_m, α_m, τ_u_m, τ_ε_m)

fig, ax = plt.subplots(figsize=(7, 4))
for x, name in zip(sols_m, ['low', 'middle', 'high']):
    ω_, κ_ = x[0], x[1]
    g_m = impulse_response(taylor_coefficients(ω_, κ_, ρ_m, χ_m, b_m, 60), ρ_m)
    var_m = (τ_u_m / τ_ε_m) / ω_ - b_m + κ_ / (1 - ρ_m**2)
    print(f"{name:6s}: g(0) = {ω_:.4f},  g(ρ) = {κ_ / (1 - ρ_m**2):.4f},  "
          f"Var(a) = {var_m:.4f}")
    ax.plot(g_m[:21], lw=2, label=name)
    # one step of the iteration; raises an error if the change exceeds tol
    g_check = kalman_equilibrium(ρ_m, α_m, τ_u_m, τ_ε_m, g_init=g_m[:60],
                                 max_iter=1, tol=1e-8)
    print(f"        fixed point of the time-domain map: "
          f"max change = {np.max(np.abs(g_check - g_m[:60])):.1e}")
ax.set_xlabel('periods after shock')
ax.set_ylabel('response of $a_t$ to $\\eta_0 = 1$')
ax.legend()
plt.show()
```

One step of the iteration changes none of the three impulse responses by more than $10^{-8}$, so all three candidates are equilibria.

Huo (pp. 30–31) describes the mechanism:

> If agents anticipate that aggregate activity tracks fundamentals closely, these histories are more informative. Agents consequently learn more from endogenous signals and respond more strongly to fundamentals, validating the anticipated response. When sufficiently strong, this feedback can support multiple self-fulfilling equilibria.

In the economy of {doc}`intermediate:uncertainty_traps`, the number of active firms determines how precisely their output reveals the fundamental, and low activity and high uncertainty reinforce each other.

Here the strength of the aggregate response determines how much $x_{2it}$ reveals about past innovations.

In static models with endogenous information, multiple equilibria differ in how strongly agents respond to signals.

Here they also differ in the shape and persistence of impulse responses.

In the low equilibrium, the response declines from impact, with no hump.

The middle and high responses both peak one period after the shock; the high response is about three times larger than the middle one and decays faster.

In this example the equilibrium is unique when $\rho = 0$; agents who learn from the history of aggregate activity about a persistent fundamental generate the multiplicity.

{ref}`ae_ex2` traces the solutions as $\rho$ varies and asks which equilibria an iterative time-domain algorithm finds.

## Relation to earlier work

* Huo computes Townsend's revelation approximation and finds it accurate, which he says also confirms the numerical findings of {cite:t}`sargent91_equilibrium`; the exact equilibrium lies outside the class of ARMA laws of motion in which Sargent computed fixed points.
* {cite:t}`kasa`, {cite:t}`KasaWalkerWhiteman2014`, and {cite:t}`RondinaWalker2021` worked in the frequency domain; Huo (p. 2) describes such approaches as "exploiting the zero structure of the mapping from shocks to observed signals," and {cite:t}`HuoTakayama2025` (p. 3142) write that this line of work typically treats the case in which the number of signals equals the number of shocks and constructs the fundamental representation with Blaschke matrices, which flip zeros from inside to outside the unit circle, as in {eq}`sdvar-blaschke` of {doc}`supply_demand_var`.
  Huo's method does not require a spectral factorization or a guess about where the zeros of the equilibrium transfer function lie.
* {cite:t}`HuoTakayama2025` proved that with exogenous signals that follow finite-order ARMA processes the equilibrium has a finite-state representation, even though higher-order expectations matter, and that the example of {ref}`ae_example` has no finite-state representation.
* {cite:t}`HuoPedroni2020` showed that with exogenous signals the equilibrium strategy solves a single agent's forecasting problem; {doc}`single_judge` describes their result.
* {cite:t}`HuoPedroni2023` studied firms that learn from past prices and found that prices reveal the shock when the impact response is large enough; otherwise the equilibrium has no finite-state representation.

{cite:t}`HuoPedroni2023` (p. 114) describe their method of proving that no finite-state representation exists:

> We obtain this result with a proof by contradiction: assuming the equilibrium process has a finite number of inside roots, we show that the implied actual outcome always contains more inside roots than initially conjectured.

Huo's algebraic characterization describes the equilibria that lie outside the rational class.

## Exercises

```{exercise}
:label: ae_ex1

{cite:t}`townsend` approximated his equilibrium by assuming that the hidden shock becomes public after a fixed number of periods.

Apply this device to the economy of {ref}`ae_example` with $\rho = 0.7$, $\alpha = 0.4$, $\tau_u = 0.4$, and $\tau_\varepsilon = 3$: suppose that at each date $t$ every agent learns $\eta_{t-j}$.

1. Show that in the equilibrium of the approximating economy $g_s = \rho^s$ for $s \geq j$.
1. Use `kalman_equilibrium` with the argument `reveal=j` to compute the equilibrium for $j = 1, 2, 3, 5, 10, 20$.
1. Plot the impulse responses for $j = 1, 2, 5$ together with the algebraic solution, and report the largest absolute difference from the algebraic solution for each $j$.
```

```{solution-start} ae_ex1
:class: dropdown
```

At date $t$ every agent knows $\eta_{t-s}$ for $s \geq j$.

The part of the target $d_t$ that depends on those shocks is known, and the part of $x_{2it}$ that depends on them can be subtracted, so an agent's response to a known $\eta_{t-s}$ is $(1-\alpha)\rho^s + \alpha g_s$.

Aggregating gives $g_s = (1-\alpha)\rho^s + \alpha g_s$, so $g_s = \rho^s$, the full-information response.

Making $\eta_{t-j}$ public at $t$ adds a noiseless observation $e_{j+1}' \xi_t$ to each agent's signals.

The function `kalman_equilibrium` adds that row to $G$ and a zero to the noise variances.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(g[:16], 'k', lw=3, label='algebraic')
for j_rev in [1, 2, 3, 5, 10, 20]:
    g_rev = kalman_equilibrium(ρ, α, τ_u, τ_ε, reveal=j_rev)
    print(f"j = {j_rev:2d}:  max |difference| = "
          f"{np.max(np.abs(g_rev[:40] - g[:40])):.2e}")
    if j_rev in (1, 2, 5):
        ax.plot(g_rev[:16], lw=1.5, ls='--', label=f'public after j = {j_rev}')
ax.set_xlabel('periods after shock')
ax.set_ylabel('response of $a_t$ to $\\eta_0 = 1$')
ax.legend()
plt.show()
```

When $\eta_{t-1}$ becomes public, the approximation understates the impact response and overstates the response one period later, when it jumps to the full-information value $\rho$.

The error falls quickly as $j$ rises, to about $10^{-2}$ when $j = 3$ and $10^{-6}$ when $j = 20$.

{cite:t}`Huo2026algebraic` finds the same pattern in Townsend's model.

The approximating economy imposes $g_s = \rho^s$ for $s \geq j$, and revealing old shocks also changes how agents infer recent ones.

In the exact equilibrium the gap $g_s - \rho^s$ is of order $s^{-3/2} R^{-s}$, as the section on algebraic impulse responses shows, so for large $j$ the imposed tail is nearly right and the distortion that it induces at short horizons is small.

```{solution-end}
```

```{exercise}
:label: ae_ex2

Take $\alpha = 0.5$, $\tau_u = 0.1$, and $\tau_\varepsilon = 7$.

1. For a grid of values of $\rho$ between $0.46$ and $0.54$, use `solve_constants` to find all admissible solutions of the endpoint conditions {eq}`ae-endpoints`, and plot $g(0) = \omega$ and $g(\rho) = \kappa/(1-\rho^2)$ against $\rho$.
1. At $\rho = 0.53$, run `kalman_equilibrium` from the initial guesses $g_j = s \rho^j$ for $s = 0.05, 0.15, 0.3, 0.6, 1$.
   Which of the three equilibria does the iteration find?
1. Explain why the iteration does not find the middle equilibrium.
```

```{solution-start} ae_ex2
:class: dropdown
```

```{code-cell} ipython3
α_m, τ_u_m, τ_ε_m = 0.5, 0.1, 7.0
ρ_grid = np.linspace(0.46, 0.54, 17)

fig, ax = plt.subplots(figsize=(7, 4))
for ρ_ in ρ_grid:
    for x in solve_constants(ρ_, α_m, τ_u_m, τ_ε_m, n_starts=150):
        ax.plot(ρ_, x[0], 'o', color='C0', ms=4)
        ax.plot(ρ_, x[1] / (1 - ρ_**2), 's', color='C1', ms=4)
ax.plot([], [], 'o', color='C0', label=r'$g(0)$')
ax.plot([], [], 's', color='C1', label=r'$g(\rho)$')
ax.set_xlabel(r'$\rho$')
ax.legend()
plt.show()
```

The endpoint conditions have one admissible solution for low and high values of $\rho$ and three in between.

```{code-cell} ipython3
ρ_m = 0.53
for s in [0.05, 0.15, 0.3, 0.6, 1.0]:
    g_it = kalman_equilibrium(ρ_m, α_m, τ_u_m, τ_ε_m,
                              g_init=s * ρ_m**np.arange(60))
    print(f"s = {s:4.2f}:  g(0) = {g_it[0]:.4f},  "
          f"g(ρ) = {np.sum(g_it * ρ_m**np.arange(60)):.4f}")
```

Starting from small responses, the iteration converges to the low equilibrium; starting from large responses, it converges to the high equilibrium.

The iteration never finds the middle equilibrium.

The iteration maps a perceived impulse response $g$ into the impulse response $\mathcal T(g)$ that agents' optimal filtering generates, and the damped iteration replaces $g$ by $\frac{1}{2}\big(g + \mathcal T(g)\big)$.

Near a fixed point, the damped map converges if every eigenvalue of $\frac{1}{2}(I + J)$ lies inside the unit circle, where $J$ is the Jacobian of $\mathcal T$.

The next cell computes $J$ at each equilibrium by finite differences, with impulse responses truncated at 30 lags.

Calling `kalman_equilibrium` with `max_iter=1` and `tol=np.inf` returns one undamped step $\mathcal T(g)$.

```{code-cell} ipython3
N_j, h_fd = 30, 1e-6
χ_m, b_m = primitives(ρ_m, α_m, τ_u_m, τ_ε_m)
step = lambda g: kalman_equilibrium(ρ_m, α_m, τ_u_m, τ_ε_m, N=N_j, g_init=g,
                                    max_iter=1, tol=np.inf)
for x, name in zip(solve_constants(ρ_m, α_m, τ_u_m, τ_ε_m), ['low', 'middle', 'high']):
    g_eq = impulse_response(taylor_coefficients(x[0], x[1], ρ_m, χ_m, b_m, N_j), ρ_m)
    base = step(g_eq)
    J_fd = np.column_stack([(step(g_eq + h_fd * e) - base) / h_fd for e in np.eye(N_j)])
    eigvals, eigvecs = np.linalg.eig(J_fd)
    k = np.argmax(eigvals.real)
    radius = np.max(np.abs(0.5 * (1 + eigvals)))
    print(f"{name:6s}: largest eigenvalue of J = {eigvals[k].real:.4f},  "
          f"spectral radius of the damped map = {radius:.4f}")
    if name == 'middle':
        vec = eigvecs[:, k].real
        vec = vec / vec[np.argmax(np.abs(vec))]
        print("        eigenvector, lags 0-9:", np.round(vec[:10], 2))
```

At the low and high equilibria, the spectral radius of the damped map is below one, so the iteration converges to them from nearby starting points.

At the middle equilibrium, $J$ has an eigenvalue of about $1.02$, the damped map has an eigenvalue of about $1.01$, and a perturbation along the corresponding eigenvector grows.

The eigenvector raises the response at lags 0 to 4 and lowers it at lags 5 to 8, so the instability concerns the shape of the impulse response, not only its scale.

{doc}`intermediate:bounded_rationality` calls a rational expectations equilibrium E-stable if every eigenvalue of the Jacobian of the map from perceived to actual laws of motion has real part less than one.

For perceived laws of motion described by the first 30 impulse response coefficients, the low and high equilibria are E-stable and the middle equilibrium is not.

The algebraic method finds the middle equilibrium because it solves the equilibrium conditions directly instead of iterating on them.

```{solution-end}
```

```{exercise}
:label: ae_ex3

Consider the economy of the comparative statics application, in which the exogenous signal concerns the level $\theta_t$.

1. Show that $\psi = 1 - 2\rho\vartheta + \rho\vartheta^3 < 0$ for some $\vartheta \in (0, \rho)$ only if $\rho > \frac{3}{4}\sqrt{3/2} \approx 0.919$.
1. Take $\rho = 0.95$ and $\alpha = 0.8$, and find the values of $\tau_u$ for which $\psi < 0$.
1. For $\rho = 0.8$, $\alpha = 0.8$, and $\tau_u = 0.05$, compute the equilibrium at $\tau_\varepsilon = 10^{-3}$ with `kalman_equilibrium(..., signal='level')`, and compare $(g_j(\tau_\varepsilon) - g_j(0))/\tau_\varepsilon$ with the formula of Huo's Proposition 4.2.
   Use the AR(2) solution {eq}`ae-ar2` as the initial guess and $N = 120$.
   Huo's value $\rho = 0.95$ would require a much longer truncation.
```

```{solution-start} ae_ex3
:class: dropdown
```

For fixed $\rho$, $\psi(\vartheta) = 1 - 2\rho\vartheta + \rho\vartheta^3$ has derivative $\rho(3\vartheta^2 - 2)$, so it is minimized at $\vartheta = \sqrt{2/3}$, where $\psi = 1 - \frac{4}{3}\sqrt{2/3}\,\rho$.

The minimum is negative if and only if $\rho > \frac{3}{4}\sqrt{3/2} \approx 0.9186$.

Because $\sqrt{2/3} \approx 0.816 < \rho$ for such $\rho$, the minimizer lies in $(0, \rho)$.

The root $\vartheta$ falls from $\rho$ toward zero as $(1-\alpha)\tau_u$ rises, so $\psi < 0$ on an interval of values of $\tau_u$.

```{code-cell} ipython3
ρ_c, α_c = 0.95, 0.8
τ_grid = np.linspace(0.001, 1.0, 2000)
ψ_grid = np.array([irf_derivative(ρ_c, α_c, τ, 2)[1] for τ in τ_grid])
neg = τ_grid[ψ_grid < 0]
print(f"ψ < 0 for τ_u in ({neg.min():.3f}, {neg.max():.3f})")
```

```{code-cell} ipython3
ρ_d, α_d, τ_u_d, h = 0.8, 0.8, 0.05, 1e-3
N_d = 120
g_0 = exog_irf(ρ_d, α_d, τ_u_d, N_d)
g_h = kalman_equilibrium(ρ_d, α_d, τ_u_d, h, N=N_d, signal='level', g_init=g_0)
dg_fd = (g_h - g_0) / h
dg_formula, ψ_d = irf_derivative(ρ_d, α_d, τ_u_d, N_d)

print(f"ψ = {ψ_d:.4f}")
print("finite difference:", np.round(dg_fd[:8], 5))
print("Proposition 4.2  :", np.round(dg_formula[:8], 5))
```

The finite differences agree with Huo's formula.

At these parameter values $\psi > 0$, so a more precise endogenous signal raises the response at every horizon.

```{solution-end}
```
