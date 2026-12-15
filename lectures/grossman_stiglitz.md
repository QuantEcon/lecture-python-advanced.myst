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

(grossman_stiglitz)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Costly Information and Informationally Efficient Markets

```{contents} Contents
:depth: 2
```

## Overview

A market is informationally efficient if, in the words that Grossman and Stiglitz (p. 404) attribute to efficient markets theorists, citing {cite:t}`Fama1970` (p. 383), "at any time prices fully reflect all available information."

{cite:t}`GrossmanStiglitz1980`, "On the Impossibility of Informationally Efficient Markets," begin with a question and an answer (p. 393):

> If competitive equilibrium is defined as a situation in which prices are such that all arbitrage profits are eliminated, is it possible that a competitive economy always be in equilibrium? Clearly not, for then those who arbitrage make no (private) return from their (privately) costly activity. Hence the assumptions that all markets, including that for information, are always in equilibrium and always perfectly arbitraged are inconsistent when arbitrage is costly.

Their alternative is (p. 393):

> We propose here a model in which there is an equilibrium degree of disequilibrium: prices reflect the information of informed individuals (arbitrageurs) but only partially, so that those who expend resources to obtain information do receive compensation.

They describe what the price system does (p. 393):

> Thus the price system makes publicly available the information obtained by informed individuals to the uniformed [sic]. In general, however, it does this imperfectly; this is perhaps lucky, for were it to do it perfectly, an equilibrium would not exist.

This lecture is a sequel to {doc}`intermediate:information_market_equilibrium`, which studies {cite:t}`kihlstrom_mirman1975`.

Kihlstrom and Mirman ask when an equilibrium price transmits an insider's private information to outside observers.

Their {ref}`price revelation theorem <intermediate:price_revelation_theorem>` says that the price is a sufficient statistic for the insider's signal, in Blackwell's sense ({doc}`intermediate:blackwell_kihlstrom`), if and only if the map from the insider's posterior to the price is one to one.

The map need be one to one only on the set of posteriors that the signal can generate.

In their economy the uninformed traders hold fixed beliefs and do not learn from the price.

{doc}`intermediate:information_market_equilibrium` also describes what happens when uninformed traders know how the price depends on the insider's information and condition on the price.

Equilibrium then becomes a rational expectations equilibrium, and in the economy of {cite:t}`grossman1976` the price reveals all of the informed traders' information.

In Grossman's economy each trader sees a different private signal, information is free, and the supply of the risky asset is fixed.

Grossman and Stiglitz place their model in a line of work that includes these papers (p. 393):

> Our model can be viewed as an extension of the noisy rational expectations model introduced by Robert Lucas and applied to the study of information flows between traders by Jerry Green (1973); Grossman (1975, 1976, 1978); and Richard Kihlstrom and Leonard Mirman.

Lucas's model is that of {cite:t}`LucasNeutrality1972`.

Relative to Grossman's economy, Grossman and Stiglitz make three changes:

* all informed traders observe the same signal,
* information costs $c$ to acquire, and each trader decides whether to buy it, and
* the supply of the risky asset is random, which keeps the price from revealing all of the information of informed traders.

Grossman and Stiglitz call the randomness of supply noise.

The fraction of traders that buy information then becomes an equilibrium outcome, and so does the informativeness of the price.

Grossman and Stiglitz state seven conjectures about an equilibrium in which traders choose whether to buy information (pp. 394–395) and study them in an example with constant absolute risk aversion and normal random variables.

In this lecture we

* derive the demands of informed and uninformed traders that have constant absolute risk aversion,
* derive the equilibrium price for a given fraction of informed traders and show that it conveys the same information as a noisy version of the informed traders' signal,
* compute the expected utilities of informed and uninformed traders and check the formula against a brute-force computation,
* solve for the equilibrium fraction of informed traders and the equilibrium informativeness of the price,
* reproduce the comparative statics of Grossman and Stiglitz, including their result that more noise leaves the equilibrium informativeness of the price unchanged,
* show why an equilibrium fails to exist when the price can reveal everything,
* study the volume of trade,
* describe their argument that adding securities can destroy equilibrium, and
* show how this economy maps into Admati's.

Some of the printed formulas of Grossman and Stiglitz contain slips, and one part of their Theorem 6 does not hold.

We state correct versions, check them numerically, and record each discrepancy in a footnote or in the text.

This lecture is also a prequel to {doc}`noisy_rational_expectations`, which studies {cite:t}`Admati1985`, an economy with many risky assets and investors with different private signals.

{ref}`gs_ex1` asks whether uninformed traders that iterate on their beliefs about the price function would find the equilibrium, a question about learning a rational expectations equilibrium of the kind that {doc}`intermediate:ls_learning` studies.

{doc}`intermediate:rational_learning_re` repeats a version of this economy, with a fixed supply, at many dates and studies Bayesian learning within a rational expectations equilibrium, in which traders already know the price function for each value of an unknown parameter.

The lecture uses the formulas for conditional normal distributions in {doc}`intermediate:multivariate_normal` and the perceived and actual laws of motion of {doc}`intermediate:rational_expectations`.

We use the notation of Grossman and Stiglitz, which differs from that of {doc}`noisy_rational_expectations`; the section {ref}`From one asset to many <gs-one-to-many>` lists the differences.

We use the following imports.

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from collections import namedtuple

np.set_printoptions(precision=4, suppress=True)
```

## The economy

### Assets, traders, and information

Traders live for one period.

A safe asset pays $R$ per unit, and its price is one.

A risky asset with price $P$ pays

$$
u = \theta + \varepsilon ,
$$

where $\theta$ is observable at a cost $c$ and $\varepsilon$ is not observable.

The variables $\theta$, $\varepsilon$, and the per capita supply $x$ of the risky asset are independent normal random variables,

$$
\theta \sim {\mathcal N}(\bar \theta, \sigma_\theta^2), \qquad
\varepsilon \sim {\mathcal N}(0, \sigma_\varepsilon^2), \qquad
x \sim {\mathcal N}(\bar x, \sigma_x^2) .
$$

We write $\sigma_u^2 = \sigma_\theta^2 + \sigma_\varepsilon^2$ for the variance of the payoff.

A continuum of traders have the same utility function and the same opportunity to buy information; they differ only in endowments.

Trader $i$ is endowed with $\bar M_i$ units of the safe asset and $\bar X_i$ units of the risky asset, so its initial wealth is $W_{0i} = \bar M_i + P \bar X_i$.

Each trader's endowment $\bar X_i$ is independent of $(\theta, \varepsilon, x)$, as their Theorem 2 assumes; in particular a trader learns nothing about $x$ from its own endowment (their footnote 9).

A trader that holds $M_i$ units of the safe asset and $X_i$ units of the risky asset satisfies $M_i + P X_i = W_{0i}$ and ends the period with wealth

$$
W_{1i} = R M_i + u X_i = R W_{0i} + (u - RP) X_i .
$$

Every trader has utility $V(W) = -e^{-aW}$, where $a > 0$ is the coefficient of absolute risk aversion.

A fraction $\lambda$ of traders pay $c$ units of the safe asset at the start of the period and observe $\theta$; the remaining traders observe only the price.

### Demands

For a normal random variable $W$, $E[-e^{-aW}] = -\exp\left( -a \left( E W - \frac{a}{2} \operatorname{Var} W \right) \right)$, so a trader whose terminal wealth $W$ is normal maximizes the mean of $W$ minus $a/2$ times the variance of $W$.

Because $\varepsilon$ is independent of $(\theta, x)$, the price tells an informed trader nothing about $u$ beyond what $\theta$ tells it.

Conditional on $\theta$ and $P$, $W_{1i}$ is normal with mean $R W_{0i} + X_i(\theta - RP)$ and variance $X_i^2 \sigma_\varepsilon^2$.

An informed trader therefore maximizes $X_I(\theta - RP) - \frac{a}{2} X_I^2 \sigma_\varepsilon^2$ and demands

```{math}
:label: gs-informed

X_I(P, \theta) = \frac{\theta - RP}{a \sigma_\varepsilon^2} .
```

An uninformed trader conditions on the price.

If $u$ and $P$ are jointly normal, the same argument gives

```{math}
:label: gs-uninformed

X_U(P) = \frac{E[u \mid P] - RP}{a \operatorname{Var}(u \mid P)} .
```

Neither demand depends on wealth.

Both are the mean-variance portfolio rule {eq}`risky-portfolio` of {doc}`black_litterman` with risk aversion $\delta = a$, and they are the one-asset versions of the demand {eq}`nre-demand` of {doc}`noisy_rational_expectations`.

### Equilibrium for a given fraction of informed traders

For a given $\lambda$, an equilibrium price is a function $P_\lambda(\theta, x)$ such that per capita demand equals per capita supply for all $(\theta, x)$,

```{math}
:label: gs-clearing

\lambda X_I(P_\lambda, \theta) + (1 - \lambda) X_U(P_\lambda) = x ,
```

where the uninformed traders compute $E[u \mid P]$ and $\operatorname{Var}(u \mid P)$ from the joint distribution of $u$ and $P_\lambda$.

Grossman and Stiglitz interpret the price function as a "statistical equilibrium" (p. 396):[^asterisk]

> If over time uninformed traders observe many realizations of $(u^*, P_\lambda^*)$, then they learn the joint distribution of $(u^*, P_\lambda^*)$. After all learning about the joint distribution of $(u^*, P_\lambda^*)$ ceases, all traders will make allocations and form expectations such that this joint distribution persists over time.

Define

```{math}
:label: gs-w

w_\lambda = \theta - \frac{a \sigma_\varepsilon^2}{\lambda} (x - \bar x) .
```

Because

$$
\frac{\lambda}{a \sigma_\varepsilon^2} \theta - x = \frac{\lambda}{a \sigma_\varepsilon^2} w_\lambda - \bar x ,
$$

the market-clearing condition {eq}`gs-clearing` can be written

$$
\frac{\lambda}{a \sigma_\varepsilon^2} (w_\lambda - R P_\lambda) - \bar x + (1 - \lambda) \frac{E[u \mid P_\lambda] - R P_\lambda}{a \operatorname{Var}(u \mid P_\lambda)} = 0 .
$$

The informed signal $\theta$ and the supply $x$ enter only through $w_\lambda$.

Their Theorem 1 states that an equilibrium price function of the form $P_\lambda = \alpha_1 + \alpha_2 w_\lambda$ with $\alpha_2 > 0$ exists.

To prove it, suppose that $P_\lambda$ is a strictly increasing function of $w_\lambda$.

Then observing $P_\lambda$ is equivalent to observing $w_\lambda$, so $E[u \mid P_\lambda] = E[u \mid w_\lambda]$ and $\operatorname{Var}(u \mid P_\lambda) = \operatorname{Var}(u \mid w_\lambda)$, and market clearing gives the price explicitly (their (A10)):

```{math}
:label: gs-price

P_\lambda = \frac{\dfrac{\lambda}{a \sigma_\varepsilon^2} w_\lambda + (1 - \lambda) \dfrac{E[u \mid w_\lambda]}{a \operatorname{Var}(u \mid w_\lambda)} - \bar x}
{R \left[ \dfrac{\lambda}{a \sigma_\varepsilon^2} + \dfrac{1 - \lambda}{a \operatorname{Var}(u \mid w_\lambda)} \right]} .
```

Because $u$, $\theta$, and $w_\lambda$ are jointly normal, $E[u \mid w_\lambda] = E[\theta \mid w_\lambda]$ is a linear function of $w_\lambda$, with a positive slope because $\operatorname{Cov}(\theta, w_\lambda) = \sigma_\theta^2 > 0$, and $\operatorname{Var}(u \mid w_\lambda)$ does not depend on $w_\lambda$; {eq}`gs-varuw` below gives both.

Hence $P_\lambda = \alpha_1 + \alpha_2 w_\lambda$ with $\alpha_2 > 0$, which confirms the supposition and proves the theorem.

Grossman and Stiglitz state its content (p. 397):

> The importance of Theorem 1 rests in the simple characterization of the information in the equilibrium price system: $P_\lambda^*$ is informationally equivalent to $w_\lambda^*$.

The price conveys $\frac{\lambda}{a \sigma_\varepsilon^2} \theta - x$, the informed traders' aggregate response to their signal minus supply.

The weight $\lambda/(a \sigma_\varepsilon^2)$ combines the fraction $\lambda$ of informed traders, their risk tolerance $1/a$, and the precision $1/\sigma_\varepsilon^2 = 1/\operatorname{Var}(u \mid \theta)$ of their beliefs about $u$.

When $\lambda = 0$, nobody is informed, and market clearing gives $P_0 = (\bar \theta - a \sigma_u^2 x)/R$, which conveys nothing about $\theta$.

{ref}`gs_ex1` asks whether uninformed traders that iterate on their beliefs about the price function would find $P_\lambda$.

### How informative the price is

Conditional on $\theta$, $w_\lambda$ is normal with mean $\theta$ and variance

```{math}
:label: gs-noise

\operatorname{Var}(w_\lambda \mid \theta) = \frac{a^2 \sigma_\varepsilon^4}{\lambda^2} \sigma_x^2 .
```

The price is equivalent to an observation of $\theta$ with the noise variance {eq}`gs-noise`, which rises with $a$, $\sigma_\varepsilon^2$, and $\sigma_x^2$ and falls with $\lambda$.

Grossman and Stiglitz define two ratios,

```{math}
:label: gs-mn

m = \left( \frac{a \sigma_\varepsilon^2}{\lambda} \right)^2 \frac{\sigma_x^2}{\sigma_\theta^2}, \qquad
n = \frac{\sigma_\theta^2}{\sigma_\varepsilon^2} .
```

By {eq}`gs-noise`, $m = \operatorname{Var}(w_\lambda \mid \theta)/\sigma_\theta^2$, the ratio of the noise variance to the signal variance in $w_\lambda$.

Because $\operatorname{Var} w_\lambda = \sigma_\theta^2 (1 + m)$ and $\operatorname{Cov}(w_\lambda, \theta) = \sigma_\theta^2$, the squared correlation between the price and $\theta$ is

```{math}
:label: gs-rho

\rho_\theta^2 = \frac{1}{1 + m},
```

so $m$ measures how uninformative the price is.

We call $\rho_\theta^2$ the informativeness of the price.

The squared correlation between $\theta$ and $u$ is $n/(1 + n)$, so $n$ measures the quality of the informed traders' information.

The conditional normal formulas of {doc}`intermediate:multivariate_normal` give $E[u \mid w_\lambda] = \bar \theta + (w_\lambda - \bar \theta)/(1 + m)$ and

```{math}
:label: gs-varuw

\operatorname{Var}(u \mid w_\lambda) = \sigma_\varepsilon^2 + \sigma_\theta^2 \frac{m}{1 + m} = \sigma_\varepsilon^2 \, \frac{1 + m + n m}{1 + m} .
```

Grossman and Stiglitz give these formulas as their (A11a) and (18).[^a11b]

Grossman and Stiglitz (p. 397, n. 7) call $w_\lambda$ an experiment in Blackwell's sense, the concept studied in {doc}`intermediate:blackwell_kihlstrom`:

> Formally, $w_\lambda^*$ is an experiment in the sense of Blackwell which gives information about $\theta$. It is easy to show that, *ceteris paribus*, the smaller $\operatorname{Var}(w_\lambda^* \mid \theta)$ the more "informative" (or sufficient) in the sense of Blackwell, is the experiment; see Grossman, Kihlstrom, and Mirman (p. 539).

A garbling proves the claim: if $s_1^2 < s_2^2$, an observer of a draw from ${\mathcal N}(\theta, s_1^2)$ can add independent ${\mathcal N}(0, s_2^2 - s_1^2)$ noise and obtain a draw from ${\mathcal N}(\theta, s_2^2)$, so the first experiment is sufficient for the second.

By {eq}`gs-noise`, the price of an economy with more informed traders is more informative in Blackwell's sense.

The result confirms their Conjecture 1 (p. 394): "The more individuals who are informed, the more informative is the price system."

In the language of {doc}`intermediate:information_market_equilibrium`, with $u$ as the unknown state, the price is sufficient for $\theta$ only when it is an invertible function of $\theta$ alone, which happens when $\lambda > 0$ and either $\sigma_x^2 = 0$ or $\sigma_\varepsilon^2 = 0$.

The function `market_outcome` evaluates {eq}`gs-price` and the demands {eq}`gs-informed` and {eq}`gs-uninformed`.

```{code-cell} ipython3
Market = namedtuple('Market', ['a', 'R', 'c', 'θ_bar', 'σ_θ2', 'σ_ε2', 'x_bar', 'σ_x2'])


def informativeness(mkt, λ):
    "The ratios m and n and the variance Var(u | w_λ) for a fraction λ > 0 of informed traders."
    a, σ_θ2, σ_ε2 = mkt.a, mkt.σ_θ2, mkt.σ_ε2
    n = σ_θ2 / σ_ε2
    m = (a * σ_ε2 / λ)**2 * mkt.σ_x2 / σ_θ2
    var_uw = σ_ε2 * (1 + m + n * m) / (1 + m)
    return m, n, var_uw


def market_outcome(mkt, λ, θ, x):
    "Equilibrium price, the signal w_λ, and demands of informed and uninformed traders."
    a, R, θ_bar, σ_ε2, x_bar = mkt.a, mkt.R, mkt.θ_bar, mkt.σ_ε2, mkt.x_bar
    m, n, var_uw = informativeness(mkt, λ)
    w = θ - a * σ_ε2 / λ * (x - x_bar)
    E_uw = θ_bar + (w - θ_bar) / (1 + m)
    P = ((λ * w / (a * σ_ε2) + (1 - λ) * E_uw / (a * var_uw) - x_bar)
         / (R * (λ / (a * σ_ε2) + (1 - λ) / (a * var_uw))))
    X_I = (θ - R * P) / (a * σ_ε2)
    X_U = (E_uw - R * P) / (a * var_uw)
    return P, w, X_I, X_U
```

Our baseline market has $a = 2$, $R = 1.05$, $c = 0.2$, $\bar \theta = 1$, $\sigma_\theta^2 = 1$, $\sigma_\varepsilon^2 = 0.5$, $\bar x = 1$, and $\sigma_x^2 = 0.3$.

We draw 200,000 values of $(\theta, x)$, check market clearing, and compare the sample squared correlation of $P_\lambda$ and $\theta$ with {eq}`gs-rho`.

```{code-cell} ipython3
mkt = Market(a=2.0, R=1.05, c=0.2, θ_bar=1.0, σ_θ2=1.0, σ_ε2=0.5, x_bar=1.0, σ_x2=0.3)
σ_u2 = mkt.σ_θ2 + mkt.σ_ε2

rng = np.random.default_rng(0)
θ_sim = mkt.θ_bar + np.sqrt(mkt.σ_θ2) * rng.standard_normal(200_000)
x_sim = mkt.x_bar + np.sqrt(mkt.σ_x2) * rng.standard_normal(200_000)

for λ in [0.2, 0.5, 0.9]:
    P, w, X_I, X_U = market_outcome(mkt, λ, θ_sim, x_sim)
    m, n, var_uw = informativeness(mkt, λ)
    excess = λ * X_I + (1 - λ) * X_U - x_sim
    ρ2_sample = np.corrcoef(P, θ_sim)[0, 1]**2
    print(f"λ = {λ}: max |excess demand| = {np.max(np.abs(excess)):.1e},"
          f"  corr(P, θ)^2 = {ρ2_sample:.4f},  1/(1+m) = {1 / (1 + m):.4f}")
```

Excess demand is zero up to rounding error, and the sample squared correlations agree with $1/(1 + m)$ up to sampling error.

## The market for information

### Expected utilities

A trader decides whether to buy information before it sees $\theta$, so it compares expected utilities that average over $\theta$, $\varepsilon$, and $x$.

An informed trader and an uninformed trader end the period with wealth

$$
W_{1i}^I = R(W_{0i} - c) + (u - R P_\lambda) X_I, \qquad
W_{1i}^U = R W_{0i} + (u - R P_\lambda) X_U ,
$$

respectively.

Integrating over $\varepsilon$ with {eq}`gs-informed` gives

$$
E[V(W_{1i}^I) \mid \theta, x] = -\exp\left( -a R (W_{0i} - c) - \frac{(\theta - R P_\lambda)^2}{2 \sigma_\varepsilon^2} \right),
$$

and integrating over $u$ given $w_\lambda$ with {eq}`gs-uninformed` gives

$$
E[V(W_{1i}^U) \mid w_\lambda] = -\exp\left( -a R W_{0i} - \frac{(E[u \mid w_\lambda] - R P_\lambda)^2}{2 \operatorname{Var}(u \mid w_\lambda)} \right) .
$$

The first expression depends on $(\theta, x)$ only through $\theta$ and $P_\lambda$.

Because $P_\lambda$ is a function of $w_\lambda$, initial wealth $W_{0i} = \bar M_i + P_\lambda \bar X_i$ is fixed given $w_\lambda$ and the trader's endowment, so the two expressions can be compared after integrating the first over $\theta$ given $w_\lambda$.

Conditional on $w_\lambda$, $\theta$ is normal with mean $E[u \mid w_\lambda]$ and variance $h_\lambda = \operatorname{Var}(\theta \mid w_\lambda) = \operatorname{Var}(u \mid w_\lambda) - \sigma_\varepsilon^2$.

For $z \sim {\mathcal N}(\nu, h)$ and constants $b$ and $\sigma^2 > 0$, a Gaussian integral gives[^chisq]

$$
E \exp\left( -\frac{(z - b)^2}{2 \sigma^2} \right) = \sqrt{\frac{\sigma^2}{\sigma^2 + h}} \exp\left( -\frac{(\nu - b)^2}{2 (\sigma^2 + h)} \right) .
$$


Applying the identity with $z = \theta$, $\nu = E[u \mid w_\lambda]$, $h = h_\lambda$, $b = R P_\lambda$, and $\sigma^2 = \sigma_\varepsilon^2 = \operatorname{Var}(u \mid \theta)$, so that $\sigma^2 + h_\lambda = \operatorname{Var}(u \mid w_\lambda)$, gives

$$
E[V(W_{1i}^I) \mid w_\lambda] = e^{a R c} \sqrt{\frac{\operatorname{Var}(u \mid \theta)}{\operatorname{Var}(u \mid w_\lambda)}} \; E[V(W_{1i}^U) \mid w_\lambda] .
$$

The factor does not depend on $w_\lambda$, so taking expectations gives their Theorem 2:

```{math}
:label: gs-gamma

\frac{E V(W_{1i}^I)}{E V(W_{1i}^U)} = e^{a R c} \sqrt{\frac{\operatorname{Var}(u \mid \theta)}{\operatorname{Var}(u \mid w_\lambda)}} \equiv \gamma(\lambda) .
```

Grossman and Stiglitz print $e^{ac}$ in place of $e^{aRc}$.[^aRc]

The ratio depends on neither the trader's endowment nor the realized price.

Because utility is negative, $\gamma(\lambda) > 1$ means that informed traders are worse off.

Substituting {eq}`gs-varuw` gives

```{math}
:label: gs-gamma-m

\gamma(\lambda) = e^{a R c} \left( 1 + \frac{n m}{1 + m} \right)^{-1/2} .
```

(gs-check-theorem2)=
### Checking Theorem 2

We compute the two expected utilities directly, by Gauss–Hermite quadrature over $(\theta, \varepsilon, x)$ applied to the terminal wealths, without using the derivation above, and for two different endowments.

```{code-cell} ipython3
def expected_utilities(mkt, λ, M_bar=1.0, X_bar=0.5, nodes=60):
    "Expected utilities of informed and uninformed traders, by quadrature over (θ, ε, x)."
    a, R, c = mkt.a, mkt.R, mkt.c
    z, weights = np.polynomial.hermite_e.hermegauss(nodes)
    weights = weights / weights.sum()
    θ = mkt.θ_bar + np.sqrt(mkt.σ_θ2) * z[:, None, None]
    ε = np.sqrt(mkt.σ_ε2) * z[None, :, None]
    x = mkt.x_bar + np.sqrt(mkt.σ_x2) * z[None, None, :]
    prob = weights[:, None, None] * weights[None, :, None] * weights[None, None, :]

    P, w, X_I, X_U = market_outcome(mkt, λ, θ, x)
    u = θ + ε
    W0 = M_bar + P * X_bar
    W_I = R * (W0 - c) + (u - R * P) * X_I
    W_U = R * W0 + (u - R * P) * X_U
    return np.sum(prob * -np.exp(-a * W_I)), np.sum(prob * -np.exp(-a * W_U))


for λ in [0.2, 0.5, 0.9]:
    ratios = []
    for M_bar, X_bar in [(1.0, 0.5), (-2.0, 3.0)]:
        EV_I, EV_U = expected_utilities(mkt, λ, M_bar, X_bar)
        ratios.append(EV_I / EV_U)
    _, _, var_uw = informativeness(mkt, λ)
    root = np.sqrt(mkt.σ_ε2 / var_uw)
    print(f"λ = {λ}: quadrature {ratios[0]:.6f} and {ratios[1]:.6f},"
          f"  γ(λ) = {np.exp(mkt.a * mkt.R * mkt.c) * root:.6f},"
          f"  γ with e^(ac) = {np.exp(mkt.a * mkt.c) * root:.6f}")
```

The quadrature agrees with {eq}`gs-gamma`, gives the same ratio for both endowments, and does not agree with the factor $e^{ac}$ that Grossman and Stiglitz print.

### Equilibrium in the market for information

An overall equilibrium is a pair $(\lambda, P_\lambda)$ at which no trader wants to change its decision.

When $0 < \lambda < 1$, informed and uninformed traders have equal expected utility.

When $\lambda = 0$, a trader that bought information would be no better off, and when $\lambda = 1$, a trader that stopped buying information would be no better off.

At $\lambda = 0$ the price conveys nothing, so $\operatorname{Var}(u \mid P_0) = \sigma_u^2$ and the ratio of expected utilities is $\gamma(0) = e^{aRc}/\sqrt{1 + n}$.

In terms of $\gamma$, an interior equilibrium requires

```{math}
:label: gs-equilibrium

\gamma(\lambda) = 1, \qquad 0 < \lambda < 1 .
```

The fraction $\lambda = 0$ is an equilibrium if $\gamma(0) \geq 1$, and $\lambda = 1$ is an equilibrium if $\gamma(1) \leq 1$.[^theorem3]

As $\lambda$ rises, $m$ falls, $\operatorname{Var}(u \mid w_\lambda)$ falls, and $\gamma(\lambda)$ rises (their Corollary 1).

Corollary 1 confirms their Conjecture 2 (p. 394): "The more individuals who are informed, the lower the ratio of expected utility of the informed to the uninformed."

Grossman and Stiglitz explain why $\gamma$ rises although the conjecture speaks of a lower ratio (pp. 398–399):

> This looks paradoxical; we expect the ratio of informed to uninformed expected utility to be a decreasing function of $\lambda$. But, *we have defined utility as negative*. Therefore as $\lambda$ rises, the expected utility of informed traders does go down relative to uninformed traders.

Because $\gamma$ is increasing, the overall equilibrium is unique.

Setting {eq}`gs-gamma-m` equal to one gives $nm/(1 + m) = \kappa$, where $\kappa = e^{2aRc} - 1$, and hence the equilibrium values

```{math}
:label: gs-m-star

m^* = \frac{\kappa}{n - \kappa}, \qquad 1 - \rho_\theta^2 = \frac{m^*}{1 + m^*} = \frac{\kappa}{n} .
```

Grossman and Stiglitz give these values as their (19a) and (19b).

The equilibrium informativeness $\rho_\theta^2 = 1 - \kappa/n$ depends only on $n$ and, through $\kappa$, on $a$, $R$, and $c$.

Inverting {eq}`gs-mn` gives the equilibrium fraction of informed traders,

```{math}
:label: gs-lambda-star

\lambda^* = \frac{a \sigma_\varepsilon^2 \sigma_x}{\sigma_\theta \sqrt{m^*}} ,
```

provided that it lies between zero and one.

An interior equilibrium requires $\gamma(0) < 1 < \gamma(1)$; the first inequality is $n > \kappa$, and the second holds when {eq}`gs-lambda-star` gives $\lambda^* < 1$.

The function `γ` evaluates {eq}`gs-gamma-m`, and `equilibrium_λ` and `equilibrium_ρ2` evaluate {eq}`gs-lambda-star` and {eq}`gs-m-star`, with the corners of {eq}`gs-equilibrium`.

```{code-cell} ipython3
def kappa(mkt):
    "The constant κ = exp(2aRc) - 1."
    return np.exp(2 * mkt.a * mkt.R * mkt.c) - 1


def γ(mkt, λ):
    "Ratio of the expected utilities of informed and uninformed traders."
    λ = np.asarray(λ, dtype=float)
    m, n, var_uw = informativeness(mkt, np.where(λ > 0, λ, 1.0))
    ratio = np.where(λ > 0, mkt.σ_ε2 / var_uw, 1 / (1 + n))    # P_0 conveys nothing
    return np.exp(mkt.a * mkt.R * mkt.c) * np.sqrt(ratio)


def equilibrium_λ(mkt):
    "Equilibrium fraction of informed traders, or nan if no equilibrium exists."
    if γ(mkt, 0.0) >= 1:
        return 0.0
    if mkt.σ_x2 == 0 and mkt.c > 0:
        return np.nan                                          # their Theorem 5(a)
    if γ(mkt, 1.0) <= 1:
        return 1.0
    κ = kappa(mkt)
    m_star = κ / (mkt.σ_θ2 / mkt.σ_ε2 - κ)
    return mkt.a * mkt.σ_ε2 * np.sqrt(mkt.σ_x2 / (mkt.σ_θ2 * m_star))


def equilibrium_ρ2(mkt):
    "Equilibrium squared correlation of the price and θ."
    λ = equilibrium_λ(mkt)
    if λ == 0:
        return 0.0
    m, _, _ = informativeness(mkt, λ)
    return 1 / (1 + m)


λ_star = equilibrium_λ(mkt)
m_star, n, _ = informativeness(mkt, λ_star)
print(f"equilibrium λ = {λ_star:.4f},  γ(λ*) = {float(γ(mkt, λ_star)):.6f}")
print(f"ρ_θ^2 = 1/(1+m*) = {1 / (1 + m_star):.4f},  1 - κ/n = {1 - kappa(mkt) / n:.4f}")
```


```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The ratio $\gamma(\lambda)$ of expected utilities of informed and uninformed traders in the baseline market
    name: fig-gs-gamma
---
λ_grid = np.linspace(0.005, 1, 400)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(λ_grid, γ(mkt, λ_grid), lw=2)
ax.plot(0, γ(mkt, 0.0), 'o', color='C0', label=r'$\gamma(0)$')
ax.axhline(1, color='k', lw=0.8)
ax.axvline(λ_star, color='gray', ls='--', lw=1, label=r'$\lambda^*$')
ax.set_xlabel(r'fraction of informed traders $\lambda$')
ax.set_ylabel(r'$\gamma(\lambda)$')
ax.legend()
plt.show()
```

Their Figure 1 illustrates the determination of the equilibrium $\lambda$ and assumes $\gamma(0) < 1 < \gamma(1)$ (p. 399).

In the baseline market $\gamma(0) = 0.879$ and $\gamma(1) = 1.259$, and in {numref}`fig-gs-gamma` $\gamma$ crosses one at $\lambda^* = 0.395$.

## Comparative statics

For an interior equilibrium, $0 < \lambda^* < 1$, equations {eq}`gs-m-star` and {eq}`gs-lambda-star` give parts A–C of their Theorem 4.

* (4A) The equilibrium informativeness $\rho_\theta^2 = 1 - \kappa/n$ rises with the quality of information $n$, and falls with the cost $c$, with risk aversion $a$, and with the riskless return $R$.
* (4B) The equilibrium informativeness does not depend on the variance of supply $\sigma_x^2$, and it does not depend on $\sigma_\varepsilon^2$ when $n$ is held fixed.
* (4C) The equilibrium fraction of informed traders $\lambda^*$ is proportional to $\sigma_x$, rises with $\sigma_u^2$ when $n$ is held fixed, and falls with $c$.

Theorem 4 bears on their Conjectures 3–5 (p. 394).

Theorem 4C confirms Conjecture 3, that a higher cost of information lowers the fraction of informed traders.

Theorems 4A and 4D, discussed below, confirm Conjecture 4: better information makes the price more informative and has an ambiguous effect on the fraction of informed traders.

Theorem 4C also confirms the second part of Conjecture 5, that more noise raises the fraction of informed traders.

Theorem 4B shows that its first part, that more noise makes the price less informative, holds only at a given $\lambda$.

Grossman and Stiglitz describe how an increase in noise affects $\rho_\theta^2$ and $\lambda^*$ (pp. 399–400):

> At any given $\lambda$, an increase in noise reduces the informativeness of the price system; but it increases the returns to information and leads more individuals to become informed; the remarkable result obtained above establishes that *the two effects exactly offset each other* so that the equilibrium informativeness of the price system is unchanged.

The offset is exact because $\gamma$ depends on $\lambda$ and $\sigma_x^2$ only through $m$, and by {eq}`gs-mn` $m$ depends on them only through $\sigma_x/\lambda$.


```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Equilibrium fraction $\lambda^*$ of informed traders and informativeness $\rho_\theta^2$ of the price, against the variance of supply (left) and the cost of information (right)
    name: fig-gs-statics
---
σ_x2_grid = np.linspace(0.001, 2.5, 300)
c_grid = np.linspace(0.0, 0.3, 300)
cases = [(σ_x2_grid, [mkt._replace(σ_x2=s) for s in σ_x2_grid],
          r'variance of supply $\sigma_x^2$'),
         (c_grid, [mkt._replace(c=c) for c in c_grid], r'cost of information $c$')]

m_1, _, _ = informativeness(mkt, 1.0)
n_0 = mkt.σ_θ2 / mkt.σ_ε2
c_hat = np.log(1 + n_0 * m_1 / (1 + m_1)) / (2 * mkt.a * mkt.R)
c_0 = np.log(1 + n_0) / (2 * mkt.a * mkt.R)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, (grid, markets, label) in zip(axes, cases):
    ax.plot(grid, [equilibrium_λ(mk) for mk in markets], lw=2, label=r'$\lambda^*$')
    ax.plot(grid, [equilibrium_ρ2(mk) for mk in markets], lw=2, ls='--',
            label=r'$\rho_\theta^2$')
    ax.set_xlabel(label)
    ax.set_ylabel('equilibrium value')
    ax.set_ylim(-0.05, 1.05)
for c_mark, name in [(c_hat, r'$\hat c$'), (c_0, r'$c^0$')]:
    axes[1].axvline(c_mark, color='gray', ls=':', lw=1)
    axes[1].text(c_mark, 0.5, ' ' + name)
for ax in axes:
    ax.legend()
plt.tight_layout()
plt.show()
```

In the left panel of {numref}`fig-gs-statics` the fraction of informed traders rises with the variance of supply until everyone is informed, while the informativeness of the price stays constant.

Once everyone is informed, more noise lowers the informativeness of the price.

In the right panel every trader is informed when $c \leq \hat c = \log(1 + n m_1/(1 + m_1))/(2aR)$, where $m_1$ is the value of $m$ at $\lambda = 1$.

Nobody is informed when $c \geq c^0 = \log(1 + n)/(2aR)$.

In the baseline market $\hat c \approx 0.090$ and $c^0 \approx 0.262$, which the dotted lines mark.

For costs between $\hat c$ and $c^0$, a lower cost of information raises both the fraction of informed traders and the informativeness of the price.

Their Theorem 4D states that, when $n$ rises with $\sigma_u^2$ held fixed, $\lambda^*$ falls if $n$ exceeds a threshold $\bar n$ and rises if $n$ is below $\bar n$.

Grossman and Stiglitz explain why the sign of the effect depends on $n$ (p. 400):

> This ambiguity arises because an improvement in the precision of informed traders' information, with the cost of the information fixed, increases the benefit of being informed. However, some of the improved information is transmitted, via a more informative price system, to the uninformed; this increases the benefits of being uninformed.

{ref}`gs_ex2` computes $\bar n$, the quality of information at which $\lambda^*$ is largest.

(gs-nonexistence)=
## Nonexistence of equilibrium

Their Conjecture 6 (p. 395) predicts that without noise no competitive equilibrium exists, and their Theorem 5(a) confirms it when information is cheap enough that a trader would buy it when nobody else does.

Without noise, the price reveals $\theta$ whenever anybody is informed.

If $\sigma_x^2 = 0$ and $c > 0$, then $m = 0$ for every $\lambda > 0$, and {eq}`gs-gamma-m` gives

$$
\gamma(\lambda) = e^{aRc} > 1, \qquad \lambda > 0 ,
$$

while $\gamma(0) = e^{aRc}/\sqrt{1 + n}$.

Their Theorem 5(a) follows: if $e^{aRc} < \sqrt{1 + n}$, then $\gamma(0) < 1 < \gamma(\lambda)$ for all $\lambda > 0$.

If instead $e^{aRc} \geq \sqrt{1 + n}$, then $\gamma(0) \geq 1$ and $\lambda = 0$ is an equilibrium: nobody buys information, and the price reveals nothing.

Grossman and Stiglitz describe the logic (p. 401):

> If there is no noise and some traders become informed, then *all* their information is transmitted to the uninformed by the price system. Hence each informed trader acting as a price taker thinks the informativeness of the price system will be unchanged if he becomes uninformed, so $\lambda > 0$ is not an equilibrium. On the other hand, if no traders are informed, then each uninformed trader learns nothing from the price system, and thus he has a desire to become informed (if $e^{ac} < (1 + n)^{1/2}$).

Their Theorem 5(b) states that no equilibrium exists if information is perfect, $\sigma_\varepsilon^2 = 0$, and they explain why (p. 401):

> Similarly if the informed traders get perfect information, then their demands are very sensitive to their information, so that the market-clearing price becomes very sensitive to their information and thus reveals $\theta$ to the uninformed. Hence all traders desire to be uninformed. But if all traders are uninformed, each trader can eliminate the risk of his portfolio by the purchase of information, so each trader desires to be informed.


```{code-cell} ipython3
---
mystnb:
  figure:
    caption: The ratio $\gamma(\lambda)$ of expected utilities against the fraction $\lambda$ of informed traders, for four variances of supply $\sigma_x^2$
    name: fig-gs-no-noise
---
fig, ax = plt.subplots(figsize=(8.5, 4.5))
for s in [0.3, 0.03, 0.003, 0.0003]:
    mk = mkt._replace(σ_x2=s)
    ax.plot(λ_grid, γ(mk, λ_grid), lw=2, label=rf'$\sigma_x^2 = {s}$')
ax.axhline(np.exp(mkt.a * mkt.R * mkt.c), color='gray', ls=':', lw=1,
           label=r'$e^{aRc}$')
ax.plot(0, γ(mkt, 0.0), 'ko', label=r'$\gamma(0)$')
ax.axhline(1, color='k', lw=0.8)
ax.set_xlabel(r'fraction of informed traders $\lambda$')
ax.set_ylabel(r'$\gamma(\lambda)$')
ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))
plt.tight_layout()
plt.show()
```

In {numref}`fig-gs-no-noise`, as $\sigma_x^2$ shrinks, $\gamma$ approaches $e^{aRc}$ at every $\lambda > 0$ while $\gamma(0)$ stays below one.

As $\sigma_x^2 \to 0$, the equilibrium $\lambda^* \to 0$ while $\rho_\theta^2$ stays at $1 - \kappa/n$, so the limit of the equilibria has $\lambda = 0$ and $\rho_\theta^2 = 1 - \kappa/n$, strictly between zero and one.

In the economy with $\sigma_x^2 = 0$, $\lambda = 0$ gives $\rho_\theta^2 = 0$ and every $\lambda > 0$ gives $\rho_\theta^2 = 1$.

The limit is therefore not an outcome of that economy, which by Theorem 5(a) has no equilibrium.

Grossman and Stiglitz draw a conclusion for the efficient markets hypothesis (p. 404):

> Efficient Markets theorists seem to be aware that costless information is a *sufficient* condition for prices to fully reflect all available information (see Fama, p. 387); they are not aware that it is a *necessary* condition. But this is a *reducto ad absurdum* [sic], since price systems and competitive markets are important only when information is costly (see Fredrick [sic] Hayek, p. 452).

Hayek's essay is {cite:t}`Hayek1945`.[^hayek]

They also state their aim (p. 404): "We are attempting to redefine the Efficient Markets notion, not destroy it."

## Thin markets

Their Conjecture 7 (p. 395) is "that, other things being equal, markets will be thinner under those conditions in which the percentage of individuals who are informed ($\lambda$) is either near zero or near unity."

Grossman and Stiglitz interpret the nonexistence of equilibrium as a breakdown of markets for lack of trade (p. 402):

> In the next section we show that the non-existence of competitive equilibrium can be thought of as the breakdown of competitive markets due to lack of trade. That is, we will show that as $\sigma_x^2$ gets very small, trade goes to zero and markets serve no function. Thus competitive markets close for lack of trade "before" equilibrium ceases to exist at $\sigma_x^2 = 0$.

Actual trades depend on how endowments are distributed across traders.

Grossman and Stiglitz (p. 402) measure trade as if every trader were endowed with the per capita supply $x$.

The informed traders then buy $\lambda(X_I - x)$, which by {eq}`gs-clearing` equals $(1 - \lambda)(x - X_U)$, the uninformed traders' sales.

Solving {eq}`gs-clearing` for $X_I$ gives

```{math}
:label: gs-trade

X_I - x = \frac{1 - \lambda}{1 + m + \lambda n m}
\left[ \left( n m + \frac{1}{\lambda} \right)(x - \bar x) + \frac{m}{a \sigma_\varepsilon^2}(\theta - \bar \theta) + n m \bar x \right] ,
```

so trade is normal with

```{math}
:label: gs-trade-moments

E \lambda (X_I - x) = \frac{\lambda (1 - \lambda) n m \bar x}{1 + m + \lambda n m}, \qquad
\operatorname{Var} \lambda (X_I - x) = \left( \frac{\lambda (1 - \lambda)}{1 + m + \lambda n m} \right)^2
\left[ \left( n m + \frac{1}{\lambda} \right)^2 \sigma_x^2 + \left( \frac{m}{a \sigma_\varepsilon^2} \right)^2 \sigma_\theta^2 \right] .
```

When $\bar x > 0$, mean trade is positive: informed traders face less risk, because $\operatorname{Var}(u \mid \theta) < \operatorname{Var}(u \mid w_\lambda)$, and on average they hold more of the risky asset than uninformed traders.

Their (22)–(24) contain slips.[^trade]

{ref}`gs_ex3` asks for the derivation of {eq}`gs-trade`.

We check {eq}`gs-trade` and {eq}`gs-trade-moments` against demands computed from the equilibrium price on fresh draws of $(\theta, x)$.

```{code-cell} ipython3
def trade_formula(mkt, λ, θ, x):
    "Per capita net trade X_I - x of informed traders."
    m, n, _ = informativeness(mkt, λ)
    a, σ_ε2, x_bar = mkt.a, mkt.σ_ε2, mkt.x_bar
    return ((1 - λ) / (1 + m + λ * n * m)
            * ((n * m + 1 / λ) * (x - x_bar) + m / (a * σ_ε2) * (θ - mkt.θ_bar)
               + n * m * x_bar))


def trade_moments(mkt, λ):
    "Mean and variance of λ (X_I - x)."
    m, n, _ = informativeness(mkt, λ)
    D = 1 + m + λ * n * m
    mean = λ * (1 - λ) * n * m * mkt.x_bar / D
    var = (λ * (1 - λ) / D)**2 * ((n * m + 1 / λ)**2 * mkt.σ_x2
                                  + (m / (mkt.a * mkt.σ_ε2))**2 * mkt.σ_θ2)
    return mean, var


def equilibrium_trade(mk):
    "Mean and standard deviation of λ*(X_I - x) in the equilibrium of market mk."
    λ = equilibrium_λ(mk)
    if λ in (0.0, 1.0):
        return 0.0, 0.0
    mean, var = trade_moments(mk, λ)
    return mean, np.sqrt(var)


rng = np.random.default_rng(1)
θ_sim = mkt.θ_bar + np.sqrt(mkt.σ_θ2) * rng.standard_normal(200_000)
x_sim = mkt.x_bar + np.sqrt(mkt.σ_x2) * rng.standard_normal(200_000)
P, w, X_I, X_U = market_outcome(mkt, λ_star, θ_sim, x_sim)
trade = λ_star * (X_I - x_sim)
mean, var = trade_moments(mkt, λ_star)
gap = np.max(np.abs(X_I - x_sim - trade_formula(mkt, λ_star, θ_sim, x_sim)))
print(f"max |X_I - x - formula| = {gap:.1e}")
print(f"mean of trade:     simulated {trade.mean():.4f},  formula {mean:.4f}")
print(f"variance of trade: simulated {trade.var():.4f},  formula {var:.4f}")
```

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Mean and standard deviation of trade $\lambda^*(X_I - x)$ in equilibrium, against the variance of supply (left) and the quality of information with $\sigma_u^2$ fixed (right)
    name: fig-gs-trade
---
n_grid = np.geomspace(1.02 * kappa(mkt), 1e4, 300)
cases = [(σ_x2_grid, [mkt._replace(σ_x2=s) for s in σ_x2_grid],
          r'variance of supply $\sigma_x^2$'),
         (n_grid, [mkt._replace(σ_θ2=σ_u2 * nn / (1 + nn), σ_ε2=σ_u2 / (1 + nn))
                   for nn in n_grid], r'quality of information $n$ ($\sigma_u^2$ fixed)')]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, (grid, markets, label) in zip(axes, cases):
    moments = np.array([equilibrium_trade(mk) for mk in markets])
    ax.plot(grid, moments[:, 0], lw=2, label='mean of trade')
    ax.plot(grid, moments[:, 1], lw=2, ls='--', label='standard deviation of trade')
    ax.set_xlabel(label)
    ax.set_ylabel(r'moments of $\lambda^*(X_I - x)$')
axes[1].axhline(np.sqrt(mkt.σ_x2), color='gray', ls=':', lw=1, label=r'$\sigma_x$')
axes[1].set_xscale('log')
for ax in axes:
    ax.legend()
plt.tight_layout()
plt.show()
```

As $\sigma_x^2 \to 0$, the mean and the standard deviation of trade go to zero while the informativeness of the price stays fixed.[^thm6c]

Trade also vanishes when the variance of supply is large enough that everyone is informed.

As their Theorem 6(a) states, trade vanishes when the cost of information is high enough that nobody buys it or low enough that everybody does.

Their Theorem 6(b) states that the mean and variance of trade go to zero as the quality of information $n$ goes to infinity, with $\sigma_u^2$ fixed (their remark 2, p. 401).

The mean does, but the variance converges to $\sigma_x^2$; the dotted line in the right panel of {numref}`fig-gs-trade` marks $\sigma_x$.[^thm6b]


As $n \to \infty$, $\lambda^* \to 0$ and the price becomes fully revealing, but the few informed traders face almost no risk and absorb the whole supply shock $x - \bar x$.

Grossman and Stiglitz raise this possibility (p. 402): "a few active traders can do the job of many small traders."

They state the conclusion of Theorem 6 (p. 403):

> Thus, the result that competitive equilibrium is incompatible with informationally efficient markets should be interpreted as meaning that speculative markets where prices reveal a lot of information will be very thin because it will be composed of individuals with very similar beliefs.

Their concluding section (p. 404) applies it to both limits:

> We have shown that when information is very inexpensive, or when informed traders get very precise information, then equilibrium exists and the market price will reveal most of the informed traders' information. However, it was argued in Section III that such markets are likely to be thin because traders have almost homogeneous beliefs.

Conjecture 7 holds when $\lambda^*$ approaches zero because noise vanishes or approaches one because information is cheap, and it fails when $\lambda^*$ approaches zero because information becomes precise.

Their conclusion about markets in which prices reveal a lot holds when information is cheap and fails when information is precise.

(gs-more-securities)=
## More securities

Grossman and Stiglitz argue that adding securities can destroy equilibrium.

{cite:t}`Grossman1977futures` studies a storable commodity whose spot price does not reveal all information because of noise.

Traders with different beliefs then gain from opening a futures market, and with two prices the uninformed can eliminate the noise.

Grossman and Stiglitz state the consequence (p. 404):

> But, because differences in beliefs are themselves endogenous, arising out of expenditure on information and the informativeness of the price system, the creation of markets eliminates the differences of beliefs which gave rise to them, and thus causes those markets to disappear.

In the present economy, a security that pays one if $u > \bar \theta$ and zero otherwise would have an equilibrium price $q$ such that, "under weak assumptions, $q$ and $p$ [$P$] would convey all the information concerning $\theta$" (p. 404).

The security is in zero net supply, so it adds a second price and no new source of noise.

The two prices depend on only two random variables, $\theta$ and $x$, so uninformed traders can generally solve them for $\theta$.

They conclude (p. 404):

> There *cannot* be as many securities as states of nature. For if there were, competitive equilibrium would not exist.

{cite:t}`Admati1985` asks how much noise in supplies is needed to keep the prices of many securities from revealing everything.

She concludes that uncertainty about the supplies of a few securities "should suffice, at least if prediction errors are correlated across assets" (p. 650).

Grossman and Stiglitz summarize their argument (p. 405):

> We have argued that because information is costly, prices cannot perfectly reflect the information which is available, since if it did, those who spent resources to obtain it would receive no compensation. There is a fundamental conflict between the efficiency with which markets spread information and the incentives to acquire information.

(gs-one-to-many)=
## From one asset to many

{cite:t}`Hellwig1980` studies an economy with one risky asset in which traders have different private signals, and {cite:t}`Admati1985`, studied in {doc}`noisy_rational_expectations`, extends it to many assets with general covariance matrices of payoffs, supplies, and signal errors.

In this economy all informed traders see the same $\theta$, so the market as a whole knows $\theta$ but not the payoff $u$.

In Admati's economy signal errors are independent across investors and average out, so the market as a whole knows the payoffs.

Admati (p. 630, n. 4) writes that "the model in Grossman and Stiglitz [13] is simpler still, since there is only one piece of private information in the market."

Hellwig and Admati take each trader's information as given and do not model the choice of how much information to buy.

Neither economy nests the other.

Admati's economy has many assets and signal errors that are independent across investors; this economy has one asset and one error that all informed traders share.

Written as a signal of the payoff, the informed traders' signal is

$$
Y = \theta + \frac{\theta - \bar \theta}{n} = u + \eta, \qquad \eta = \frac{\theta - \bar \theta}{n} - \varepsilon ,
$$

where $\eta$ is independent of $u$ and has variance $S = (1 + n) \sigma_\varepsilon^2/n$.

Scaling $\theta - \bar \theta$ by $\sigma_u^2/\sigma_\theta^2 = (1 + n)/n$ makes the regression of $Y$ on $u$ have slope one, so the error $\eta = Y - u$ is uncorrelated with $u$.

Admati (p. 637, n. 11) views her economy as the limit of a class of economies in which "the market as a whole does not know the payoffs perfectly," as that "residual uncertainty" vanishes, and her examples include private signals with "a common error term."

That class includes the economy of this lecture, whose residual uncertainty $\eta$ does not vanish.

The two lectures use different notation.

| object | this lecture | {doc}`noisy_rational_expectations` |
|---|---|---|
| agents | traders, indexed by $i$ | investors, indexed by $a$; $i$ indexes assets |
| payoff | $u = \theta + \varepsilon$, variance $\sigma_u^2$ | $F$, covariance matrix $V$ |
| private signal | $\theta$, or $Y = u + \eta$, the same for every informed trader | $Y_a = F + \varepsilon_a$ |
| signal error | $\eta$, common to informed traders, variance $S$ | $\varepsilon_a$, independent across investors, covariance matrix $S_a$ |
| supply | $x$, variance $\sigma_x^2$ | $Z$, covariance matrix $U$ |
| attitude to risk | risk aversion $a$ | risk tolerance $\rho_a$, corresponding to $1/a$ |
| weight on private signals | $q = \lambda/(aS)$ on $Y$ | $Q$, written $q$ with one asset |
| what the price conveys | $w_\lambda$, or $qY - x$ | $s = QF - Z$ |
| demands | $X_I$, $X_U$ | $D_a$ |
| perceived and actual price coefficients | $\beta^p$, $\beta$ in {ref}`gs_ex1` | $A_i^p$, $A_i$ |

Some letters name different objects in the two lectures.

| letter | this lecture | {doc}`noisy_rational_expectations` |
|---|---|---|
| $a$ | coefficient of absolute risk aversion | index of an investor |
| $u$ | payoff | variance of supply when there is one asset |
| $\varepsilon$ | the part of the payoff that nobody observes | investor $a$'s signal error |
| $s$ | relaxation parameter in {ref}`gs_ex1` | signal $QF - Z$ that prices convey |
| $\lambda$ | fraction of informed traders | relaxation parameter |
| $n$ | $\sigma_\theta^2/\sigma_\varepsilon^2$ | number of risky assets |
| $V$ | utility function; $V_p$ in {ref}`gs_ex1` is a conditional variance | covariance matrix of payoffs |
| $M$ | $M_i$, a holding of the safe asset | integral over investors of risk tolerance times posterior precision matrix |
| $c$ | cost of information | a scalar or a portfolio |
| $\rho$ | $\rho_\theta^2$, a squared correlation | $\rho_a$, a risk tolerance |
| $\theta$, $\Theta$ | $\theta$, the informed traders' signal | $\Theta = (A_2^p)^{-1} A_1^p$ |
| $A$, $C$, $D$ | scalars in the solution to {ref}`gs_ex1` | price coefficients $A_i$, the matrix $C$ of signals about portfolios, and demand $D_a$ |

Admati weights private signals by $Q = \int_0^1 \rho_a S_a^{-1} \, da$, written $q$ when there is one asset.

Here informed traders have risk tolerance $1/a$ and error variance $S$, and uninformed traders' signals have zero precision, so $q = \lambda/(aS)$.

The price signal $\lambda \theta/(a \sigma_\varepsilon^2) - x$ then equals, up to a constant,

$$
qY - x = qu - (x - q\eta) ,
$$

which is Admati's $QF - Z$ with $u$ in place of $F$ and $x - q\eta$ in place of $Z$.

The noise term $x - q\eta$ has variance $\sigma_x^2 + q^2 S$.

In this economy $\alpha_2 > 0$, so the price rises with $\theta$ and falls with $x$, and a higher price raises uninformed traders' forecasts of $u$.

{doc}`noisy_rational_expectations` reproduces Admati's two-asset example, in which a price falls with its own payoff, a higher price is bad news, and an asset is a Giffen good.

## Exercises

```{exercise}
:label: gs_ex1

Suppose that uninformed traders believe that the price follows $P = \beta_0^p + \beta_\theta^p \theta - \beta_x^p x$ with $\beta_\theta^p > 0$, where the superscript $p$ marks perceived coefficients, and that they use these coefficients to interpret the price.

1. Derive the actual coefficients $\beta = (\beta_0, \beta_\theta, \beta_x) = T(\beta^p)$ that market clearing produces, and show that they satisfy $\beta_x/\beta_\theta = a\sigma_\varepsilon^2/\lambda$ for any perceived coefficients at which a market-clearing price exists.
1. Work in the coordinates $(\beta_0, \beta_\theta, r)$ with $r = \beta_x/\beta_\theta$.
   Show that the Jacobian of $T$ at the equilibrium has eigenvalues $0$ and $-(1 - \lambda)/(\lambda(1 + m + nm))$, the second twice.
   Is the equilibrium E-stable, as {doc}`intermediate:bounded_rationality` defines the term?
1. For the baseline market with $\sigma_x^2 = 0.001$ and $\lambda$ at its equilibrium value, show that iterating on $T$ from a point near the equilibrium diverges.
   The relaxation algorithm of {doc}`intermediate:bounded_rationality`, which writes the relaxation parameter as $\lambda$, updates perceived coefficients by $\beta^p_{k+1} = \beta^p_k + s (T(\beta^p_k) - \beta^p_k)$; find the bound on the relaxation parameter $s$ below which it converges.
1. Admati (p. 645) calls the change in a trader's demand that comes from revising its forecast when the price changes the information effect.
   Explain the divergence of simple iteration in terms of that effect.
```

```{solution-start} gs_ex1
:class: dropdown
```

Under the perceived law, the price reveals $\xi = (P - \beta_0^p)/\beta_\theta^p = \theta - r x$ with $r = \beta_x^p/\beta_\theta^p$.

The uninformed traders' forecast is $E[u \mid \xi] = \bar \theta + k_p(\xi - \bar \theta + r \bar x)$ with $k_p = \sigma_\theta^2/(\sigma_\theta^2 + r^2 \sigma_x^2)$, and their conditional variance is $V_p = \sigma_\varepsilon^2 + \sigma_\theta^2 (1 - k_p)$.

Market clearing,

$$
\frac{\lambda (\theta - RP)}{a \sigma_\varepsilon^2} + (1 - \lambda) \frac{\bar \theta + k_p \left( (P - \beta_0^p)/\beta_\theta^p - \bar \theta + r \bar x \right) - RP}{a V_p} = x ,
$$

gives $P \, D = \frac{\lambda}{a \sigma_\varepsilon^2} \theta - x + (1 - \lambda) \left[ \bar \theta (1 - k_p) + k_p (r \bar x - \beta_0^p/\beta_\theta^p) \right]/(a V_p)$ with

$$
D = \frac{R \lambda}{a \sigma_\varepsilon^2} + (1 - \lambda) \frac{R - k_p/\beta_\theta^p}{a V_p} .
$$

The actual coefficients are therefore $\beta_\theta = \lambda/(a \sigma_\varepsilon^2 D)$, $\beta_x = 1/D$, and $\beta_0 = (1 - \lambda)\left[ \bar \theta (1 - k_p) + k_p (r \bar x - \beta_0^p/\beta_\theta^p) \right]/(a V_p D)$.

A market-clearing price exists when $D \neq 0$.

Their ratio is $\beta_x/\beta_\theta = a\sigma_\varepsilon^2/\lambda$, because $\theta$ enters excess demand only through the informed traders' demand $\lambda \theta/(a \sigma_\varepsilon^2)$ and $x$ enters only as supply, so market clearing makes $P$ a function of $\lambda \theta/(a \sigma_\varepsilon^2) - x$ whatever the uninformed traders believe.

If uninformed traders adopt the actual coefficients after one application of $T$, their ratio $r$ is correct, and only $\beta_0^p$ and $\beta_\theta^p$ remain to be learned, as in {ref}`nre_ex1` of {doc}`noisy_rational_expectations`.

```{code-cell} ipython3
def T(mkt, λ, βp):
    "Actual price coefficients generated by perceived coefficients βp = (β0p, βθp, βxp)."
    a, R, σ_θ2, σ_ε2, σ_x2 = mkt.a, mkt.R, mkt.σ_θ2, mkt.σ_ε2, mkt.σ_x2
    β0p, βθp, βxp = βp
    r = βxp / βθp
    k_p = σ_θ2 / (σ_θ2 + r**2 * σ_x2)
    V_p = σ_ε2 + σ_θ2 * (1 - k_p)
    D = R * λ / (a * σ_ε2) + (1 - λ) * (R - k_p / βθp) / (a * V_p)
    const = (1 - λ) * (mkt.θ_bar * (1 - k_p) + k_p * (r * mkt.x_bar - β0p / βθp)) / (a * V_p)
    return np.array([const / D, λ / (a * σ_ε2 * D), 1 / D])


def equilibrium_β(mkt, λ):
    "Equilibrium coefficients, from the price function of market_outcome."
    P0 = market_outcome(mkt, λ, 0.0, 0.0)[0]
    Pθ = market_outcome(mkt, λ, 1.0, 0.0)[0] - P0
    Px = P0 - market_outcome(mkt, λ, 0.0, 1.0)[0]
    return np.array([P0, Pθ, Px])


def jacobian(f, β, h=1e-7):
    "Jacobian of f at β by forward differences."
    return np.column_stack([(f(β + h * e) - f(β)) / h for e in np.eye(len(β))])


β_star = equilibrium_β(mkt, λ_star)
print(f"fixed point check: {np.max(np.abs(T(mkt, λ_star, β_star) - β_star)):.1e}")
β_actual = T(mkt, λ_star, np.array([0.3, 0.7, 0.2]))
print(f"from arbitrary beliefs, βx/βθ = {β_actual[2] / β_actual[1]:.6f},"
      f"  aσ_ε^2/λ = {mkt.a * mkt.σ_ε2 / λ_star:.6f}")

m, n, _ = informativeness(mkt, λ_star)
J = jacobian(lambda βp: T(mkt, λ_star, βp), β_star)
eigenvalues = np.round(np.sort(np.linalg.eigvals(J).real), 4) + 0.0   # + 0.0 turns -0.0 into 0.0
print("eigenvalues of J:", eigenvalues)
print(f"-(1-λ)/(λ(1+m+nm)) = {-(1 - λ_star) / (λ_star * (1 + m + n * m)):.4f}")
```

The change of coordinates from $(\beta_0, \beta_\theta, \beta_x)$ to $(\beta_0, \beta_\theta, r)$ is smooth and invertible near the fixed point, so it leaves the eigenvalues of the Jacobian unchanged.

Let $k^* = 1/(1 + m)$ and $V_p^* = \operatorname{Var}(u \mid w_\lambda)$ denote the equilibrium values of $k_p$ and $V_p$, and write

$$
A = \frac{\lambda}{a \sigma_\varepsilon^2}, \qquad C = \frac{(1 - \lambda) k^*}{a V_p^*} .
$$

Here $A$ is the informed traders' aggregate response to $\theta$, and $C$ is the uninformed traders' aggregate response, through their forecasts, to the signal $\xi$ that the price conveys.

In the coordinates $(\beta_0^p, \beta_\theta^p, r)$, $k_p$ and $V_p$ depend only on $r$, and

$$
D = R \left[ A + \frac{1 - \lambda}{a V_p} \right] - \frac{(1 - \lambda) k_p}{a V_p \beta_\theta^p} .
$$

At the fixed point $\beta_\theta^p = \beta_\theta = A/D$, so differentiating $\beta_\theta = A/D$ gives

$$
\frac{\partial \beta_\theta}{\partial \beta_\theta^p} = -\frac{A}{D^2} \, \frac{C}{(\beta_\theta^p)^2} = -\frac{C}{A},
$$

and differentiating $\beta_0$ gives $\partial \beta_0/\partial \beta_0^p = -C/(\beta_\theta^p D) = -C/A$.

The map $T$ sends $r$ to $a\sigma_\varepsilon^2/\lambda$ whatever its argument, and $\beta_\theta$ does not depend on $\beta_0^p$.

In the order $(r, \beta_\theta, \beta_0)$ the Jacobian is therefore triangular with diagonal $(0, -C/A, -C/A)$.

With {eq}`gs-varuw`,

$$
\mu = -\frac{C}{A} = -\frac{1 - \lambda}{\lambda (1 + m + nm)} .
$$

Every eigenvalue is less than one, so the equilibrium is E-stable for every $\lambda$ in $(0, 1]$ and every parameter value.

Simple iteration converges only if $|\mu| = C/A < 1$.

The relaxation algorithm has multiplier $1 + s(\mu - 1)$, so it converges when $s < 2/(1 - \mu)$.

```{code-cell} ipython3
mkt_q = mkt._replace(σ_x2=0.001)
λ_q = equilibrium_λ(mkt_q)
m, n, _ = informativeness(mkt_q, λ_q)
μ = -(1 - λ_q) / (λ_q * (1 + m + n * m))
print(f"λ* = {λ_q:.4f},  μ = {μ:.4f},  bound on s = {2 / (1 - μ):.4f}")

β_q = equilibrium_β(mkt_q, λ_q)
for s in [1.0, 0.3, 0.2, 0.1]:
    βp = β_q * (1 + 1e-4 * np.array([1.0, -1.0, 1.0]))
    for k in range(100):
        βp_previous = βp
        βp = βp + s * (T(mkt_q, λ_q, βp) - βp)
        if not np.all(np.isfinite(βp)) or βp[1] <= 0:
            print(f"s = {s}: β_θ^p is no longer positive after {k + 1} iterations")
            break
    else:
        d99, d100 = (np.max(np.abs(b - β_q)) for b in (βp_previous, βp))
        print(f"s = {s}: distances from equilibrium at iterations 99 and 100 = "
              f"{d99:.2e}, {d100:.2e}")
```

With $s = 1$, $\beta_\theta^p$ turns negative after six iterations.

With $s = 0.3$, above the bound, the distance from the equilibrium alternates between two values, so the iterates settle into a two-cycle around the equilibrium.

With $s \leq 0.2$ the iterates converge.

Simple iteration fails because of what Admati (p. 645) calls the information effect.

A trader that uses the price as information revises its forecast when the price changes, and that revision offsets the substitution effect, the fall in demand when the price rises with the forecast held fixed.

Here only uninformed traders have an information effect.

At the fixed point their aggregate information effect is $C/\beta_\theta$ per unit of the price, the aggregate substitution effect is $(A + C)/\beta_\theta$, and the slope of aggregate demand is the difference, $D = A/\beta_\theta$.

The multiplier $|\mu| = C/A$ is the ratio of the information effect to the slope $D$, so simple iteration diverges once the information effect exceeds half the substitution effect.

{ref}`nre_ex1` traces the failure of simple iteration in Admati's economy to the same effect.

With little noise, the equilibrium fraction of informed traders is small.

Because $m^*$ does not depend on $\sigma_x^2$, each uninformed trader puts the same weight $k^* = 1/(1 + m^*)$ on the price signal as in the baseline market, but there are many more uninformed traders per informed trader, and $C/A$ exceeds one.

If uninformed traders believe that the price moves little with $\theta$, they read a price increase as a large increase in $\theta$ and raise their forecasts so much that their demand falls little, or rises, with the price.

Market clearing then requires the price to move a lot with $\theta$.

If they believe that the price moves a lot with $\theta$, the reverse happens.

Beliefs overshoot, as in the cobweb of {doc}`intermediate:bounded_rationality`, and across equilibria the overshooting is strongest when uninformed traders are many relative to informed traders.

At a given $\sigma_x^2$, with $\lambda$ treated as a parameter rather than an equilibrium outcome, and with $S = (1 + n)\sigma_\varepsilon^2/n$ as in {ref}`From one asset to many <gs-one-to-many>`,

$$
|\mu| = \frac{\lambda (1 - \lambda)}{\lambda^2 + a^2 S \sigma_x^2} ,
$$

which is zero at $\lambda = 0$ and at $\lambda = 1$ and largest in between.

Across equilibria, by contrast, $\lambda^* \to 0$ as $\sigma_x^2 \to 0$, and $|\mu|$ grows without bound.

```{solution-end}
```

```{exercise}
:label: gs_ex2

Hold $\sigma_u^2 = \sigma_\theta^2 + \sigma_\varepsilon^2$ fixed and vary the quality of information $n = \sigma_\theta^2/\sigma_\varepsilon^2$.

1. Use {eq}`gs-m-star` and {eq}`gs-lambda-star` to write $\lambda^*$ as a function of $n$ when the equilibrium is interior.
1. Show that $\lambda^*$ is largest at $\bar n = \kappa + \sqrt{\kappa^2 + \kappa}$, and check that $\bar n$ satisfies $\kappa/(\bar n - \kappa) = \bar n/(\bar n + 1)$, the condition of their Theorem 4D with $e^{2aRc}$ in place of their $e^{2ac}$.
1. Plot $\lambda^*$ and $\rho_\theta^2$ against $n$ for the baseline market, and mark $\bar n$.
```

```{solution-start} gs_ex2
:class: dropdown
```

With $\sigma_\varepsilon^2 = \sigma_u^2/(1 + n)$, $\sigma_\theta^2 = \sigma_u^2 n/(1 + n)$, and $m^* = \kappa/(n - \kappa)$, {eq}`gs-lambda-star` becomes

$$
\lambda^*(n) = a \sigma_u \sigma_x \sqrt{\frac{n - \kappa}{\kappa \, n (1 + n)}}, \qquad n > \kappa .
$$

The derivative of $\log \lambda^*$ is

$$
\frac{1}{2} \left[ \frac{1}{n - \kappa} - \frac{1}{n} - \frac{1}{1 + n} \right]
= \frac{\kappa (1 + n) + \kappa n - n^2}{2 n (1 + n)(n - \kappa)} ,
$$

which is positive when $n^2 - 2 \kappa n - \kappa < 0$ and negative when $n^2 - 2 \kappa n - \kappa > 0$.

The positive root of $n^2 - 2\kappa n - \kappa = 0$ is $\bar n = \kappa + \sqrt{\kappa^2 + \kappa}$.

The condition of Theorem 4D, $\kappa(\bar n + 1) = \bar n (\bar n - \kappa)$, is the same quadratic.

Grossman and Stiglitz (p. 400, n. 8) reach it differently: $\lambda^*$ rises with $\sigma_\theta^2$ when $nm/(1 + m)$ rises at a given $\lambda$, and at $m = m^*$ that happens when $n < \bar n$.

```{code-cell} ipython3
κ = kappa(mkt)
n_bar = κ + np.sqrt(κ**2 + κ)

n_vals = np.linspace(κ * 1.001, 12, 2000)
markets = [mkt._replace(σ_θ2=σ_u2 * nn / (1 + nn), σ_ε2=σ_u2 / (1 + nn)) for nn in n_vals]
λ_vals = np.array([equilibrium_λ(mk) for mk in markets])
ρ2_vals = np.array([equilibrium_ρ2(mk) for mk in markets])

n_argmax = n_vals[np.argmax(λ_vals)]
print(f"κ = {κ:.4f},  n_bar = {n_bar:.4f},  argmax of λ*(n) on the grid = {n_argmax:.4f}")
print(f"Theorem 4D condition: κ/(n_bar - κ) = {κ / (n_bar - κ):.6f},"
      f"  n_bar/(n_bar + 1) = {n_bar / (n_bar + 1):.6f}")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(n_vals, λ_vals, lw=2, label=r'$\lambda^*$')
ax.plot(n_vals, ρ2_vals, lw=2, ls='--', label=r'$\rho_\theta^2$')
ax.axvline(n_bar, color='gray', ls=':', lw=1, label=r'$\bar n$')
ax.set_xlabel(r'quality of information $n$ ($\sigma_u^2$ fixed)')
ax.set_ylabel('equilibrium value')
ax.legend()
plt.show()
```

The fraction of informed traders first rises and then falls with the quality of information, while the informativeness of the price $1 - \kappa/n$ rises throughout.

```{solution-end}
```

```{exercise}
:label: gs_ex3

1. Derive the formula {eq}`gs-trade` for per capita net trade by solving {eq}`gs-clearing` for $X_I$.
1. Use {eq}`gs-trade-moments` and {eq}`gs-lambda-star` to derive the limits of the mean and variance of $\lambda^*(X_I - x)$ as $\sigma_x^2 \to 0$ and as $n \to \infty$ with $\sigma_u^2$ fixed.
1. Check the second limit by simulation for $n = 10^4$, and explain why trade is then almost perfectly correlated with the supply shock $x - \bar x$.
```

```{solution-start} gs_ex3
:class: dropdown
```

Write $d_I = \theta - RP$ for the informed traders' expected excess return, so that $X_I = d_I/(a\sigma_\varepsilon^2)$ and $E[u \mid w_\lambda] - RP = d_I + E[u \mid w_\lambda] - \theta$.

With $E[u \mid w_\lambda] - \theta = -\frac{m}{1 + m}(\theta - \bar \theta) - \frac{1}{1 + m} \frac{a \sigma_\varepsilon^2}{\lambda}(x - \bar x)$ and {eq}`gs-varuw`, market clearing becomes

$$
\frac{d_I}{a \sigma_\varepsilon^2} \left[ \lambda + (1 - \lambda) \frac{1 + m}{1 + m + nm} \right]
= x + \frac{1 - \lambda}{a \sigma_\varepsilon^2 (1 + m + nm)} \left[ m (\theta - \bar \theta) + \frac{a \sigma_\varepsilon^2}{\lambda} (x - \bar x) \right] .
$$

The bracket on the left equals $(1 + m + \lambda nm)/(1 + m + nm)$, so

$$
X_I = \frac{1 + m + nm}{1 + m + \lambda nm} x + \frac{1 - \lambda}{1 + m + \lambda nm} \left[ \frac{m}{a \sigma_\varepsilon^2} (\theta - \bar \theta) + \frac{1}{\lambda} (x - \bar x) \right] ,
$$

and subtracting $x = \bar x + (x - \bar x)$ gives {eq}`gs-trade`.

In equilibrium $m = m^*$ does not depend on $\sigma_x^2$, and $\lambda^* \to 0$ as $\sigma_x^2 \to 0$.

The mean $\lambda^*(1 - \lambda^*) n m^* \bar x/(1 + m^* + \lambda^* n m^*)$ goes to zero.

Multiplying $\lambda^{*2}$ into the bracket of {eq}`gs-trade-moments`, the variance is

$$
\left( \frac{1 - \lambda^*}{1 + m^* + \lambda^* n m^*} \right)^2
\left[ (\lambda^* n m^* + 1)^2 \sigma_x^2 + \left( \frac{\lambda^* m^*}{a \sigma_\varepsilon^2} \right)^2 \sigma_\theta^2 \right] ,
$$

and both terms go to zero.

As $n \to \infty$ with $\sigma_u^2$ fixed, $m^* = \kappa/(n - \kappa) \to 0$, $n m^* \to \kappa$, and $\lambda^* \to 0$ by the formula of {ref}`gs_ex2`.

The mean goes to zero, and so does the second term of the variance, because $\lambda^* m^*/(a \sigma_\varepsilon^2) = \sigma_x \sqrt{m^*}/\sigma_\theta \to 0$ by {eq}`gs-lambda-star`.

The first term converges to $\sigma_x^2$, because $\lambda^* n m^* \to 0$ and the prefactor $(1 - \lambda^*)/(1 + m^* + \lambda^* n m^*) \to 1$.

```{code-cell} ipython3
nn = 1e4
mk = mkt._replace(σ_θ2=σ_u2 * nn / (1 + nn), σ_ε2=σ_u2 / (1 + nn))
λ_n = equilibrium_λ(mk)
rng = np.random.default_rng(2)
θ_sim = mk.θ_bar + np.sqrt(mk.σ_θ2) * rng.standard_normal(500_000)
x_sim = mk.x_bar + np.sqrt(mk.σ_x2) * rng.standard_normal(500_000)
P, w, X_I, X_U = market_outcome(mk, λ_n, θ_sim, x_sim)
trade = λ_n * (X_I - x_sim)
mean, var = trade_moments(mk, λ_n)
print(f"λ* = {λ_n:.4f}")
print(f"mean of trade:     simulated {trade.mean():.4f},  formula {mean:.4f}")
print(f"variance of trade: simulated {trade.var():.4f},  formula {var:.4f},  σ_x^2 = {mk.σ_x2}")
print(f"correlation of trade with x - x_bar: {np.corrcoef(trade, x_sim - mk.x_bar)[0, 1]:.5f}")
```

By {eq}`gs-trade`, trade is

$$
\lambda^*(X_I - x) = \frac{1 - \lambda^*}{1 + m^* + \lambda^* n m^*}
\left[ (\lambda^* n m^* + 1)(x - \bar x) + \frac{\lambda^* m^*}{a \sigma_\varepsilon^2}(\theta - \bar \theta) + \lambda^* n m^* \bar x \right] .
$$

As $n \to \infty$, the coefficient of $x - \bar x$ goes to one, while the coefficient of $\theta - \bar \theta$ and the constant go to zero.

Trade therefore approaches the supply shock $x - \bar x$: the few informed traders absorb the whole shock, and by {eq}`gs-clearing` the holdings $X_U$ of the uninformed traders stay near $\bar x$.

```{solution-end}
```

[^asterisk]: Grossman and Stiglitz mark random variables with an asterisk, as in $u^*$ and $P_\lambda^*$.
    Our quotations keep the asterisks, and our text drops them.

[^a11b]: Their (A11b) gives $\operatorname{Var}(u \mid w_\lambda) = \sigma_\theta^2 + \sigma_\varepsilon^2 - \sigma_\theta^2/\operatorname{Var} w_\lambda$, with $\sigma_\theta^2$ in place of $\sigma_\theta^4$ in the last term; their (18) and the results that follow from it use the correct value.

[^aRc]: They write the factor as $e^{ac}$ in (13), (14), and everything derived from them, including (19)–(21), Theorems 4D and 5, and the costs $\hat c$ and $c^0$ on pp. 401 and 403.
    For the same reason their Theorem 4A, which lists what raises the equilibrium informativeness of the price, omits $R$.
    Their derivation drops the factor $R$ between (A17) and (A20).
    Their (12a) subtracts $c$ inside $R(W_{0i} - c)$, so the cost is paid at the start of the period and $e^{aRc}$ follows from their own timing.
    The two agree when $R = 1$.
    The quadrature in {ref}`Checking Theorem 2 <gs-check-theorem2>` distinguishes them.

[^chisq]: Grossman and Stiglitz obtain the same result from the moment generating function of a noncentral chi-square random variable.

[^theorem3]: Their definition of overall equilibrium (p. 398) states the corner conditions with strict inequalities, and so do the second and third sentences of their Theorem 3.
    The first sentence of Theorem 3, which allows $0 \leq \lambda \leq 1$ with $\gamma(\lambda) = 1$, covers the equalities.

[^thm6c]: Part \(c) of the proof of their Theorem 6 establishes this limit, which the statement of the theorem omits.

[^thm6b]: Their proof uses their (24), whose extra factor $1/n^2$ sends the variance to zero.

[^hayek]: The essay occupies pp. 519–530 of the *American Economic Review*, as their own reference list states, so the page they cite lies outside it.

[^trade]: Their (22) has $nm + a\sigma_\varepsilon^2/\lambda$ in place of $nm + 1/\lambda$ and $(m + 1)n - 1$ in place of $m/(a\sigma_\varepsilon^2)$.
    The coefficient $(m + 1)n - 1$ starts in the first line of their footnote 10, whose uninformed demand carries an extra factor $n$ on $(\bar \theta - RP_\lambda)(1 + m)$ and in its denominator.
    The coefficient $nm + a\sigma_\varepsilon^2/\lambda$ first appears in the footnote's last line, which drops the divisor $a\sigma_\varepsilon^2$ from two terms.
    The later lines of that footnote disagree with each other and with (22): the coefficient of $\theta - \bar \theta$ is $(m + 1)n - 1$ on p. 402 and $(m + 1) - 1 = m$, the correct value, on p. 403, and the last line divides by $(1 + m + \lambda nm)n$.
    Their (23) and (24) are $1/n$ and $1/n^2$ times the mean and variance of $\lambda$ times (22).
    Their (22) and (24) agree with {eq}`gs-trade` and {eq}`gs-trade-moments` for all parameter values only when $n = 1$ and $a \sigma_\varepsilon^2 = 1$, and their (23) only when $n = 1$.
