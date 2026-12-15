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

(noisy_rational_expectations)=
```{raw} jupyter
<div id="qe-notebook-header" align="right" style="text-align:right;">
        <a href="https://quantecon.org/" title="quantecon.org">
                <img style="width:250px;display:inline;" width="250px" src="https://assets.quantecon.org/img/qe-menubar-logo.svg" alt="QuantEcon">
        </a>
</div>
```

# Noisy Rational Expectations with Many Assets

```{contents} Contents
:depth: 2
```

## Overview

{cite:t}`grossman1976` studies a stock market in which traders have different private information about the payoff of a risky asset and the supply of the asset is fixed.

In his rational expectations equilibrium the price is a sufficient statistic for all private information, so each trader ignores its own signal, and demands do not depend on the price.

{cite:t}`Admati1985` (p. 647) states two consequences of such fully revealing prices:

> This destroys the incentives to purchase costly information (see Grossman and Stiglitz [13]), and makes the implementation of equilibrium through a market process extremely difficult (see Beja [4], for example).

{doc}`grossman_stiglitz`, the previous lecture, studies the first consequence in the economy of {cite:t}`GrossmanStiglitz1980`, with one risky asset, one signal that all informed traders share, and a choice whether to buy it.

When the supply of the risky asset is random, the price does not reveal everything that traders know, so traders can gain from information and demands respond to the price.

{cite:t}`Hellwig1980` studies such an economy with one risky asset and proves that it has a linear equilibrium.

{cite:t}`DiamondVerrecchia1981` find a closed-form equilibrium in a model that Admati (p. 630, n. 4) describes as "basically a special case" of hers, with one risky asset, identically distributed private signals, and identical preferences.

Admati finds a closed-form equilibrium with many risky assets, general covariance matrices of payoffs, supplies, and signal errors, and investors that differ in risk tolerance and in the precision of their private information.

Her abstract (p. 629) states what an economy with many assets adds:

> Because of the various interactions between the assets, phenomena appear that do not arise in models with a single risky asset. For example, an asset's equilibrium price might be decreasing in its own payoff and/or increasing in its own supply; an asset might be a Giffen good; a higher price for an asset (holding other prices fixed) might be "bad news" for the asset's payoff; and even for assets in fixed supply, uncertainty about other assets' supplies may prevent their prices from being fully revealing.

Admati's economy is static, and market clearing makes the information in prices independent of how investors interpret them, so after a change of variables her equilibrium solves linear equations.

In this lecture we

* derive the demand of an investor with constant absolute risk aversion that conditions on a private signal and on prices,
* derive Admati's closed-form equilibrium price function and check it against a brute-force computation with heterogeneous investors,
* show that the equilibrium price clears the market for a single investor that treats the average private signal as a signal of a particular precision,
* reproduce Admati's numerical example, in which an asset's price falls with its own payoff, a higher price is bad news, and an asset is a Giffen good,
* study economies in which some supplies are known, and
* describe Admati's extension to private information about portfolios.

{ref}`nre_ex1` studies the map from perceived to actual price functions and asks whether investors that iterate on it would find the equilibrium.

Several of Admati's printed formulas for beliefs and demands hold only when the average risk tolerance or the riskless return equals one, the values in her numerical examples, and a few contain misprints.

We state general versions, check them numerically, and record each discrepancy in a footnote or in the text.

As in {doc}`grossman_stiglitz`, we use the formulas for conditional normal distributions in {doc}`intermediate:multivariate_normal` and the perceived and actual laws of motion of {doc}`intermediate:rational_expectations`.

This lecture follows Admati's notation: $a$ indexes investors, $\rho_a$ is a risk tolerance, and $Z$ is a supply.

In {doc}`grossman_stiglitz`, $a$ is a coefficient of absolute risk aversion, $u$ is the payoff, $n = \sigma_\theta^2/\sigma_\varepsilon^2$, and $\lambda$ is the fraction of informed traders.

Here $u$ is the variance of supply when there is one asset, $n$ is the number of risky assets, and $\lambda$ is a relaxation parameter.

{ref}`The last section of that lecture <gs-one-to-many>` lists the other differences.

We use the following imports.

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
from collections import namedtuple
from numpy.linalg import inv, solve

np.set_printoptions(precision=3, suppress=True)
```

## The economy

### Assets and investors

A continuum of investors indexed by $a \in [0, 1]$ trade in one period and consume in the next.

They trade a riskless asset with gross return $R$ and $n$ risky assets.

Risky asset $i$ pays $F_i$ units of the consumption good, and $F = (F_1, \ldots, F_n)'$.

The riskless asset is the numeraire, and $P$ is the vector of prices of the risky assets.

An investor that starts with wealth $W_{0a}$ and holds the vector $D_a$ of risky assets ends with wealth

$$
W_{1a} = R W_{0a} + D_a'(F - RP) .
$$

Investor $a$ has utility $-\exp(-W_{1a}/\rho_a)$, where $\rho_a > 0$ is its risk tolerance.

The payoff vector and the per capita supply of the risky assets are independent normal vectors,

$$
F \sim {\mathcal N}(\bar F, V), \qquad Z \sim {\mathcal N}(\bar Z, U),
$$

with $V$ and $U$ positive definite.

Investor $a$ sees a private signal

$$
Y_a = F + \varepsilon_a, \qquad \varepsilon_a \sim {\mathcal N}(0, S_a),
$$

where the errors $\varepsilon_a$ are independent of $F$, of $Z$, and of each other.

Admati restricts $V$, $U$, and $S_a$ only to be positive definite, so payoffs, supplies, and signal errors can be correlated across assets in any pattern, and investors can differ in how precisely they observe each asset.

She also allows uninformed investors, with $S_a^{-1} = 0$, and investors that observe only some assets, provided that a positive measure of investors have a positive definite precision matrix $S_a^{-1}$.

Two aggregates over investors determine the equilibrium, the average risk tolerance and the integral $Q$ of precision matrices weighted by risk tolerance:

```{math}
:label: nre-aggregates

\bar \rho = \int_0^1 \rho_a \, da, \qquad Q = \int_0^1 \rho_a S_a^{-1} \, da .
```

Admati sets the cross-section average of any family of independent, mean-zero random variables with uniformly bounded variances to zero, so that $\int_0^1 \rho_a S_a^{-1} \varepsilon_a \, da = 0$.

In particular, $\int_0^1 \rho_a S_a^{-1} Y_a \, da = QF$, and because $Q$ is nonsingular, the market as a whole knows the payoffs.[^convention]

In {doc}`grossman_stiglitz`, by contrast, all informed traders see the same signal, and the market as a whole does not know the payoff.

### Demand of an investor with constant absolute risk aversion

As in {doc}`grossman_stiglitz`, if $F$ is normal conditional on investor $a$'s information, with mean $E_a F$ and covariance matrix $V_a$, the investor maximizes $D_a'(E_a F - RP) - D_a' V_a D_a/(2 \rho_a)$ and demands

```{math}
:label: nre-demand

D_a = \rho_a V_a^{-1} (E_a F - RP) .
```

Demand does not depend on wealth, so the distribution of wealth across investors does not affect equilibrium prices.

Formula {eq}`nre-demand` is the vector version of the demands {eq}`gs-informed` and {eq}`gs-uninformed` of {doc}`grossman_stiglitz`, and like them it is the mean-variance portfolio rule {eq}`risky-portfolio` of {doc}`black_litterman`, here with $\Sigma = V_a$ and $\delta = 1/\rho_a$.

In a rational expectations equilibrium, $E_a F$ and $V_a$ depend on the price, because investors use the price as information.

### Equilibrium

Admati defines an equilibrium as a price vector $P$ and demand functions $D_a(Y_a, P)$ such that

* $P$ is a function of $(F, Z)$,
* $D_a(Y_a, P)$ maximizes $E[-\exp(-W_{1a}/\rho_a) \mid Y_a, P]$ when investor $a$ knows the joint distribution of $(F, Y_a, P)$, and
* markets clear: $\int_0^1 D_a(Y_a, P) \, da = Z$.

The first condition requires the price to depend only on market aggregates; no single investor's signal error affects it.

The economy has fully revealing equilibria.

One fully revealing equilibrium has $P = F/R$: every investor learns $F$ from it, all risky assets become riskless, and investors are indifferent about how much of each to hold, so markets can clear.

Admati sets such equilibria aside for two reasons.

First, as Admati (p. 636) writes, "these prices are not measurable with respect to market excess demands"; at a price that reveals $F$ every risky asset is riskless, so investors have no uniquely defined demand for it (p. 636, n. 10).

Second, Admati (pp. 636–637) seeks equilibria that approximate those of large economies with finitely many investors, in which the market as a whole does not know $F$ exactly.[^limits]

She looks for equilibria in the class of linear price functions

```{math}
:label: nre-price

P = A_0 + A_1 F - A_2 Z, \qquad A_2 \text{ nonsingular} .
```

In an economy with finitely many investors, every equilibrium price that is linear in signals and supplies has a nonsingular $A_2$.

Admati (p. 633) gives the intuition with one risky asset: because agents do not know the payoff, "the risk premium for holding the asset, and therefore its price, will depend on how much of it must be held in equilibrium, namely Z."

In an economy with $N$ investors, a linear price makes $(F, Y_a, P)$ jointly normal, so each demand is linear, $D_a = G_{0a} + G_{1a} Y_a - G_{2a} P$.

Because the $N$ signals leave residual uncertainty about $F$, each conditional covariance matrix is nonsingular and each $G_{2a}$ is finite.

If $\frac{1}{N} \sum_a G_{2a}$ were singular, some portfolio $c$ would have an aggregate demand $c' \frac{1}{N} \sum_a D_a$ that does not depend on prices.

That demand depends only on the private signals.

Market clearing sets it equal to $c'Z$, which is independent of the private signals and has positive variance, a contradiction.

Market clearing then gives $A_2 = (\frac{1}{N} \sum_a G_{2a})^{-1}$, so $A_2$ is nonsingular.

She describes the consequence (p. 633):

> The nonsingularity of both $A_2$ and $U$ prevents linear rational expectations equilibrium prices from being a sufficient statistic for any combination of the private information signals.

In the continuum economy a price can reveal $F$; then every $V_a = 0$, demands are not uniquely defined, and the first step of the argument fails, so Admati imposes nonsingularity of $A_2$ as part of the class {eq}`nre-price`.

## Solving for the equilibrium

(nre_price_signal)=
### The price as a signal

Suppose that investors believe that prices follow

$$
P = A_0^p + A_1^p F - A_2^p Z, \qquad A_2^p \text{ nonsingular},
$$

where the superscript $p$ marks **perceived coefficients**, and let $\Theta = (A_2^p)^{-1} A_1^p$.

An investor that knows $A_0^p$ and $A_2^p$ can transform the price vector into

$$
s = (A_2^p)^{-1}(P - A_0^p),
$$

which it believes equals $\Theta F - Z$.

Under that belief, $s + \bar Z = \Theta F - (Z - \bar Z)$ is a signal of $F$ with noise covariance matrix $U$, so its precision matrix as a signal of $F$ is $\Theta' U^{-1} \Theta$.

With normal priors and independent normal signals, posterior precisions are sums of prior and signal precisions, which follows from the conditional normal formulas of {doc}`intermediate:multivariate_normal`, so

```{math}
:label: nre-posterior

V_a^{-1} = V^{-1} + S_a^{-1} + \Theta' U^{-1} \Theta, \qquad
E_a F = V_a \left[ V^{-1} \bar F + S_a^{-1} Y_a + \Theta' U^{-1} (s + \bar Z) \right] .
```

Admati (p. 656, n. 31) calls this "the familiar result that 'precisions add' in regressions of normal variables with our structure."

### Market clearing

Write investor $a$'s forecast as $E_a F = B_{0a} + B_{1a} Y_a + B_{2a} P$.

Admati (p. 638) describes the problem that market clearing poses; her (13)–(15) are the conditions that market clearing imposes on the price coefficients:

> Since $B_{ia}$ and $V_a$ are functions of $A_i$, $i = 0, 1, 2$, solving (13)–(15) for $A_0$, $A_1$, and $A_2$ is a fixed point problem in the Euclidean space of dimension $2n^2 + n$. It turns out, however, that although the system is nonlinear, it can be solved using a specific sequence of steps, and it has a unique solution.

Substituting {eq}`nre-posterior` into {eq}`nre-demand` gives

$$
D_a = \rho_a \left[ V^{-1} \bar F + S_a^{-1} Y_a + \Theta' U^{-1}(s + \bar Z) \right] - R \rho_a V_a^{-1} P .
$$

The private signal enters demand with coefficient $\rho_a S_a^{-1}$, which does not depend on the perceived coefficients.

The posterior mean puts weight $V_a S_a^{-1}$ on the signal, and the investor scales its position by $\rho_a V_a^{-1}$, so the posterior covariance matrix cancels.

Admati's Lemma 3.2 states the cancellation: if $B_{1a}$ is the coefficient on $Y_a$ in $E_a F$, then $V_a^{-1} B_{1a} = S_a^{-1}$.[^lemma32]

Averaging over investors, $\int_0^1 \rho_a S_a^{-1} Y_a \, da = Q F$ by {eq}`nre-aggregates` and the convention on errors, and

$$
\int_0^1 \rho_a V_a^{-1} \, da = M(\Theta) \equiv \bar \rho V^{-1} + Q + \bar \rho \, \Theta' U^{-1} \Theta .
$$

Using $s = (A_2^p)^{-1}(P - A_0^p)$, the market-clearing condition $\int_0^1 D_a \, da = Z$ becomes

```{math}
:label: nre-clearing

\left[ R M(\Theta) - \bar \rho \, \Theta' U^{-1} (A_2^p)^{-1} \right] P
= \bar \rho V^{-1} \bar F + \bar \rho \, \Theta' U^{-1} \left(\bar Z - (A_2^p)^{-1} A_0^p \right) + Q F - Z .
```

Equation {eq}`nre-clearing` gives the actual price function $P = A_0 + A_1 F - A_2 Z$ that the perceived coefficients generate, provided that the matrix on the left is nonsingular.

Private information enters aggregate demand only through $QF$, and supply enters it one for one, so the actual price is a nonsingular linear transformation of $QF - Z$ plus a constant.

For any perceived coefficients, the actual price function therefore has $A_2^{-1} A_1 = Q$.

{ref}`gs_ex1` of {doc}`grossman_stiglitz` finds the one-asset version: in that lecture's notation, whatever the uninformed traders believe, the actual price function has $\beta_x/\beta_\theta = a\sigma_\varepsilon^2/\lambda$.

(nre_fixed_point)=
### The fixed point

For any perceived coefficients, the matrix on the left of {eq}`nre-clearing` is the inverse of the actual $A_2$, because $Z$ enters the right side with coefficient $-I$.

In an equilibrium the perceived and actual price functions agree, as in {doc}`intermediate:rational_expectations`, so $A_i^p = A_i$ and $\Theta = Q$, and

$$
A_2^{-1} = R M - \bar \rho \, Q U^{-1} A_2^{-1}, \qquad M \equiv M(Q) = \bar \rho V^{-1} + \bar \rho \, Q U^{-1} Q + Q .
$$

The matrix $H \equiv I + \bar \rho \, Q U^{-1}$ is nonsingular because $Q U^{-1}$ has the same eigenvalues as the positive semidefinite matrix $U^{-1/2} Q U^{-1/2}$, so $A_2 = R^{-1} M^{-1} H$ and $A_1 = A_2 Q$.

The constant in {eq}`nre-clearing` must equal $A_2^{-1} A_0$, which gives

```{math}
:label: nre-A0

A_2^{-1} A_0 = \bar \rho \, H^{-1} (V^{-1} \bar F + Q U^{-1} \bar Z) .
```

In the variables $A_2^{-1}$ and $A_2^{-1} A_0$ these equilibrium conditions are linear.

Collecting results gives Admati's Theorem 3.1.

```{prf:theorem} Admati's Theorem 3.1
:label: nre-theorem
:nonumber:

The class {eq}`nre-price` contains exactly one rational expectations equilibrium price.
Its coefficients are

$$
A_0 = \frac{\bar \rho}{R} M^{-1} (V^{-1} \bar F + Q U^{-1} \bar Z), \qquad
A_1 = \frac{1}{R} M^{-1} (Q + \bar \rho \, Q U^{-1} Q), \qquad
A_2 = \frac{1}{R} M^{-1} H,
$$

where $M = \bar \rho V^{-1} + \bar \rho \, Q U^{-1} Q + Q$ and $H = I + \bar \rho \, Q U^{-1}$.
```

### Information in prices

In equilibrium the price vector conveys the same information as $s = QF - Z$, or as $Q^{-1} s = F - Q^{-1} Z$, a signal of $F$ with noise covariance matrix $Q^{-1} U Q^{-1}$.

The one-asset counterpart in {doc}`grossman_stiglitz` is the signal $w_\lambda$, which, in that lecture's notation, conveys the informed traders' common signal $\theta$ with noise variance $(a\sigma_\varepsilon^2/\lambda)^2 \sigma_x^2$.

A larger precision matrix makes prices more informative in Blackwell's sense ({doc}`intermediate:blackwell_kihlstrom`).

Multiplying $Q$ by a scalar $c > 0$ multiplies the precision matrix $Q U^{-1} Q$ of this signal by $c^2$, and raising $U$ in the positive semidefinite order lowers it.

Here investors' information is fixed, so more noise in supplies makes prices less informative; in {doc}`grossman_stiglitz`, in an interior equilibrium, the fraction of informed traders rises in proportion to $\sigma_x$, and the precision of $w_\lambda$ does not change.

The precision matrix does not depend on $V$, and it does not depend on how investors use prices.

As $U^{-1} \to 0$, prices convey no information, and

$$
A_1 \to \frac{1}{R} (\bar \rho V^{-1} + Q)^{-1} Q, \qquad A_2 \to \frac{1}{R} (\bar \rho V^{-1} + Q)^{-1} .
$$

The limits are the coefficients of a Walrasian equilibrium in which investors do not use prices as information.

In that equilibrium $A_2$ is symmetric and positive definite, so the price of each asset falls with its own supply, and when $Q$ is diagonal each price rises with its own payoff.

As $U \to 0$, $A_1 \to I/R$, $A_2 \to Q^{-1}/R$, and $A_0 \to Q^{-1} \bar Z / R$, so the price converges to the fully revealing price $F/R$.

### Beliefs and demands

By Admati's Corollary 3.3, in equilibrium the coefficients of investor $a$'s forecast are

```{math}
:label: nre-beliefs

\begin{aligned}
B_{1a} & = V_a S_a^{-1}, \qquad B_{2a} = V_a Q U^{-1} A_2^{-1}, \\
B_{0a} & = V_a H^{-1} (V^{-1} \bar F + Q U^{-1} \bar Z), \\
V_a & = \left( V^{-1} + S_a^{-1} + Q U^{-1} Q \right)^{-1} .
\end{aligned}
```

The formulas for $B_{1a}$, $B_{2a}$, and $V_a$ come from {eq}`nre-posterior` with $\Theta = Q$ and $s = A_2^{-1}(P - A_0)$, and $B_{0a}$ comes from substituting {eq}`nre-A0`.

Investor $a$'s demand is $D_a = G_{0a} + G_{1a} Y_a - G_{2a} P$ (her Corollary 3.4), where

```{math}
:label: nre-G

\begin{aligned}
G_{1a} & = \rho_a S_a^{-1}, \qquad G_{2a} = \rho_a (K + R S_a^{-1}), \qquad K = R \, H^{-1} V^{-1}, \\
G_{0a} & = \rho_a H^{-1} (V^{-1} \bar F + Q U^{-1} \bar Z) .
\end{aligned}
```

To derive $K$, substitute $B_{2a}$ from {eq}`nre-beliefs` to get $G_{2a} = \rho_a \left[ R V_a^{-1} - Q U^{-1} A_2^{-1} \right]$, substitute $A_2^{-1} = R H^{-1} M$, and use the fact that $Q U^{-1}$ commutes with $H^{-1}$.

Averaging $G_{2a}$ over investors gives $\bar \rho K + R Q = A_2^{-1}$, as market clearing requires, so $K = (A_2^{-1} - RQ)/\bar \rho$.

The demand slope $G_{2a} = \rho_a V_a^{-1}(R I - B_{2a})$ has two parts.

The term $\rho_a R V_a^{-1}$ is the usual **substitution effect**.

Admati (p. 645) calls the term $\rho_a V_a^{-1} B_{2a}$ that the slope subtracts the "**information effect**," because it "captures changes in the desirability of an asset due to the change in beliefs about its payoff in response to a change in its (equilibrium) price."

Averaging the two parts over investors splits the slope $A_2^{-1}$ of aggregate demand into a substitution effect $RM$ and an information effect $\bar \rho \, Q U^{-1} A_2^{-1}$, and the equation for $A_2^{-1}$ in {ref}`the section on the fixed point <nre_fixed_point>` states that the slope equals the first minus the second.

With identically distributed signals, $S_a = S$ for all $a$, so $Q = \bar \rho S^{-1}$ and $G_{2a} = (\rho_a/\bar \rho) A_2^{-1}$.

These formulas generalize Admati's (23)–(30), which her Section 4 example evaluates at $\bar \rho = R = 1$, values that also reproduce the numbers of her Section 5.[^printed]

Admati (p. 640) lists features of the demand function, among them:

> First, $G_{0a}$, the constant term, depends on $a$ only through $\rho_a$, the risk tolerance coefficient, but does not depend on the private information precision. Second, the coefficient $G_{1a}$ of the private information signal is independent of the rest of the market (i.e., of $U$, $V$, $Q$, and $\bar \rho$) and depends only on $\rho_a$ and $S_a$.

An uninformed investor demands $\rho_a (G_0 - K P)$, where $G_0 = G_{0a}/\rho_a$, so its demand slope is $\rho_a K$.[^uninformed]

If $U^{-1} = 0$, prices convey no information, $K = R V^{-1}$, and the uninformed investor's demand slope is the substitution effect alone.

When prices convey information, a change in prices changes the uninformed investor's forecasts, and $K$ includes the information effect.

### A representative investor

Consider one investor with risk tolerance $\bar \rho$ and prior ${\mathcal N}(\bar F, V)$ that observes the price and a private signal whose realization equals the average signal $F$, and that believes that the signal has precision matrix $Q/\bar \rho$.

The investor treats its signal as noisy, although the signal equals $F$.

Its posterior precision matrix is $V^{-1} + Q/\bar \rho + Q U^{-1} Q = M/\bar \rho$.

Let $\tilde E F$ denote its posterior mean.

Its demand at prices $P$ is

$$
\bar \rho \, \frac{M}{\bar \rho} (\tilde E F - RP) = \bar \rho V^{-1} \bar F + Q F + \bar \rho \, Q U^{-1}(s + \bar Z) - R M P ,
$$

where $s = A_2^{-1}(P - A_0)$, and this demand equals aggregate demand in the economy.

The equilibrium price therefore clears the market at every realization of $(F, Z)$ for this one investor holding the entire supply $Z$.[^representative]

### Average prices and risk premia

Taking expectations of {eq}`nre-price` and substituting the coefficients of {prf:ref}`Theorem 3.1 <nre-theorem>` gives Admati's Corollary 3.5,

```{math}
:label: nre-mean-price

\bar P = E P = \frac{1}{R} \left( \bar F - M^{-1} \bar Z \right) .
```

The average risk premium is $\bar F - R \bar P = M^{-1} \bar Z$.

Admati (p. 641, n. 13) compares it with two benchmarks: it would be $V \bar Z / \bar \rho$ without any information, and $(\bar \rho V^{-1} + Q)^{-1} \bar Z$ if investors ignored the information in prices.

In the positive semidefinite order $M \geq \bar \rho V^{-1} + Q \geq \bar \rho V^{-1}$.

Using private information, and then the information in prices, therefore lowers each diagonal element of the matrix that multiplies $\bar Z$ in the average risk premium, and so does a fall in $U$.

More precise private information need not lower it, because the precision $Q U^{-1} Q$ of prices need not rise when $Q$ rises in the positive semidefinite order.

Admati interprets {eq}`nre-mean-price` as a Walrasian price.

If every investor believed that $F \sim {\mathcal N}(\bar F, \Omega)$ with

$$
\Omega = \left( V^{-1} + Q U^{-1} Q + Q/\bar \rho \right)^{-1} = \bar \rho M^{-1},
$$

aggregate demand at price $\bar P$ would be $\bar \rho \, \Omega^{-1}(\bar F - R \bar P)$, and setting it equal to $\bar Z$ gives {eq}`nre-mean-price`.

The matrix $\Omega$ is the posterior covariance matrix of the representative investor, whose signal has precision matrix $Q/\bar \rho$.[^omega]

(nre_check)=
### Checking the formulas

The functions `equilibrium`, `beliefs`, and `demand_coefficients` evaluate {prf:ref}`Theorem 3.1 <nre-theorem>`, {eq}`nre-beliefs`, and {eq}`nre-G`.

An `Economy` holds $V$, $U$, $R$, $\bar F$, $\bar Z$, and the aggregates $\bar \rho$ and $Q$.

The functions take an investor's precision matrix $S_a^{-1}$ as an input, so that uninformed investors, with $S_a^{-1} = 0$, are allowed.

```{code-cell} ipython3
Economy = namedtuple('Economy', ['V', 'U', 'Q', 'ρ_bar', 'R', 'F_bar', 'Z_bar'])


def H_matrix(economy):
    "The matrix H = I + ρ̄ Q U^{-1}."
    return np.eye(len(economy.V)) + economy.ρ_bar * economy.Q @ inv(economy.U)


def equilibrium(economy):
    "Coefficients A0, A1, A2 of the equilibrium price P = A0 + A1 F - A2 Z."
    V, U, Q, ρ_bar, R = economy.V, economy.U, economy.Q, economy.ρ_bar, economy.R
    H = H_matrix(economy)
    M = ρ_bar * inv(V) + ρ_bar * Q @ inv(U) @ Q + Q
    A0 = ρ_bar / R * solve(M, inv(V) @ economy.F_bar + Q @ inv(U) @ economy.Z_bar)
    A1 = solve(M, H @ Q) / R
    A2 = solve(M, H) / R
    return A0, A1, A2


def beliefs(economy, S_inv):
    "Coefficients of E(F | Y, P) = B0 + B1 Y + B2 P and the matrix Var(F | Y, P)."
    V, U, Q = economy.V, economy.U, economy.Q
    _, _, A2 = equilibrium(economy)
    Va = inv(inv(V) + S_inv + Q @ inv(U) @ Q)
    B0 = Va @ solve(H_matrix(economy),
                    inv(V) @ economy.F_bar + Q @ inv(U) @ economy.Z_bar)
    B1 = Va @ S_inv
    B2 = Va @ Q @ inv(U) @ inv(A2)
    return B0, B1, B2, Va


def demand_coefficients(economy, S_inv, ρ_a):
    "Coefficients of the demand D = G0 + G1 Y - G2 P of an investor with risk tolerance ρ_a."
    V, U, Q, R = economy.V, economy.U, economy.Q, economy.R
    H = H_matrix(economy)
    K = R * solve(H, inv(V))
    G0 = ρ_a * solve(H, inv(V) @ economy.F_bar + Q @ inv(U) @ economy.Z_bar)
    G1 = ρ_a * S_inv
    G2 = ρ_a * (K + R * S_inv)
    return G0, G1, G2
```

The check computes beliefs and demands without these formulas, from the price function that `equilibrium` returns.

For each type of investor, it computes the regression of $F$ on $(Y_a, P)$ from the joint normal distribution of $(F, Y_a, P)$ implied by a price function, forms the demand {eq}`nre-demand`, and averages demands across types.

An uninformed investor regresses $F$ on $P$ alone.

The brute-force check handles informed investors with a positive definite precision matrix and uninformed investors.

```{code-cell} ipython3
def regression_on_signals(economy, S_inv, A0, A1, A2):
    "Beliefs B0, B1, B2, Va from the joint distribution of (F, Y, P) when P = A0 + A1 F - A2 Z."
    # S_inv must be positive definite (informed) or zero (uninformed)
    V, U, F_bar, Z_bar = economy.V, economy.U, economy.F_bar, economy.Z_bar
    n = len(V)
    Σ_PP = A1 @ V @ A1.T + A2 @ U @ A2.T
    if np.allclose(S_inv, 0):                      # uninformed: condition on P only
        B2 = V @ A1.T @ inv(Σ_PP)
        B1 = np.zeros((n, n))
        Va = V - B2 @ A1 @ V
    else:
        S = inv(S_inv)
        Σ_xx = np.block([[V + S, V @ A1.T], [A1 @ V, Σ_PP]])
        Σ_Fx = np.hstack([V, V @ A1.T])
        B = Σ_Fx @ inv(Σ_xx)
        B1, B2 = B[:, :n], B[:, n:]
        Va = V - B @ Σ_Fx.T
    B0 = F_bar - B1 @ F_bar - B2 @ (A0 + A1 @ F_bar - A2 @ Z_bar)
    return B0, B1, B2, Va
```

We take three assets and three types of investors with population shares 0.5, 0.3, and 0.2 and risk tolerances 1.5, 0.7, and 3; the third type is uninformed.

Average risk tolerance is $\bar \rho = 1.56$ and the riskless return is $R = 1.04$, values at which several of Admati's printed formulas fail.

```{code-cell} ipython3
rng = np.random.default_rng(1234)
n = 3


def random_pd(scale, rng):
    "A random positive definite n x n matrix."
    X = rng.normal(size=(n, n))
    return scale * X @ X.T + 0.2 * np.eye(n)


V, U = random_pd(1.0, rng), random_pd(0.5, rng)
F_bar, Z_bar = rng.normal(size=n), rng.normal(size=n)
R = 1.04

# investor types: (population share, risk tolerance, precision matrix of signal)
types = [(0.5, 1.5, inv(random_pd(0.8, rng))),
         (0.3, 0.7, inv(random_pd(2.0, rng))),
         (0.2, 3.0, np.zeros((n, n)))]
ρ_bar = sum(w * ρ_a for w, ρ_a, _ in types)
Q = sum(w * ρ_a * S_inv for w, ρ_a, S_inv in types)
econ = Economy(V, U, Q, ρ_bar, R, F_bar, Z_bar)

A0, A1, A2 = equilibrium(econ)

I = np.eye(n)
coef_const, coef_F, coef_Z = np.zeros(n), np.zeros((n, n)), np.zeros((n, n))
errors = []
for w, ρ_a, S_inv in types:
    B0, B1, B2, Va = regression_on_signals(econ, S_inv, A0, A1, A2)
    # demand ρ_a Va^{-1}(B0 + B1 Y + (B2 - R I) P), with the average signal equal to F
    L = ρ_a * inv(Va)
    coef_const += w * L @ (B0 + (B2 - R * I) @ A0)
    coef_F += w * L @ (B1 + (B2 - R * I) @ A1)
    coef_Z += w * L @ (B2 - R * I) @ (-A2)
    # compare with the closed-form beliefs and demands
    closed = beliefs(econ, S_inv)
    G0, G1, G2 = demand_coefficients(econ, S_inv, ρ_a)
    brute = (B0, B1, B2, Va)
    errors += [np.max(np.abs(c - b)) for c, b in zip(closed, brute)]
    errors += [np.max(np.abs(G0 - L @ B0)), np.max(np.abs(G1 - L @ B1)),
               np.max(np.abs(G2 - L @ (R * I - B2)))]

print(f"ρ̄ = {ρ_bar:.2f}")
print("aggregate demand minus supply, coefficients on (1, F, Z): "
      f"{np.max(np.abs(coef_const)):.1e}, {np.max(np.abs(coef_F)):.1e}, "
      f"{np.max(np.abs(coef_Z - I)):.1e}")
print(f"max |closed form - brute force| for beliefs and demands: {max(errors):.1e}")
print(f"max |A2^{{-1}} A1 - Q|: {np.max(np.abs(solve(A2, A1) - Q)):.1e}")
```

Aggregate demand equals supply for all values of $F$ and $Z$, and the closed-form beliefs and demands agree with the brute-force regressions.

We check the representative investor's demand on three draws of $(F, Z)$.

```{code-cell} ipython3
rng = np.random.default_rng(0)
M = ρ_bar * inv(V) + ρ_bar * Q @ inv(U) @ Q + Q
for _ in range(3):
    F = rng.multivariate_normal(F_bar, V)
    Z = rng.multivariate_normal(Z_bar, U)
    P = A0 + A1 @ F - A2 @ Z
    s = Q @ F - Z
    # posterior mean of an investor with precision Q/ρ_bar whose signal equals F
    E_rep = solve(M / ρ_bar, inv(V) @ F_bar + Q @ F / ρ_bar + Q @ inv(U) @ (s + Z_bar))
    demand_rep = ρ_bar * (M / ρ_bar) @ (E_rep - R * P)
    print(f"max |demand of representative investor - Z|: {np.max(np.abs(demand_rep - Z)):.1e}")
```

We also check the formula for identical signals, $G_{2a} = (\rho_a/\bar \rho) A_2^{-1}$, in a second economy in which every investor has the same precision matrix.

```{code-cell} ipython3
S_inv_common = inv(random_pd(0.8, np.random.default_rng(7)))
econ_iid = econ._replace(Q=ρ_bar * S_inv_common)
_, _, A2_iid = equilibrium(econ_iid)
iid_error = max(np.max(np.abs(demand_coefficients(econ_iid, S_inv_common, ρ_a)[2]
                              - ρ_a / ρ_bar * inv(A2_iid)))
                for _, ρ_a, _ in types)
print(f"identical signals, max |G2a - (ρ_a/ρ̄) A2^{{-1}}|: {iid_error:.1e}")
```

## How prices and beliefs respond

### Simple and multiple associations

Admati (p. 642) quotes a conjecture of {cite:t}`Milgrom1981` (p. 381), which Milgrom verified in a model with one risky asset and homogeneous information:

> ... in a rational expectations model the arrival of good news about a firm's prospects would cause the price of its stock to rise.

Admati asks whether that conclusion survives with many assets, and she distinguishes two questions.

The first is statistical: does a higher payoff $F_k$ make a higher price $P_k$ more likely, with all other variables free to move?

Her Proposition 4.1 says yes.

Because $(F_k, P_k)$ are jointly normal, it suffices that $\operatorname{Cov}(F_k, P_k) > 0$.

The covariance matrix $\operatorname{Cov}(P, F)$ equals $A_1 V$, and with $\Psi = Q + \bar \rho \, Q U^{-1} Q$,

$$
A_1 V = \frac{1}{R} (\bar \rho V^{-1} + \Psi)^{-1} \Psi V = \frac{1}{R} \left( V^{-1} + \bar \rho \, V^{-1} \Psi^{-1} V^{-1} \right)^{-1} ,
$$

which is symmetric and positive definite, so its diagonal elements are positive.[^prop41]

The same argument shows that the conditional distribution of $F_k$ given $P_k$ rises with $P_k$.

The second question is a comparative static: does $P_k$ rise when $F_k$ rises and all other payoffs and all supplies stay fixed?

The answer is the sign of the $k$th diagonal element of $A_1$.

Similarly, the $(k, \ell)$ element of $B_{2a}$ measures how investor $a$'s forecast of $F_k$ changes when $P_\ell$ rises and other prices and the investor's signal stay fixed.

Admati (p. 646) states the difference between the two questions:

> The basic difference between $A_1 V$ and $A_1$ is that the elements of $A_1 V$ are, when divided by the appropriate variance, coefficients in *simple* regressions of prices on payoffs (or payoffs on prices), while those of $A_1$ are coefficients in the *multiple* regression of prices on payoffs (and supplies).

(nre_one_asset)=
### One risky asset

With one risky asset, $V = v$, $U = u$, $Q = q$, and $S_a = \sigma_a^2$ are scalars, $M = \bar \rho / v + \bar \rho q^2/u + q$, and

$$
A_1 = \frac{q (1 + \bar \rho q/u)}{R M}, \qquad A_2 = \frac{1 + \bar \rho q/u}{R M}, \qquad
K = \frac{R}{v (1 + \bar \rho q/u)} .
$$

All are positive, so the price rises with the payoff and falls with the supply.

By {eq}`nre-beliefs`, $B_{1a} = V_a/\sigma_a^2 \geq 0$ and $B_{2a} = V_a q/(u A_2) > 0$, so a higher price is good news.

By {eq}`nre-G`, $G_{2a} = \rho_a (K + R/\sigma_a^2) > 0$, so the risky asset is never a Giffen good, and since $G_{2a} = \rho_a V_a^{-1} (R - B_{2a})$, $B_{2a} < R$, so the information effect $\rho_a V_a^{-1} B_{2a}$ is smaller than the substitution effect $\rho_a R V_a^{-1}$.

Admati (p. 647, n. 20) compares this with Grossman's economy, in which supply is known: "in a model without supply noise (as in Grossman [10]), the information effect and the substitution effect cancel each other exactly, so that demands are unresponsive to prices, while in the noisy model the information effect is relatively weaker."

In the formula for $K$, the uninformed investor's demand slope $\rho_a K$ goes to zero as $u \to 0$.

Admati's example shows that with two assets the signs of $A_1$, $A_2$, $B_{2a}$, $K$, and $G_{2a}$ can reverse, and that a diagonal element of $B_{2a}$ can exceed $R$.

In her example $B_{1a} = V_a$ stays positive definite because $S_a = I$, but Admati (p. 645) notes that correlated signal errors can make diagonal elements of $B_{1a}$ negative.

(nre_example)=
### Admati's example

Admati's example has two risky assets, $S_a = I$ for every investor, $\bar \rho = R = 1$, and

$$
V = \begin{bmatrix} 1 & 5 \\ 5 & 26 \end{bmatrix}, \qquad
U = \begin{bmatrix} 5 & 3 \\ 3 & 2 \end{bmatrix} .
$$

Payoffs are highly correlated, with correlation $5/\sqrt{26} \approx 0.98$, and so are supplies, with correlation $3/\sqrt{10} \approx 0.95$.

The second payoff has the larger variance, and the first supply has the larger variance.

With $S_a = I$ and $\bar \rho = 1$, $Q = I$, so $A_1 = A_2 Q = A_2$.

```{code-cell} ipython3
ex = Economy(V=np.array([[1.0, 5.0], [5.0, 26.0]]),
             U=np.array([[5.0, 3.0], [3.0, 2.0]]),
             Q=np.eye(2), ρ_bar=1.0, R=1.0,
             F_bar=np.zeros(2), Z_bar=np.zeros(2))
S_inv_ex = np.eye(2)

A0_ex, A1_ex, A2_ex = equilibrium(ex)
_, B1_ex, B2_ex, Va_ex = beliefs(ex, S_inv_ex)
_, G1_ex, G2_ex = demand_coefficients(ex, S_inv_ex, ρ_a=1.0)
print("A1 = A2 =\n", A1_ex)
print("B1 = Va =\n", Va_ex)                  # S_a = I, so B1 = Va
print("B2 =\n", B2_ex)
print("G2 (ρ_a = 1) =\n", G2_ex)
```

These numbers agree with Admati's (p. 643).

They display three anomalies.

* $(B_{2a})_{11} < 0$ and $(B_{2a})_{21} < 0$: a higher price of asset 1, with the price of asset 2 and the investor's signal fixed, lowers the investor's forecasts of both payoffs.
* $(A_1)_{11} < 0$ and $(A_2)_{11} < 0$: the price of asset 1 falls with its own payoff and rises with its own supply.
* $(G_{2a})_{22} < 0$: demand for asset 2 rises with its own price, so asset 2 is a Giffen good, even though demand has no wealth effects.

Admati (p. 644) locates the source of the first anomaly in the covariance structure:

> The explanation lies in the covariance structure of payoffs and supplies. Specifically, it is the high positive correlation between both payoffs and supplies, together with the asymmetry in their variances, which is responsible for this phenomenon.

If $F_1$ rose, $F_2$ would probably rise by more, which would raise $P_2$.

For $P_2$ to stay fixed, $Z_2$ would have to rise, and then $Z_1$ would probably rise by more, which would lower $P_1$.

A rise in $P_1$ with $P_2$ fixed is therefore more likely to come from a fall in $F_1$, accompanied by a larger fall in $F_2$ and falls in both supplies.

For the second anomaly, suppose that $F_1$ rises by one unit while $F_2$, $Z$, and all signal errors stay fixed.

Let $e_k$ denote the $k$th unit vector.

Because supplies are fixed, the representative investor's demand $\bar \rho \, \Omega^{-1}(\tilde E F - RP)$ must stay equal to $Z$, so its forecast must move with the price: $\Delta \tilde E F = R \Delta P = R A_1 e_1$.

In the example every investor has $S_a^{-1} = I = Q/\bar \rho$, so the representative investor's forecast equals the average of investors' forecasts.

Admati (p. 646, n. 19) reports this change for the average investor.[^fn19]

When $F_1$ rises alone, both prices fall, and the average investor concludes that both payoffs fell.

```{code-cell} ipython3
for k in range(2):
    e_k = np.eye(2)[k]
    ΔE = B1_ex @ e_k + B2_ex @ A1_ex @ e_k         # signal and prices both move
    print(f"unit rise in F_{k+1}: change in the average forecast = {ΔE},"
          f"  R A1 e_{k+1} = {ex.R * A1_ex @ e_k}")
```

The argument shows what market clearing requires once both prices fall, not why $P_1$ falls; Admati (p. 646) writes that a complete explanation "must employ specifically the fact that (payoffs and) supplies are positively correlated."

The Giffen good comes from the information effect.

A higher $P_2$ with $P_1$ fixed raises forecasts of both payoffs, because $(B_{2a})_{12}$ and $(B_{2a})_{22}$ are positive, and the information effect on asset 2 outweighs the substitution effect.

An uninformed investor has the same anomalies.

```{code-cell} ipython3
_, _, B2_u, _ = beliefs(ex, np.zeros((2, 2)))
_, _, G2_u = demand_coefficients(ex, np.zeros((2, 2)), ρ_a=1.0)
print("uninformed investor: B2 =\n", B2_u, "\nG2 = K =\n", G2_u)
```

Its forecasts of both payoffs fall when $P_1$ rises, and $K_{22} < 0$, so asset 2 is a Giffen good for it too.

With identically distributed signals and two assets, asset 2 is a Giffen good if and only if the price of asset 1 rises with its own supply.

With identically distributed signals, {eq}`nre-G` gives $G_{2a} = (\rho_a/\bar \rho) A_2^{-1}$.

The determinant of $A_2$ is positive, because $\det M > 0$ and $\det H = \det(I + \bar \rho \, U^{-1/2} Q U^{-1/2}) > 0$.

With two assets, $(A_2^{-1})_{22} = (A_2)_{11}/\det A_2$, so $(G_{2a})_{22}$ and $(A_2)_{11}$ have the same sign.

The price of asset 1 then also falls with its own payoff, because $A_1 = A_2$ in the example.

### Simple and multiple regressions in simulated data

In {numref}`fig-nre-scatter`, simulated draws of $P_1$ and $F_1$ are positively correlated, as Proposition 4.1 requires, and strongly so, while the multiple regression coefficient $(A_1)_{11}$ is negative.[^corrslope]

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Payoffs and prices of asset 1
    name: fig-nre-scatter
---
rng = np.random.default_rng(42)
draws = 3000
F_sim = rng.multivariate_normal(ex.F_bar, ex.V, size=draws)
Z_sim = rng.multivariate_normal(ex.Z_bar, ex.U, size=draws)
P_sim = A0_ex + F_sim @ A1_ex.T - Z_sim @ A2_ex.T

simple_slope = (A1_ex @ ex.V)[0, 0] / ex.V[0, 0]
grid = np.linspace(-3, 3, 2)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(F_sim[:, 0], P_sim[:, 0], s=3, alpha=0.3)
ax.plot(grid, simple_slope * grid, 'k', lw=2,
        label=f'simple regression of $P_1$ on $F_1$, slope {simple_slope:.2f}')
ax.plot(grid, A1_ex[0, 0] * grid, 'r--', lw=2,
        label=f'multiple regression coefficient $(A_1)_{{11}} = {A1_ex[0, 0]:.2f}$')
ax.set_xlabel('$F_1$')
ax.set_ylabel('$P_1$')
ax.legend()
plt.show()

print(f"sample correlation of P_1 and F_1: {np.corrcoef(F_sim[:, 0], P_sim[:, 0])[0, 1]:.3f}")
print(f"standard deviation of P_1: {P_sim[:, 0].std():.3f}")
```

### Varying the correlation of supplies

We hold $V$ and the variances of supplies at their values in the example and vary the correlation of supplies.

{numref}`fig-nre-correlation` plots three coefficients for an investor with $S_a = I$ and $\rho_a = 1$, where $D_{a2}$ is the investor's demand for asset 2, and the dashed line marks the example's correlation $3/\sqrt{10}$.

```{code-cell} ipython3
---
mystnb:
  figure:
    caption: Anomalies and the correlation of supplies
    name: fig-nre-correlation
---
def supply_matrix(r, u1=5.0, u2=2.0):
    c = r * np.sqrt(u1 * u2)
    return np.array([[u1, c], [c, u2]])

r_grid = np.linspace(-0.95, 0.999, 400)
a11, b11, dD2_dP2 = [], [], []
for r in r_grid:
    e_r = ex._replace(U=supply_matrix(r))
    _, A1_r, _ = equilibrium(e_r)
    _, _, B2_r, _ = beliefs(e_r, S_inv_ex)
    _, _, G2_r = demand_coefficients(e_r, S_inv_ex, ρ_a=1.0)
    a11.append(A1_r[0, 0])
    b11.append(B2_r[0, 0])
    dD2_dP2.append(-G2_r[1, 1])
a11, b11, dD2_dP2 = map(np.array, (a11, b11, dD2_dP2))

r_ex = ex.U[0, 1] / np.sqrt(ex.U[0, 0] * ex.U[1, 1])
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
series = [(a11, r'$\partial P_1 / \partial F_1 = (A_1)_{11}$'),
          (b11, r'$\partial E_a F_1 / \partial P_1 = (B_{2a})_{11}$'),
          (dD2_dP2, r'$\partial D_{a2} / \partial P_2 = -(G_{2a})_{22}$')]
for ax, (y, label) in zip(axes, series):
    ax.plot(r_grid, y, lw=2)
    ax.axhline(0, color='k', lw=0.8)
    ax.axvline(r_ex, color='gray', ls='--', lw=1)
    ax.set_ylabel(label)
    ax.set_xlabel('correlation of supplies')
plt.tight_layout()
plt.show()
```

```{code-cell} ipython3
for name, y in [("(A1)_11", a11), ("(B2a)_11", b11), ("-(G2a)_22", dD2_dP2)]:
    i = np.flatnonzero(np.diff(np.sign(y)))
    # interpolate linearly between the grid points that bracket each sign change
    roots = r_grid[i] - y[i] * (r_grid[i + 1] - r_grid[i]) / (y[i + 1] - y[i])
    print(f"{name} changes sign at correlations of about {roots.round(3)}")
```

In {numref}`fig-nre-correlation`, where $Q = I$, the forecast coefficient $(B_{2a})_{11}$ is negative for correlations of supplies between about $0.13$ and $0.996$, while $(A_1)_{11}$ and $\partial D_{a2}/\partial P_2$ change sign together at about $0.89$, as the argument about the Giffen good in {ref}`Admati's example <nre_example>` implies.

{ref}`nre_ex2` shows that with diagonal $U$ and $Q$ the price and demand anomalies cannot occur, and finds the forecast anomaly with independent supplies.

With independent supplies, correlated signal errors can produce all three anomalies.[^anomalies]

(nre_known)=
## Known supplies

{cite:t}`grossman1976` shows that when all supplies are known constants, the only linear equilibrium of an economy with finitely many traders has prices that are sufficient statistics for all private information.

Admati (p. 648) asks how much noise is needed to avoid that outcome with many assets:

> That is, how much "noise" is necessary in order to resolve the difficulties associated with fully revealing equilibria in the context of the multi-asset model?

Her known-supply example has two assets with

$$
Q = \begin{bmatrix} 3 & 1 \\ 1 & 3 \end{bmatrix}, \qquad
V = \begin{bmatrix} 3 & 4 \\ 4 & 9 \end{bmatrix},
$$

$\operatorname{Var}(Z_2) = 3$, and a known supply $Z_1 = \bar Z_1$.

We set $\bar \rho = R = 1$, the values that reproduce her price coefficients, and take $\bar F = (1, 2)'$ and $\bar Z = (0.7, 0.4)'$.[^nomeans]

The covariance matrix $U$ is singular, so {prf:ref}`Theorem 3.1 <nre-theorem>` does not apply directly.

Admati treats the economy as the limit of economies with $U = \operatorname{diag}(u_1, 3)$ as $u_1 \to 0$.

```{code-cell} ipython3
known = Economy(V=np.array([[3.0, 4.0], [4.0, 9.0]]),
                U=np.diag([1e-10, 3.0]),
                Q=np.array([[3.0, 1.0], [1.0, 3.0]]), ρ_bar=1.0, R=1.0,
                F_bar=np.array([1.0, 2.0]), Z_bar=np.array([0.7, 0.4]))

for u1 in [1e-2, 1e-10]:
    _, A1_u, A2_u = equilibrium(known._replace(U=np.diag([u1, 3.0])))
    print(f"u1 = {u1:.0e}:\nA1 =\n{A1_u}\nA2 =\n{A2_u}\n")
```

The limits agree with Admati's (p. 648),

$$
A_1 = \begin{bmatrix} .96 & .023 \\ .112 & .93 \end{bmatrix}, \qquad
A_2 = \begin{bmatrix} .36 & -.11 \\ -.07 & .33 \end{bmatrix},
$$

and both prices depend on $Z_2$.

Admati (p. 648) also reports the beliefs and demand coefficients of one investor, an investor with $S_a = Q$ and $\rho_a = 1$; our $G_{1a}$ and $G_{2a}$ agree with hers, and our $B_{1a}$, $B_{2a}$, and $V_a$ do not.[^section5]

```{code-cell} ipython3
_, B1_k, B2_k, Va_k = beliefs(known, inv(known.Q))
_, G1_k, G2_k = demand_coefficients(known, inv(known.Q), ρ_a=1.0)
print("B1 =\n", B1_k, "\nB2 =\n", B2_k, "\nVa =\n", Va_k)
print("G1 =\n", G1_k, "\nG2 =\n", G2_k)
```

Prices reveal $QF - Z$, and with $Z_1$ known, investors learn the first element of $QF - Z$, $3 F_1 + F_2 - \bar Z_1$, from prices.

Investors can learn $3 F_1 + F_2$ only from a combination $c'P$ of prices that does not move with the unknown supply $Z_2$, so $c' A_2 e_2 = 0$; we compute $c$ from that condition.

```{code-cell} ipython3
A0_k, A1_k, A2_k = equilibrium(known)
c = np.array([A2_k[1, 1], -A2_k[0, 1]])     # orthogonal to A2 e_2
c = c / c[1]
print("portfolio c =", c)
print("c'A1 =", c @ A1_k, "  c'A2 =", c @ A2_k)
print(f"c'A0 - Z̄_1 = {c @ A0_k - known.Z_bar[0]:.1e}")
```

The combination is $c = (3, 1)$, the first row of $Q$, and it has $c' A_1 = c'$, $c' A_2 = e_1'$, and $c' A_0 = \bar Z_1$, so $c'P = c'F + \bar Z_1 - Z_1 = c'F$.

The price of the portfolio $c$ therefore reveals its payoff, and the portfolio is priced as a riskless asset.[^revealed]

Because the revealed portfolio is riskless, investors are indifferent between it and the riskless asset, and demands are correspondences.

Admati (p. 649) attributes this to the assumption that the market as a whole knows $F$; with finitely many investors, or with a common error in private signals, no portfolio would become a perfect substitute for the riskless asset.

Neither payoff is revealed, and investors generally use all of their private information; {ref}`nre_ex3` gives an exception.

Admati (p. 649) draws the conclusion for the Grossman–Stiglitz paradox:

> In particular, since neither individual payoffs [sic] is revealed here, all the private information is useful. Agents are thus willing to purchase costly information in this equilibrium, and the Grossman-Stiglitz paradox is resolved.

{ref}`A section of the previous lecture <gs-nonexistence>` shows how the paradox arises with one asset: without noise in supply, if information is costly but cheap enough that a trader would buy it when nobody else does, no equilibrium exists in which traders choose whether to buy information; if information is dearer, nobody buys it and the price reveals nothing.

Admati takes each investor's information as given and does not model its purchase, so her claim is that private information keeps positive value in this equilibrium, not that an equilibrium of the market for information exists.

Grossman and Stiglitz also argue, in {ref}`another section of that lecture <gs-more-securities>`, that adding securities can make prices fully revealing and destroy equilibrium.

In the known-supply example two payoffs and one noisy supply leave one portfolio revealed and neither payoff.

Admati (p. 650) states the lesson:

> Our discussion in this section indicates that, in economies with many risky assets, very little might be needed in order to resolve the difficulties associated with fully revealing equilibria. Uncertainty concerning trade in just a few securities (or portfolios) should suffice, at least if prediction errors are correlated across assets.

{ref}`nre_ex3` shows why the correlation of prediction errors across assets matters.

## Information about portfolios

Admati's Section 6 lets private signals concern linear combinations of payoffs,

$$
Y_a = C F + \varepsilon_a, \qquad \varepsilon_a \sim {\mathcal N}(0, S_a),
$$

where $C$ is a $k \times n$ matrix of any rank.

Now $S_a$ and $Q = \int_0^1 \rho_a S_a^{-1} \, da$ are $k \times k$ matrices.

The argument of {prf:ref}`Theorem 3.1 <nre-theorem>` goes through with $C' S_a^{-1} C$ in place of $S_a^{-1}$ and $C' Q C$ in place of $Q$, and the price function satisfies $A_2^{-1} A_1 = C' Q C$ (p. 650).[^section6]

Her Proposition 6.2 shows that economies whose matrices $C$ span the same space have equilibria that cannot be told apart: prices coincide, and for suitably chosen errors each investor's conditional distribution of payoffs given its signal and prices, and of its demand and wealth given payoffs and prices, coincide.

When $C$ has rank $n$, the economy cannot be distinguished from one in which $C = I$.

Admati (p. 652) uses the extension to model two abilities of portfolio managers: market timing, "the ability to predict returns on the market as a whole," and selectivity, "the ability to pick specific assets."

She interprets timing as information about the market portfolio and selectivity as information about "the residuals from a regression of asset returns on those of the market portfolio" (p. 652).

She also describes an economy with a factor structure in payoffs in which investors receive signals about the factor and about each asset, and she reports that it "does not seem to admit a closed form solution, since it involves a system of cubic equations" (p. 653).

## From one period to many

Admati's economy has one round of trade, and its fixed-point problem reduces to equations that are linear in $A_2^{-1}$ and $A_2^{-1} A_0$ because market clearing makes prices reveal $QF - Z$ for any beliefs.

It shares a feature with the economies of {doc}`knowing_forecasts_of_others` and {doc}`algebraic_equilibria`: agents with private information extract information from an endogenous variable that aggregates the information of others.

In {doc}`knowing_forecasts_of_others`, the price in one industry reveals what firms in the other industry know, so firms in effect pool their information.

The next two lectures study economies in which agents forecast the forecasts of others.

{doc}`single_judge` studies beauty contests with exogenous signals, in which an agent's equilibrium strategy equals the rule that a single agent would use to forecast the fundamental if the precision of idiosyncratic noise in its signals were multiplied by $1 - \alpha$, where $\alpha$ measures strategic complementarity.

The representative investor of this lecture likewise applies one precision, $Q/\bar \rho$, to the average signal.

In {doc}`algebraic_equilibria`, agents see noisy signals of an aggregate action, and the information in those signals depends on the equilibrium law of motion, so no reduction like Admati's occurs.

One application there is a dynamic asset-pricing model in which traders see a private signal and the price, and an i.i.d. noise-trader shock, like the random supplies here, keeps the price from revealing the fundamental.

Admati ends her paper by pointing toward such economies (p. 655):

> An important direction for future research concerns extending the model to a multiperiod setting. Intertemporal models with heterogenous beliefs and rational expectations are quite complex, but their analysis is important for both theoretical and empirical research, since they will enable us to understand better the time series properties of observable variables.

{cite:t}`AllenMorrisShin2006` study dynamic noisy rational expectations economies with short-lived traders, in which prices depend on average expectations of future average expectations.

## Exercises

```{exercise}
:label: nre_ex1

Investors believe that prices follow $P = A_0^p + A_1^p F - A_2^p Z$, as in {ref}`the section on the price as a signal <nre_price_signal>`, and use these perceived coefficients to interpret prices.

This exercise extends {ref}`gs_ex1` of {doc}`grossman_stiglitz` to many assets and to investors that all use prices.

1. Use {eq}`nre-clearing` to write the map $T$ from perceived coefficients $(A_0^p, A_1^p, A_2^p)$ to actual coefficients $(A_0, A_1, A_2)$.
   Check it against a brute-force computation in {ref}`the economy with three types of investors <nre_check>` used to check the formulas: for arbitrary perceived coefficients, compute each type's regression of $F$ on $(Y_a, P)$ under the perceived price function, aggregate demands, and solve the market-clearing condition for the actual price function.
1. For {ref}`Admati's example <nre_example>`, with $\bar F$ and $\bar Z$ given nonzero values so that $A_0 \neq 0$, compute the Jacobian of $T$ at the equilibrium by finite differences, compare its eigenvalues with those of $-\bar \rho \, Q U^{-1}$, and explain their multiplicities.
1. Write $\mathcal A_k$ for the triple of coefficients at step $k$.
   Show that iterating $\mathcal A_{k+1} = T(\mathcal A_k)$ from a point near the equilibrium diverges, and that the relaxation algorithm $\mathcal A_{k+1} = \mathcal A_k + \lambda (T(\mathcal A_k) - \mathcal A_k)$ of {doc}`intermediate:bounded_rationality` converges for small $\lambda$.
   Find the bound on $\lambda$ below which it converges.
1. Is the equilibrium E-stable, as {doc}`intermediate:bounded_rationality` defines the term?
   Explain the divergence of simple iteration in terms of the information effect.
```

```{solution-start} nre_ex1
:class: dropdown
```

Writing $\Theta^p = (A_2^p)^{-1} A_1^p$, {eq}`nre-clearing` gives

$$
A_2 = \left[ R M(\Theta^p) - \bar \rho \, \Theta^{p\prime} U^{-1} (A_2^p)^{-1} \right]^{-1}, \qquad A_1 = A_2 Q, \qquad
A_0 = A_2 \left[ \bar \rho V^{-1} \bar F + \bar \rho \, \Theta^{p\prime} U^{-1} (\bar Z - (A_2^p)^{-1} A_0^p) \right] .
$$

The brute-force version uses `regression_on_signals` with the perceived coefficients.

Aggregate demand is $c_0 + C_F F - C_P P$, where $c_0$, $C_F$, and $C_P$ average $\rho_a V_a^{-1} B_{0a}$, $\rho_a V_a^{-1} B_{1a}$, and $\rho_a V_a^{-1}(R I - B_{2a})$ across types, so market clearing gives $A_2 = C_P^{-1}$, $A_1 = C_P^{-1} C_F$, and $A_0 = C_P^{-1} c_0$.

```{code-cell} ipython3
def T_map(economy, A0p, A1p, A2p):
    "Actual price coefficients generated by perceived coefficients."
    V, U, Q, ρ_bar, R = economy.V, economy.U, economy.Q, economy.ρ_bar, economy.R
    F_bar, Z_bar = economy.F_bar, economy.Z_bar
    Θ = solve(A2p, A1p)
    M_p = ρ_bar * inv(V) + Q + ρ_bar * Θ.T @ inv(U) @ Θ
    A2 = inv(R * M_p - ρ_bar * Θ.T @ inv(U) @ inv(A2p))
    A1 = A2 @ Q
    A0 = A2 @ (ρ_bar * inv(V) @ F_bar
               + ρ_bar * Θ.T @ inv(U) @ (Z_bar - solve(A2p, A0p)))
    return A0, A1, A2


def T_brute(economy, types, A0p, A1p, A2p):
    "Actual price coefficients computed from regressions under perceived coefficients."
    n = len(economy.V)
    c0, C_F, C_P = np.zeros(n), np.zeros((n, n)), np.zeros((n, n))
    for w, ρ_a, S_inv in types:
        B0, B1, B2, Va = regression_on_signals(economy, S_inv, A0p, A1p, A2p)
        L = ρ_a * inv(Va)
        c0 += w * L @ B0
        C_F += w * L @ B1
        C_P += w * L @ (economy.R * np.eye(n) - B2)
    A2 = inv(C_P)
    return A2 @ c0, A2 @ C_F, A2


rng = np.random.default_rng(5)
perceived = (rng.normal(size=n), rng.normal(size=(n, n)),
             np.eye(n) + 0.3 * rng.normal(size=(n, n)))
from_formula = T_map(econ, *perceived)
from_regressions = T_brute(econ, types, *perceived)
gap = max(np.max(np.abs(a - b)) for a, b in zip(from_formula, from_regressions))
print(f"max |T from formula - T from regressions|: {gap:.1e}")
ratio_gap = np.max(np.abs(solve(from_regressions[2], from_regressions[1]) - econ.Q))
print(f"max |A2^{{-1}} A1 - Q| from regressions: {ratio_gap:.1e}")
```

The two computations agree, and the actual coefficients satisfy $A_2^{-1} A_1 = Q$ although the perceived coefficients are arbitrary.

For the rest of the exercise we give $\bar F$ and $\bar Z$ nonzero values in Admati's example, so that $A_0 \neq 0$ and the derivatives of $A_0$ with respect to $A_1^p$ and $A_2^p$ are not zero.

```{code-cell} ipython3
def to_vector(A0, A1, A2):
    return np.concatenate([A0, A1.ravel(), A2.ravel()])


def from_vector(x, n):
    return x[:n], x[n:n + n * n].reshape(n, n), x[n + n * n:].reshape(n, n)


ex_1 = ex._replace(F_bar=np.array([1.0, 2.0]), Z_bar=np.array([0.5, 1.0]))
x_star = to_vector(*equilibrium(ex_1))
def T_vec(x):
    return to_vector(*T_map(ex_1, *from_vector(x, 2)))


print(f"fixed point check: {np.max(np.abs(T_vec(x_star) - x_star)):.1e}")

h = 1e-7
J = np.column_stack([(T_vec(x_star + h * e) - T_vec(x_star)) / h
                     for e in np.eye(len(x_star))])
print("eigenvalues of J:", np.round(np.sort(np.linalg.eigvals(J).real), 3) + 0.0)
print("eigenvalues of -ρ̄ Q U^{-1}:",
      np.sort(np.linalg.eigvals(-ex_1.ρ_bar * ex_1.Q @ inv(ex_1.U)).real))
```

The Jacobian has four zero eigenvalues, and each eigenvalue of $-\bar \rho \, Q U^{-1}$ appears three times.

To explain the multiplicities, change coordinates from $(A_0, A_1, A_2)$ to $(A_2^{-1} A_0, \Theta, A_2^{-1})$; the change is smooth and invertible near the fixed point, so it does not change the eigenvalues of the Jacobian.

In these coordinates, $T$ sends $\Theta$ to $Q$ whatever its argument, which gives $n^2$ zero eigenvalues.

The $\Theta$-rows of the Jacobian are zero, so the Jacobian is block triangular, and its other eigenvalues are those of the derivatives of the other two coordinates with respect to themselves at $\Theta^p = Q$.

By {eq}`nre-clearing`, the other coordinates obey

$$
A_2^{-1} = R M(\Theta^p) - \bar \rho \, \Theta^{p\prime} U^{-1} (A_2^p)^{-1}, \qquad
A_2^{-1} A_0 = \bar \rho V^{-1} \bar F + \bar \rho \, \Theta^{p\prime} U^{-1} \left( \bar Z - (A_2^p)^{-1} A_0^p \right) .
$$

At $\Theta^p = Q$, both are linear recursions with multiplier $-\bar \rho \, Q U^{-1}$, which acts on each of the $n$ columns of $A_2^{-1}$ and on the vector $A_2^{-1} A_0$.

Each eigenvalue of $-\bar \rho \, Q U^{-1}$ therefore appears $n + 1$ times, and zero appears $n^2$ times.

With $n = 1$ the zero eigenvalue appears once and $-\bar \rho q/u$ twice, as in {ref}`gs_ex1`.

In the economy of {ref}`gs_ex1` the corresponding coordinates are $(\beta_0/\beta_x, 1/\beta_x, \beta_\theta/\beta_x)$, and in them the map of that exercise is exactly linear once the ratio $r = \beta_x/\beta_\theta$ is correct.

That exercise works in the coordinates $(\beta_0, \beta_\theta, r)$ instead.

After one application of $T$, $\Theta = Q$, and the recursion for $A_2^{-1}$ is

$$
A_{2, k+1}^{-1} = R M - \bar \rho \, Q U^{-1} A_{2, k}^{-1} .
$$

In the example, $\bar \rho \, Q U^{-1} = U^{-1}$ has an eigenvalue of about $6.85$, so simple iteration diverges.

The relaxation algorithm has multipliers $1 + \lambda(\mu - 1)$ for each eigenvalue $\mu$ of the Jacobian, so it converges when $\lambda < 2/(1 + 6.85) \approx 0.255$.


```{code-cell} ipython3
def iterate(λ, steps=200, size=1e-3, seed=0):
    "Steps taken and last two distances from equilibrium; stops if A2 is singular."
    rng = np.random.default_rng(seed)
    x = x_star + size * rng.normal(size=len(x_star))
    distances = [np.max(np.abs(x - x_star))]
    for step in range(steps):
        if np.linalg.cond(from_vector(x, 2)[2]) > 1e8:      # stop if A2 is numerically singular
            return step, distances[-2], distances[-1]
        x = x + λ * (T_vec(x) - x)
        distances.append(np.max(np.abs(x - x_star)))
    return steps, distances[-2], distances[-1]

μ_max = np.max(np.linalg.eigvals(ex_1.ρ_bar * ex_1.Q @ inv(ex_1.U)).real)
print(f"bound on λ: {2 / (1 + μ_max):.4f}")
for λ in [1.0, 0.3, 0.25, 0.2, 0.1]:
    k, d_prev, d_last = iterate(λ)
    note = "" if k == 200 else ",  stopped: A2 numerically singular"
    print(f"λ = {λ}:  distances from equilibrium after {k - 1} and {k} steps = "
          f"{d_prev:.2e}, {d_last:.2e}{note}")
```

With $\lambda = 1$, $A_2^{-1}$ grows without bound, so $A_2$ approaches a singular matrix and the perceived price function leaves the class {eq}`nre-price`.

With $\lambda = 0.3$, the distance from the equilibrium alternates between two values, so the iterates settle into a two-cycle around the equilibrium.

With $\lambda \leq 0.25$ the iterates converge.

The eigenvalues of the Jacobian are zero and those of $-\bar \rho \, Q U^{-1}$, which are real and nonpositive by the argument in {ref}`the section on the fixed point <nre_fixed_point>`, so the equilibrium is E-stable for every parameter value.

Simple iteration fails because of the information effect, as in {ref}`gs_ex1` of {doc}`grossman_stiglitz`.

Aggregate demand falls with prices at the rate $A_2^{-1}$.

When investors believe that aggregate demand responds strongly to prices, they read a price increase as a large increase in $QF - Z$, revise their forecasts up by a lot, and reduce their demand by only a little.

Actual aggregate demand then responds weakly to prices; if investors believe that it responds weakly, the reverse happens.

Beliefs overshoot, as in the cobweb of {doc}`intermediate:bounded_rationality`, and the overshooting is strongest when $\bar \rho \, Q U^{-1}$ is large, which happens when risk-tolerant investors have precise private information and supplies vary little.

By the equation for $A_2^{-1}$ in {ref}`the section on the fixed point <nre_fixed_point>`, the multiplier $-\bar \rho \, Q U^{-1}$ is minus the aggregate information effect $\bar \rho \, Q U^{-1} A_2^{-1}$ per unit of the slope $A_2^{-1}$ of aggregate demand.

With one asset, $\bar \rho q/u > 1$ when the information effect exceeds half the substitution effect, which can happen although the information effect is smaller than the substitution effect, as Admati observes in the passage quoted in {ref}`the section on one risky asset <nre_one_asset>`.

{ref}`gs_ex1` finds the one-asset counterpart of this multiplier in the economy of {doc}`grossman_stiglitz`.

For the rest of this solution we use that lecture's notation: $a$ is the coefficient of absolute risk aversion, $\lambda$ is the fraction of informed traders rather than a relaxation parameter, and $\sigma_x^2$ is the variance of supply.

As in {ref}`the last section of that lecture <gs-one-to-many>`, every informed trader sees the payoff plus the same error, whose variance that lecture calls $S$.

The counterpart of this lecture's $q$ is $q = \lambda/(aS)$, because a fraction $\lambda$ of traders, each with risk tolerance $1/a$, sees a signal with error variance $S$.

In that notation the multiplier of {ref}`gs_ex1` is

$$
\mu = -\frac{1 - \lambda}{a} \, \frac{q}{\sigma_x^2 + q^2 S} ,
$$

which is $-\bar \rho q/u$ with two changes.

The price tells an informed trader nothing beyond its signal, so only uninformed traders use the price, and their aggregate risk tolerance $(1 - \lambda)/a$ replaces $\bar \rho$.

The informed traders' common error does not average out, so it adds $q^2 S$ to the variance $\sigma_x^2$ of supply, and the sum replaces $u$.

{ref}`gs_ex1` describes how $|\mu|$ varies with $\lambda$ in that economy.

```{solution-end}
```

```{exercise}
:label: nre_ex2

Suppose that both $U$ and $Q$ are diagonal.

1. Admati (p. 646) states that $A_1$ and $A_2$ are then positive definite and therefore have no negative diagonal elements.
   Prove that their diagonal elements are positive.
1. Find an example with diagonal $U$ and $Q$ in which $x' A_2 x < 0$ for some $x$, so that $A_2$ is not positive definite in that sense.
   Try strongly correlated payoffs and very different ratios $q_k/u_k$ across assets.
1. Show that with diagonal $U$ and $Q$ no investor, informed or uninformed, has a Giffen good.
1. Admati (p. 645) states that a higher price can lower the forecast of an asset's own payoff even when supplies are independent.
   Take $V$ from Admati's example, $S_a = I$, $\bar \rho = R = 1$, and $U = \operatorname{diag}(26, 1)$.
   Compute $(B_{2a})_{11}$.
```

```{solution-start} nre_ex2
:class: dropdown
```

With diagonal $U$ and $Q$, $H = I + \bar \rho \, Q U^{-1}$ is diagonal with positive elements $h_k = 1 + \bar \rho \, q_k/u_k$, where $q_k$ and $u_k$ are the diagonal elements of $Q$ and $U$.

The diagonal elements of the positive definite matrix $M^{-1}$ are positive, and $A_2 = R^{-1} M^{-1} H$, so $(A_2)_{kk} = R^{-1} (M^{-1})_{kk} h_k > 0$.

Then $(A_1)_{kk} = (A_2)_{kk} q_k > 0$, because $A_1 = A_2 Q$ and $Q$ is diagonal.

The product of a positive definite matrix and a positive diagonal matrix need not be positive definite in the sense $x'A x > 0$, however.

```{code-cell} ipython3
diag_ex = Economy(V=np.array([[1.0, 1.9], [1.9, 4.0]]),
                  U=np.diag([0.01, 10.0]), Q=np.diag([1.0, 0.1]),
                  ρ_bar=1.0, R=1.0, F_bar=np.zeros(2), Z_bar=np.zeros(2))
_, A1_2, A2_2 = equilibrium(diag_ex)

eigvals, eigvecs = np.linalg.eigh((A2_2 + A2_2.T) / 2)
x = eigvecs[:, 0]
print("A2 =\n", A2_2)
print("diagonal of A2:", np.diag(A2_2), "  diagonal of A1:", np.diag(A1_2))
print("x =", x, f"  x'A2 x = {x @ A2_2 @ x:.3f}")
print("eigenvalues of A2:", np.linalg.eigvals(A2_2))
```

The diagonal elements of $A_2$ are positive, but its symmetric part has a negative eigenvalue.

Admati's conclusion about diagonal elements holds; her description of $A_1$ and $A_2$ as positive definite holds in the weaker sense that each is the product of a positive definite matrix and a positive diagonal matrix, so that its eigenvalues are positive.

For the Giffen question, $G_{2a} = \rho_a (K + R S_a^{-1})$ with $K = R H^{-1} V^{-1}$.

Then $K_{kk} = R (V^{-1})_{kk}/h_k > 0$, and $(S_a^{-1})_{kk} \geq 0$, so $(G_{2a})_{kk} > 0$ for every investor.

```{code-cell} ipython3
ind = ex._replace(U=np.diag([26.0, 1.0]))
_, A1_ind, _ = equilibrium(ind)
_, _, B2_ind, _ = beliefs(ind, np.eye(2))
print("B2 =\n", B2_ind)
print("diagonal of A1:", np.diag(A1_ind))
```

The coefficient $(B_{2a})_{11}$ is negative although supplies are independent, while the diagonal elements of $A_1$ are positive.

Admati (p. 645) gives the reason: "If supplies have different variances, and the ratio of the variances (across assets) is reversed for payoffs and supplies, then the argument above still goes through."

Here $F_2$ has the larger payoff variance and $Z_1$ has the larger supply variance.

```{solution-end}
```

```{exercise}
:label: nre_ex3

Return to the economy of {ref}`the section on known supplies <nre_known>`, in which $Z_1$ is known.

1. Admati (p. 649, n. 24) states that an investor with $S_a = Q^{-1}$ does not use the first coordinate of its signal.
   Verify this, and verify that an investor with $S_a = Q$ uses both coordinates.
1. Admati (p. 650, n. 26) states that if every $S_a$ is diagonal and the supply of the first asset is known, the price of the first asset reveals its payoff and every investor ignores the first coordinate of its signal.
   Verify this for an economy with $V = \begin{bmatrix} 1 & 0.6 \\ 0.6 & 2 \end{bmatrix}$, identical investors with $\rho_a = 1$ and $S_a = \operatorname{diag}(0.5, 2)$, and $\operatorname{Var}(Z_2) = 1.5$.
1. Explain why prices reveal $F_1$ whenever $Z_1$ is known and every $S_a$ is diagonal, and why in the known-supply example some investors' signal errors must therefore be correlated across assets.
```

```{solution-start} nre_ex3
:class: dropdown
```

The first column of $B_{1a} = V_a S_a^{-1}$ gives the weight of $Y_{a1}$ in the forecasts of both payoffs.

```{code-cell} ipython3
for name, S_k in [("S_a = Q^{-1}", inv(known.Q)), ("S_a = Q", known.Q)]:
    _, B1_s, _, _ = beliefs(known, inv(S_k))
    print(f"{name}: B1 =\n", np.round(B1_s, 3) + 0.0)
```

An investor with $S_a = Q^{-1}$ puts zero weight on $Y_{a1}$, and an investor with $S_a = Q$ puts nonzero weight on both coordinates.

Admati (p. 649, n. 24) calls the first case "nongeneric."

For the second part, with identical investors, $Q = \bar \rho S^{-1}$ is diagonal.

```{code-cell} ipython3
S_inv_d = inv(np.diag([0.5, 2.0]))
diag_known = Economy(V=np.array([[1.0, 0.6], [0.6, 2.0]]),
                     U=np.diag([1e-10, 1.5]),
                     Q=S_inv_d,                  # identical investors with ρ_a = 1
                     ρ_bar=1.0, R=1.0, F_bar=np.zeros(2), Z_bar=np.zeros(2))
_, A1_d, A2_d = equilibrium(diag_known)
_, B1_d, _, _ = beliefs(diag_known, S_inv_d)
print("A1 =\n", A1_d, "\nA2 =\n", A2_d, "\nB1 =\n", B1_d)
```

The first row of $A_2$ loads only on $Z_1$, which is known, and the first row of $A_1$ loads only on $F_1$, so $P_1$ reveals $F_1$.

The first column of $B_{1a}$ is zero.

Prices reveal $QF - Z$, and with $Z_1$ known the first element of this vector, $q_1 F_1 - \bar Z_1$, is known.

When $Q$ is diagonal, the known element $q_1 F_1 - \bar Z_1$ reveals $F_1$.

If $U$ is also diagonal, then as the variance of $Z_1$ goes to zero the first row of $A_2$ tends to $e_1'/(R q_1)$ and the first row of $A_1$ to $e_1'/R$, so $P_1$ alone reveals $F_1$, as in the second part.

Once $F_1$ is known, $Y_{a1} - F_1 = \varepsilon_{a1}$, and with diagonal $S_a$ the error $\varepsilon_{a1}$ is independent of $\varepsilon_{a2}$, so it says nothing about $F_2$, and the investor ignores $Y_{a1}$.

In the known-supply example $Q$ is not diagonal, and the known element of $QF - Z$, $3 F_1 + F_2 - \bar Z_1$, reveals the portfolio $(3, 1)$ but neither payoff by itself.

If every $S_a$ were diagonal, $Q = \int_0^1 \rho_a S_a^{-1} \, da$ would be diagonal, and by the argument above prices would reveal $F_1$.

Because $Q$ is not diagonal in the known-supply example, some investors' signal errors are correlated across assets.

Correlated errors also make the first coordinate of a signal informative about the second payoff even if the first payoff were known, as Admati (p. 649) explains: "if the errors $\varepsilon_a$ affecting a signal are correlated across assets ($S_a$ is not diagonal), then $Y_1$ is generally informative about $F_2$ even if $F_1$ is perfectly known."

```{solution-end}
```

[^printed]: For general $\bar \rho$ and $R$, the first expression for $B_{2a}$ in Admati's (24) has an extra factor $R$, while her second expression is correct.
    Her (25) for $B_{0a}$, (29) for $K$, and (30) for $G_{0a}$ hold only when $\bar \rho = 1$; her (29) writes $K = A_2^{-1} - R \bar \rho Q$, and the general formula is $K = (A_2^{-1} - RQ)/\bar \rho$.
    With identically distributed signals she writes $G_{2a} = \rho_a A_2^{-1}$, which holds only when $\bar \rho = 1$.
    The second expression for $B_{1a}$ in her (23), $(S_a(V^{-1} + Q U^{-1}) + I)^{-1}$, has $Q U^{-1}$ in place of $Q U^{-1} Q$; the two coincide in her example because $Q = I$.

[^uninformed]: Admati (p. 640) prints this demand as $\rho_a (G_0 + K P)$.

[^omega]: Admati (p. 641) writes this precision matrix as $\bar \rho Q$; her formula for $\Omega$ requires $Q/\bar \rho$.

[^prop41]: Admati's expression (p. 642) for $A_1 V$ has $I$ in place of $V^{-1}$ and no factor $1/R$.

[^fn19]: She prints $(-0.2, -.45)$ for a rise in $F_1$, with $-0.2$ a misprint for $-.02$, and $(.196, 1.09)$ for a rise in $F_2$, which is what her rounded $B_{1a}$, $B_{2a}$, and $A_1$ give.
    The exact changes are the columns of $R A_1$, $(-0.022, -0.453)$ and $(0.194, 1.079)$.

[^revealed]: Admati (p. 649) identifies the revealed portfolio as $(-1, 3)$.
    That vector is the direction $A_2 e_2$ in which $Z_2$ moves prices; the portfolio whose price does not move with $Z_2$ is orthogonal to it.
    With a general $R$, the same argument gives $c'P = c'F/R$.

[^section5]: Admati's printed $G_{1a}$ equals $Q^{-1}$, so her coefficients are those of an investor with $S_a = Q$ and $\rho_a = 1$; identical investors with $\rho_a = 1$ would instead have $S_a = Q^{-1}$, the case of {ref}`nre_ex3`.
    She reports $B_{1a} = \begin{bmatrix} .02 & -.11 \\ -.07 & .12 \end{bmatrix}$, $B_{2a} = \begin{bmatrix} .96 & .04 \\ .10 & .89 \end{bmatrix}$, and $V_a = \begin{bmatrix} .02 & -.06 \\ -.06 & .18 \end{bmatrix}$.
    Our $B_{1a}$ agrees with hers in three of four elements, and our $B_{2a}$ and $V_a$ differ from hers.
    Her $V_a$ is the one for an investor with $S_a = Q^{-1}$, and her $B_{1a}$ and $B_{2a}$ match neither that investor nor the investor with $S_a = Q$.
    In the limit $u_1 \to 0$ every investor's $V_a$ is proportional to $(1, -3)'(1, -3)$, so the second row of any $B_{1a} = V_a S_a^{-1}$ is $-3$ times its first row; her printed $B_{1a}$ fails this, so it is the $B_{1a}$ of no investor, and with $-.04$ in place of $-.11$ it equals ours.

[^convention]: Admati (p. 635) adopts this convention because a Lebesgue integral of a continuum of independent random variables need not be defined, and she justifies it by applying the strong law of large numbers to sequences of distinct investors.

[^limits]: {cite:t}`Hellwig1980` shows that with one risky asset the linear equilibrium of the continuum economy is the unique limit of equilibria of finite economies, and Admati (p. 637, n. 11) conjectures that fully revealing equilibria are not such limits.

[^lemma32]: Her proof works with the regression of $F$ on $(Y_a, P)$ under the perceived price function.
    Because $\operatorname{Cov}(F, Y_a) = V$, $\operatorname{Var}(Y_a) = V + S_a$, and $\operatorname{Cov}(P, Y_a) = A_1^p V$, the normal equations for the coefficients $B_{1a}$ and $B_{2a}$ on $Y_a$ and $P$ include $B_{1a} (V + S_a) + B_{2a} A_1^p V = V$.
    The conditional covariance matrix is $V_a = V - B_{1a} V - B_{2a} A_1^p V$, and substituting the normal equation gives $V_a = B_{1a} S_a$.

[^anomalies]: For example, take $V$ from Admati's example, $U = \operatorname{diag}(0.1, 5)$, $\bar \rho = R = 1$, and identical investors with $\rho_a = 1$ and $S_a = \begin{bmatrix} 2 & 1 \\ 1 & 1 \end{bmatrix}$, so that $Q = S_a^{-1}$ is not diagonal.
    Then $(A_1)_{11} = -0.133$, $(A_2)_{11} = -0.050$, $(B_{2a})_{11} = -0.165$, and $(G_{2a})_{22} = -0.910$.

[^nomeans]: Admati reports no values of $\bar \rho$, $R$, or the means.

[^representative]: Admati does not state this result; it follows from {eq}`nre-posterior` and {eq}`nre-clearing`.

[^corrslope]: The sample correlation printed below is close to the simple regression slope only because $F_1$ and $P_1$ both have standard deviations close to one.

[^section6]: Her (34) has $C'Q$ in place of $C'QC$ in its last factor, and her (37) has the extra factor $R$ of the first expression in (24).
    Her (38) and (42) hold only when $\bar \rho = 1$, as (25) and (30) do, and (38) also has a stray factor $\rho_a$.
    Her (41) writes $K = A_2 - R \bar \rho \, C'QC$, while the general formula is $K = (A_2^{-1} - R \, C'QC)/\bar \rho$.
