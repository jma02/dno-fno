# Ablation studies for the paper

Use **weighted data loss plus the impulse penalty** as the default throughout.
Replace the earlier ablation table and discussion with one table and three
short paragraphs on impulse, nesting and counter-propagating waves. Lead with
$T=200$ and use $T=1000$ as a secondary check on the impulse penalty.

## Protocol and table

The projected FB384 surrogate has 28 ordinary and four nested branches. Its
objective is $\mathcal L_{\mathrm{data},w}+0.002756\,\mathcal L_{\mathrm{impulse}}$.
Counter-propagating Tanaka and JONSWAP/TMA samples receive 9.589 times the
weight of other samples in the data term. We normalize the weights to have
mean one over the training set. The default omits mode balancing, the
translation penalty and rollout supervision.

We trained each model from scratch with seed 0 on the full training split
and used the full validation split. At the end of training we evaluated the
exponential moving average of the model weights on the same 128 test
trajectories, 32 per family.
Each training budget has its own default trained on the matching schedule.
The one-epoch comparisons use JAX for all three models.

For trajectory $i$ and model $m$, let $e_{i,m}$ be the relative $L^2$ error
in surface elevation at $T=200$ against the sixth-order Craig–Sulem solution.
Each cell reports the geometric mean of paired error ratios over the relevant
trajectories, with all 128 cases pooled for the last column.

$$
R_m = \exp\!\left(\frac{1}{N}\sum_{i=1}^N
\log\frac{e_{i,m}}{e_{i,\mathrm{default}}}\right).
$$

Values above one favor the default at the same training budget. All 128
cases enter the primary comparison, regardless of later failures.

| Epochs | Model | Stokes | Tanaka | Benjamin–Feir | JONSWAP/TMA | Overall |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | Default | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 10 | Without impulse penalty | 1.520 | 1.784 | 0.807 | 1.003 | 1.217 |
| 1 | Default | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1 | Without nesting | 1.898 | 1.912 | 4.062 | 2.821 | 2.539 |
| 1 | Uniform sample weighting | 0.516 | 1.322 | 0.457 | 1.197 | 0.782 |

## Suggested discussion

**Impulse.** Removing the impulse penalty increased the geometric mean error
by 21.7% at $T=200$. The increase was largest for Tanaka and Stokes waves.
Benjamin–Feir favored data loss alone, and JONSWAP/TMA changed little.
At $T=1000$ the error ratio was 1.759 on 108 eligible pairs
(95% bootstrap interval 1.432–2.162). The default survived on 119 of the
128 trajectories and the data-only model on 116.

**Nesting.** Replacing the four nested branches with ordinary branches
increased error in every family, by a factor of 2.54 overall and 4.06 on
Benjamin–Feir. This comparison holds the branch count at 32. The parameter
count falls from 5,596,432 to 4,977,736, so the comparison also reflects
a change in model capacity.

**Counter-propagating waves.** Setting the relative sample weight to one
retained all training examples and lowered aggregate error by 21.8%.
Uniform weighting improved Stokes and Benjamin–Feir accuracy but increased
errors on Tanaka and JONSWAP/TMA. On a separate panel of 64 shallow-water
JONSWAP/TMA cases, it increased error by 50.3%. Retaining the weighting
prioritizes accuracy on the latter two families at a cost to the pooled score.

## Long-time reporting details

Survival requires finite $\eta$ and $\xi$ and positive water depth at every
saved time. Count survivors independently for each model. The 108 error
pairs require both models and the reference to survive, with finite reference
Neumann data and relative reference energy drift at most $10^{-3}$ throughout.
The interval uses 10,000 paired bootstrap resamples within families. It
measures test-case sampling uncertainty for a single training seed.
