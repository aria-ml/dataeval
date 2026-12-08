<!-- markdownlint-disable MD051 -->

# Dataset sufficiency

Dataset sufficiency addresses one question: when do additional similar samples show diminishing improvement under the
sampling regime tested? {class}`.Sufficiency` answers it. If the fitted learning curve has saturated, additional data
of the same type is projected to yield diminishing returns, and engineering effort may be better spent elsewhere.

Whether the data supports a performance requirement at all is a separate question, which
[Performance limits](PerformanceLimits.md) covers.

## Sufficiency: the diminishing returns curve

Where Feasibility, BER and UAP concern what level the data allows or a model reaches, {class}`.Sufficiency`
characterizes how performance grows with the amount of training data. It addresses how much additional data
collection is warranted, given the data already available.

Sufficiency trains a model on progressively larger subsets of the training data
(at 10%, 25%, 50%, 75%, and 100% of currently available samples, for example), evaluates
it at each step, and fits a power law curve to the resulting learning
trajectory. That curve can then be used to project performance at larger dataset
sizes and to invert the projection, which gives the number of samples a target
accuracy requires under the fitted curve.

Sufficiency also supports the choice among candidate models under a fixed amount of data, as
[When to use it](#when-to-use-it) describes.

## Power law curve fitting for sufficiency

Power-law learning curves have been reported empirically for deep learning
([Hestness et al., 2017](#ref4)). The learning curves produced by {class}`.Sufficiency` are modeled with a
three-parameter **inverse power law**:

$$f(n) = c \cdot n^{-m} + c_0$$

where $n$ is the training set size, $c$ is the scale coefficient, $m > 0$ is
the decay exponent, and $c_0$ is the asymptote. DataEval works internally with
the error form of this curve (higher is worse), then converts to the performance
form for output:

$$\text{performance}(n) = 1 - f(n) = 1 - c \cdot n^{-m} - c_0$$

The asymptote $c_0$ is what makes this model useful for program decisions. As
$n \to \infty$, $f(n) \to c_0$, meaning the fitted performance converges to $1 - c_0$. If
$c_0 > 0$ and the scale $c$ is also positive, the fitted curve does not reach 1.0 at any dataset size. The
asymptote estimates an error floor by extrapolating the shape of the learning curve, whereas
BER bounds the floor from the geometry of the embedding space. The two need not agree.

The three parameters are fitted by minimizing the sum of squared residuals:

$$\min_{c, m, c_0} \sum_i \left(f(n_i) - p_i\right)^2$$

where $(n_i, p_i)$ are the observed (sample size, error) pairs, and $p_i$ is one minus the measured
performance. Because this loss surface is non-convex and has multiple local minima, DataEval uses
**basin-hopping** ([Wales & Doye, 1997](#ref5)) with L-BFGS-B as the local minimizer.
Initial parameters are set by log-linear regression on the observed points,
and the search runs for up to 1,000 iterations by default (early stopping at
200 iterations without improvement).

For unit-interval metrics (accuracy, precision, recall), the asymptote $c_0$
is constrained to $[0, 1]$. For unbounded metrics (loss), no constraint is
applied. The `unit_interval` parameter controls this.

**Forward projection** evaluates $\text{performance}(n)$ at arbitrary $n$ values
using the fitted parameters. It gives the performance expected with $N$ samples
under the fitted curve.

**Inverse projection** solves $\text{performance}(n) = t$ for $n$ given a
target $t$:

$$n = \left(\frac{t - (1 - c_0)}{-c}\right)^{-1/m}$$

It gives the number of samples needed to reach accuracy $t$ under the fitted curve. When the
target exceeds $1 - c_0$ (the asymptotic ceiling), the inverse projection
returns $-1$, which indicates that the fitted curve does not reach the target with more data of the same
type. This is the sufficiency counterpart of the BER lower bound, with the weaker basis that the asymptote is
extrapolated from the observed points.

Multiple independent runs (controlled by `runs`) average the learning curves
before fitting, reducing the variance introduced by random subset sampling.
The default schedule uses geometrically spaced evaluation points
(`np.geomspace`) across the full training set size, which provides more
resolution at small $n$ where the curve changes fastest.

## Interpretation

- Sufficiency reports a fitted learning curve and projections from it. A projection is conditional on the fitted power
  law, and the inverse projection returns $-1$ when the target exceeds the fitted asymptote. If BER has also been run
  and its bounds are high, the two results are consistent with a class-separability limit in the data. If BER is low
  and the inverse projection returns $-1$, the limit may lie in the model, the training procedure, label noise, or a
  train-test mismatch. The two results do not by themselves identify which.

## Limitations

Sufficiency curve fitting can fail or produce unreliable parameters when the
observed learning curve is non-monotonic (due to randomness in small-subset
training), when too few evaluation points are available, or when the data is
far from power-law behavior. The default of 5 substeps is a minimum; more
substeps and multiple runs produce more reliable curve fits. When fitting
produces an asymptote that seems implausibly high or low, inspect the raw
learning curve data before trusting the projection.

The power law model assumes that performance will continue improving
monotonically with more data of the same type. If the limiting factor is
something other than sample count, such as label noise, model capacity, or
distribution mismatch between train and test, the projection is likely to be optimistic.

## When to use it

Use Sufficiency when the question is how much more data to collect.

Sufficiency is most useful at two points: early in a program, when deciding how
much data to collect before beginning training; and after an initial training
run, when deciding whether more data will help. The inverse projection
(`inv_project`) is the primary tool for the first case: it translates a target
accuracy directly into a required sample count. The forward projection
(`project`) is the primary tool for the second case: it shows where the learning
curve is headed and whether the current trajectory will reach the operational
requirement.

Sufficiency also supports model selection under a fixed amount of data. An evaluator takes one model and training
procedure, so running one for each candidate model family on the same data gives learning curves that can be compared
at the available training-set size, without assuming that more data will be collected. The comparison needs the same
evaluation data for every candidate and enough runs to show the variation between them. A projection beyond the
available size remains conditional on the fitted power law and on additional samples resembling the existing ones. A
new sample that targets a missing failure mode can improve a model that the curve of the existing data shows as
saturated.

## Related concept pages

- [Performance limits](PerformanceLimits.md): whether the data supports a performance requirement
- [Acting on results](ActingOnResults.md): what to do when BER is high or
  sufficiency projection falls short of the operational requirement

## See this in practice

### How-to guides

- [Measure dataset sufficiency for image classification](../notebooks/h2_measure_ic_sufficiency.py)

## References

1. [Hestness, J., Narang, S., Ardalani, N., Diamos, G., Jun, H., Kianinejad,
   H., Patwary, M. A., Yang, Y., & Zhou, Y. (2017). Deep learning scaling is
   predictable, empirically. *arXiv preprint arXiv:1712.00409.* [paper](https://arxiv.org/abs/1712.00409)]{#ref4}

2. [Wales, D. J., & Doye, J. P. K. (1997). Global optimization by basin-hopping
   and the lowest energy structures of Lennard-Jones clusters containing up to
   110 atoms. *Journal of Physical Chemistry A*, 101(28), 5111–5116. [paper](https://arxiv.org/abs/cond-mat/9803344)
   (Basin-hopping algorithm used for power law curve fitting.)]{#ref5}
