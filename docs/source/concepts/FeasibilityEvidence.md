<!-- markdownlint-disable MD051 -->

# Feasibility, BER and UAP methods

[Performance limits](PerformanceLimits.md) explains in words what {class}`.Feasibility`, {func}`.ber_mst`,
{func}`.ber_knn` and {func}`.uap` tell you and how to read their results. The rules of Feasibility, the construction
behind each source of evidence and the error budget follow, then the
[estimators of the Bayes error rate and UAP](#bayes-error-rate-and-uap-estimators). Parameters are in the
{class}`.Feasibility`, {func}`.ber_mst`, {func}`.ber_knn` and {func}`.uap` API references.

```{important}
`Feasibility` and its types are experimental and may change in future releases. The Feasibility sections of this page
cover classification. For object detection, see the {class}`.Feasibility` and {class}`.TargetSpec` API reference.
```

{class}`.Feasibility` compares each performance requirement (a {class}`.TargetSpec`) with evidence and returns a
**determination** for it. Every determination marks the bounds it rests on, and every bound names its source, whose
theorems are listed in [the basis of each source](#the-basis-of-each-source).

Terms used on this page:

- Envelope: an upper confidence bound on what any model in a stated class can reach on the population.
- Witness: a lower confidence bound on what one frozen model reaches on the population.
- Bound: one confidence limit on a performance metric, one row of the `bounds` table.
- Fit split and audit split: Feasibility divides the labeled items in half, keeping each group whole. Anything that is
  fitted (a partition, a built-in model, a score threshold, including a detector witness's score thresholds) uses the
  fit split only. Witnesses and local-panel envelopes are computed on the audit split, and each independent item in it
  is an audit unit. A replica envelope uses every item with replicas (`sample` is `replica_items`), and an object
  detection capacity envelope every image (`all_items`).
- Information scope: the class of models a bound covers (see [below](#information-scope-which-models-a-bound-covers)).
- DFE: the Detection Feasibility Envelope manuscript, the source of the consensus constructions behind every
  classification envelope (see [References](#references)).

## How a determination is made

For each requirement, Feasibility considers only the bounds for that requirement on the call's population. An envelope
and a witness are compared only when their bounds name the same requirement and the same `population`. For
classification, `population` is `items`, or `labeled_items` when unlabeled items were excluded. The bounds then cover
the labeled items only, and every claim is about those items under the dataset's annotation protocol. Nothing in the
call extends a claim to the excluded items or to the physical truth an annotation describes.

Envelopes count at the judged information scope or broader, and witnesses count where they are eligible (see
[Information scope](#information-scope-which-models-a-bound-covers)). The first rule that matches decides:

| Order | Determination | When |
| --- | --- | --- |
| 1 | `unresolved` with limitation `conflict` | An envelope's upper bound is below the lower bound of a witness eligible at that envelope's scope |
| 2 | `demonstrated_feasible` | The largest lower bound of an eligible witness is at or above the threshold |
| 3 | `infeasible_under_recorded_assumptions` | The smallest envelope upper bound is strictly below the threshold |
| 4 | `not_ruled_out` | An informative envelope is at or above the threshold, and no eligible witness reaches it |
| 5 | `unresolved` | Otherwise |

What each determination claims, and the likely causes of a conflict, are in
[The four determinations](PerformanceLimits.md#the-four-determinations).

Rules 2 and 3 cannot both match without rule 1 matching first, because a witness at or above the threshold would exceed
an envelope below it. For classification, a call with a witness but neither embeddings nor replicas has no envelope of
any scope, so only rules 2 and 5 can apply.

A bound has one of three states:

- `unavailable`: it could not be computed (too few units, no complete panel, a missing declared bound such as
  `max_sequence_length`). Its `bound` is null and `reason` says why: `too_few_units`, `fit_split_smaller_than_cells`,
  `no_complete_panel`, `max_sequence_length_missing`, `no_positives`, `no_negatives`, `needs_scores`,
  `witness_not_fitted`, or `no_positives_possible` (a recall envelope whose prevalence upper bound is 0).
- `uninformative`: it is valid but trivial. An envelope at the metric's maximum of 1 (`bound_at_maximum`), a witness at
  its minimum of 0 (`bound_at_minimum`), or a false-positive upper bound at 1. It says nothing about any threshold and
  cannot make an envelope decide rule 4.
- `informative`: valid and not trivial.

The `assumptions` column of `bounds` lists what each bound rests on. Each source below names the assumptions it records.
DataEval declares them and does not verify them.

## Information scope: which models a bound covers

Each envelope and witness belongs to a class of models, its **information scope**. The classes nest:

| Scope | Models in the class |
| --- | --- |
| `full_input` | Any model that reads everything the eventual model is allowed to read |
| `fixed_representation` | Models that read only the given representation (the embeddings) |
| `partition_restricted` | Models that give one fixed answer per cell of the frozen partition |

`full_input` ⊃ `fixed_representation` ⊃ `partition_restricted`. An envelope bounds every model in its class, so it
decides a requirement judged at its own scope or any narrower one, never a broader one. A requirement is judged at
`full_input` by default; `TargetSpec(scope="fixed_representation")` judges another scope. An envelope narrower than the
judged scope stays in `bounds` under its own scope as evidence only: it never decides and never fills the `envelope`
column.

A local-panel [consensus value](#the-consensus-inequality) lower-bounds the risk of the best single answer per cell, not
per input. A model that separates the inputs of one cell can exceed the envelope, so without allowances a local-panel
envelope is `partition_restricted`. A cell that mixes classes the representation fails to separate lowers the
envelope, so a low local-panel envelope can reflect the partition more than the data.

For classification, the envelopes have these scopes:

| Envelope | Information scope |
| --- | --- |
| [Repeated labels](#replica-envelopes-replicas) | `full_input` |
| Local panels, accuracy, image data, no allowances | `partition_restricted` |
| Local panels, accuracy, image data, [with β](#allowances) | `fixed_representation` |
| Local panels, accuracy, image data, [with β and Γ](#allowances) | `full_input` |
| Local panels, [AP](#local-panel-envelopes-local_panels) or [recall](#envelopes-for-a-recall-requirement), or any local panel on [video data](#local-panel-envelopes-local_panels) | `partition_restricted` |

Witness eligibility: a witness can demonstrate a requirement only if it belongs to the judged scope's class. The
built-in witnesses read the representation, so they are eligible at `fixed_representation` and `full_input`. Your model
may read the whole input, so it is eligible at `full_input` only. No witness is eligible for a `partition_restricted`
requirement, which only an envelope can decide in this release.

### Allowances

**Allowances** ({class}`.Allowances`) are bounds you supply, in risk units, that widen a local-panel accuracy envelope on
image data:

- β (`beta`) bounds how much a model reading the representation can improve on one fixed answer inside a cell. With
  it the envelope covers `fixed_representation`. β = 0 asserts that no model reading the representation beats one
  fixed answer per cell.
- Γ (`gamma`, given with β) bounds how much reading the full input can lower the best risk below what the
  representation allows. With both, the envelope covers `full_input`.

A larger allowance gives a higher, weaker envelope. Feasibility does not estimate or check an allowance. It records it
as an assumption, and every claim of the extended envelope, including a requirement ruled out, holds only if the
allowance does.

## The four kinds of evidence

Each bound is one source run on one sample, for one requirement and one quantity. The columns of its row in
`result.bounds` are listed in the {class}`.FeasibilityOutput` reference. For classification, the sources are the five
below. The object detection sources, the `capacity` envelope and a detector's witness, are described in the
{class}`.Feasibility` reference.

| Source | Supports | Information scope | Comes from |
| --- | --- | --- | --- |
| [`local_panels`](#local-panel-envelopes-local_panels) | envelope | [`partition_restricted`, or for accuracy `fixed_representation` (β) or `full_input` (β and Γ)](#information-scope-which-models-a-bound-covers) | The dataset's own labels, with allowances for the broader scopes |
| [`replicas`](#replica-envelopes-replicas) | envelope | `full_input` | `replicas=` |
| [`knn`](#built-in-witnesses-knn-and-linear_probe) | witness | `fixed_representation` | A built-in 5-nearest-neighbor classifier |
| [`linear_probe`](#built-in-witnesses-knn-and-linear_probe) | witness | `fixed_representation` | A built-in logistic-regression probe |
| [`user_model`](#user-witnesses-user_model) | witness | `full_input` | `predictions=` or `model=` |

### The basis of each source

For classification, the theorems and citations each source rests on are listed here and not in the output, so one Enum
value identifies them.

| Source | Basis |
| --- | --- |
| `local_panels` | DataEval's post-stratified pooling (C3) of DFE disjoint within-cell panels, proved in `local_panel_bound`'s Notes with two Hoeffding (1963) steps; DFE consensus inequality; AP via the Reid-Williamson (2011) risk-to-AP envelope (DFE operating-point inequalities); recall at a false-positive limit via DFE operating-point inequalities over a two-sided prevalence interval; prevalence: Clopper-Pearson (1934) exact binomial endpoints on ungrouped Bernoulli trials, else hybrid |
| `replicas` | DFE replicated consensus (consensus inequality); Hoeffding (1963) and Maurer-Pontil (2009, Theorem 4) hybrid endpoints; `frame_pooled` as a ratio of per-group totals with simultaneous numerator and denominator endpoints; AP via the Reid-Williamson (2011) risk-to-AP envelope (DFE operating-point inequalities); recall at a false-positive limit via DFE operating-point inequalities over a two-sided prevalence interval |
| `knn`, `linear_probe`, `user_model` | Frozen witness scored once on the audit; Clopper-Pearson (1934) exact binomial endpoints on ungrouped Bernoulli trials, else Hoeffding (1963) and Maurer-Pontil (2009, Theorem 4) hybrid endpoints; `frame_pooled` as a ratio of per-group totals with simultaneous numerator and denominator endpoints; AP via the DFE witness staircase (Davis-Goadrich 2006) |

The raw core results behind a bound, such as the per-class risk curves of an AP envelope, are not carried: they are
large and grow with the number of classes. Reproduce them with the `dataeval.core` function that computes them and the
seed in `result.meta().state`.

### The consensus inequality

For classification, every envelope rests on the consensus inequality of DFE. A **panel** is a set of $m$ labels
treated as independent draws of the label of one input, or, for local panels, of one cell. Its **consensus value** is
the share of its labels outside its most common class, $b_m = 1 - \max_k N_k / m$, where $N_k$ is the number of the
panel's labels in class $k$. Because the expected largest count is at least the largest expected count,

$$E[b_m] \le 1 - \max_k P(Y = k \mid x),$$

where $Y$ is the label of the input $x$. The right side is the error of the best answer to that input, or for local
panels to that cell. A panel's consensus value therefore does not exceed the irreducible error in expectation, and so
underestimates it. The gap is larger for small panels. Averaged over inputs, the mean consensus value lower-bounds the
Bayes risk, so one minus a lower bound on it is an accuracy envelope.

### Local-panel envelopes (`local_panels`)

What it bounds: the accuracy, AP, or recall at a false-positive limit that a model in its scope can reach. It needs
only the dataset's own labels, and it needs embeddings.

How it is built: Feasibility fits a k-means partition of the representation on the fit split only, so labels never
enter the partition. Within each cell it draws random disjoint panels of $m$ audit units. On grouped data it first
draws one item per group, uniformly. The labels of a panel come from different images in one cell, so they are draws
from the cell's label distribution, and their consensus value lower-bounds the risk of the best single answer for that
cell (the [consensus inequality](#the-consensus-inequality)). The cells' panel means are then pooled with the audit's
own cell shares. The disjoint panels are from DFE. This post-stratified pooling of them is DataEval's own construction,
proved with two Hoeffding (1963) steps in the Notes of {func}`.local_panel_bound`. It gives $\ell$, a lower
confidence bound on the risk pooled over the cells:

$$\ell = \sum_h \frac{n_h}{N}\left(\bar g_h - \beta_h\right) - r_1 - r_2$$

where $n_h$ of the $N$ audit units fall in cell $h$, $\bar g_h$ is the mean consensus value of the cell's panels (0 for
a cell without panels), $\beta_h$ is the heterogeneity allowance (0 without one), and $r_1$ and $r_2$ are Hoeffding radii
for the panels given the cells and for the cell shares. $\ell$ is floored at 0.

- Accuracy: the consensus value is the share of a panel's labels outside its most common class. The envelope is
  $1 - \max(0, \ell - \Gamma)$, with $\Gamma$ the information-loss allowance (0 without one).
- AP, per class: the one-vs-rest consensus value is $\min(k/m, \lambda(1 - k/m))$, where $k$ counts the class's labels
  in a panel and $\lambda$ is the cost of a false alarm relative to a missed positive. It is pooled at each positive cost
  where it changes slope. Those risk lower bounds and an upper bound on the class's prevalence feed the
  Reid–Williamson (2011) risk-to-AP envelope, an upper bound on any scorer's population AP. Allowances are not applied to
  AP, so a local-panel AP envelope stays `partition_restricted`. Macro AP is the mean over every declared class index,
  so a class absent from the data still counts with its trivial bound.
- Recall: see [Recall requirements](#recall-requirements-recall-at-a-false-positive-limit).

On video data, single-frame local panels stay `partition_restricted`, with or without allowances.

Defaults: the panel size $m$ is 5, and the partition has 10 cells below 20,000 planned audit units, 30 below 50,000
and 300 from 50,000. These are provisional internal settings.

Unavailable when the fit split has fewer items than cells (`fit_split_smaller_than_cells`), the audit has fewer than
2 units (`too_few_units`), or no cell holds $m$ audit units (`no_complete_panel`).

Assumptions: the representation was fitted and selected independently of the audit units' labels (declared by you,
`representation_independent_of_audit_labels`). β and Γ are supplied by you and assumed, not estimated (`allowance_beta`
and `allowance_gamma`).

### Replica envelopes (`replicas`)

What it bounds: the accuracy, AP, or recall at a false-positive limit that any model reading the full input can reach.

How it is built: `replicas=` maps datum ids to extra, independent class labels of those items. Each such item's panel
is its primary label plus its replicas, so $m_i = 1 + r_i$, and items without replicas are not used. Because a panel
holds labels of one input, its consensus value lower-bounds the error of the best answer to that input, whatever the
model reads. The accuracy envelope is one minus a lower bound on the mean consensus value. AP and recall use the
cost-weighted consensus as local panels do, at the slope-change costs of the most common panel size. Video data use a
group's mean (`sequence_mean`) or total (`frame_pooled`) as the observation. A `frame_pooled` accuracy is a ratio of
per-group totals, bounded with simultaneous numerator and denominator bounds whose support is the declared
`max_sequence_length`.

Assumptions:

- Items with replicas are a random sample of the population, so the envelope describes the population, not only those
  items (`replicas_random_sample`).
- Replicas and primary labels follow one annotation protocol, each an independent label of the item. Witnesses are
  scored on primary labels, so the envelope and the witnesses then concern the same requirement
  (`replicas_one_protocol`).
- On video data, annotators labeled the replicas with the same video context as the primary labels
  (`replicas_same_video_context`). For `sequence_mean` requirements, the replicated sequences are a random sample with
  replicated frames uniform within each (`replicated_sequences_random_sample`). For `frame_pooled` requirements, the
  replicated frames are a uniform sample of all frames (`replicated_frames_uniform_sample`).

### Built-in witnesses (`knn` and `linear_probe`)

What it bounds: a lower bound on the accuracy or AP that a frozen model reaches. For a recall requirement, a lower
bound on its recall together with an upper bound on its false-positive rate. Two sources run by default whenever there
are embeddings: `knn`, a 5-nearest-neighbor classifier, and `linear_probe`, a logistic-regression probe.

How it is built: each model is fitted on the fit split's representation and labels only, then frozen and scored once
on the audit split. Accuracy uses each unit's correctness (a group's mean or total on video data). AP for a class uses a
staircase under the model's precision–recall curve (Davis and Goadrich, 2006): at score thresholds fixed from the fit
split, it combines a lower bound on true positives and an upper bound on false positives with an upper bound on the
prevalence. The thresholds are the 5% to 95% quantiles of the fit-split positives' scores when the class's fit-split
prevalence is below 0.15 and the fit split holds positives, and of all fit-split scores otherwise.

Unavailable when a model cannot be fitted on the fit split or cannot score the audit, for example with a single class
in the fit split (`witness_not_fitted`).

Assumptions: the representation was fitted and selected independently of the audit units' labels (declared by you,
`representation_independent_of_audit_labels`), and the model was fitted on the fit split only and frozen before the
audit.

### User witnesses (`user_model`)

What it bounds: the same quantities as a built-in witness, for your own frozen model, given as `predictions=` or
`model=` (the accepted forms are in the {class}`.Feasibility` reference). A torch model passed as `model=` runs without
autograd. The scores on the fit split set the AP thresholds, and the audit split gives the bounds, as for the built-in
witnesses. Class decisions rank nothing, so an AP requirement gets no bound from them (the bound is unavailable, with
the reason `needs_scores`).

The scores follow the dataset's declared class order. That is an assumption (`class_order_matches_dataset`) unless a
`model=` brings its own `index2label` in its `metadata`.

Assumptions: a demonstration assumes the model was trained without the audit units and frozen before scoring them
(`model_independent_of_audit_items`). With class decisions, it adds that the decisions follow a policy frozen before the
audit.

## Recall requirements: recall at a false-positive limit

Programs often state a requirement for one class as an operating condition: identify tanks with probability at least 0.90
while labeling at most 5% of the other vehicles as tanks. Feasibility judges it as a recall requirement,
`TargetSpec(task="IC", metric="recall", threshold=r0, class_name=c, max_false_positive_rate=f0)`. The false-positive limit
is always required, because any recall is reachable by always predicting the class. A model class meets the requirement
when some model in it has recall $P(h(x) = c \mid y = c) \ge r_0$ and false-positive rate
$P(h(x) = c \mid y \ne c) \le f_0$, with the negatives being the pooled mixture of every other declared class. `class_name`
uses the dataset's own vocabulary, so a requirement on a coarser class follows a {class}`.Relabel`. See {class}`.TargetSpec`
for the fields. The Feasibility tutorial reads a recall result on real data in its
[tank-discrimination requirement](../notebooks/tt_assess_ic_feasibility.py#check-the-tank-discrimination-requirement).

### Witnesses for a recall requirement

A witness's decision for each audit item is the top class of its scores, or the supplied class decision. With $P$ the audit
items labeled $c$ and $N$ the others, it gets two exact binomial bounds: a lower bound on recall from the decisions
$d_i = c$ among $P$, and an upper bound on the false-positive rate from those among $N$. A witness is **certified** when
its own false-positive upper bound is at or below $f_0$.

- Only a certified witness counts. Its recall lower bound is the one the determination rules compare with the threshold.
  One witness must supply both bounds, so two witnesses that each give one favorable bound demonstrate nothing.
- The false-positive bound itself is never compared with the threshold or an envelope.
- An uncertified witness is not evidence for the requirement. It supports neither a demonstration nor a conflict, but
  both of its bounds stay in `bounds`.
- Without audit positives or without audit negatives, the corresponding bound is unavailable (`no_positives` or
  `no_negatives`).

### Envelopes for a recall requirement

The cost-weighted consensus constructions that bound AP bound recall too. For a positive cost $\lambda_j$ at a slope change
of the consensus, a local-panel or replica route gives $\ell_j$, a lower bound on
$\inf_h [P(y = c, h \ne c) + \lambda_j P(y \ne c, h = c)]$. A model with recall $r \ge r_0$ and false-positive rate
$f \le f_0$ satisfies $\pi(1 - r) + \lambda_j (1 - \pi) f \le \pi(1 - r_0) + \lambda_j (1 - \pi) f_0$, where $\pi$ is the
class's prevalence. With a two-sided confidence interval $[\pi^-, \pi^+]$ on $\pi$, Feasibility reports the envelope $U_r$
as an upper bound on the recall any model in the envelope's scope reaches at a false-positive rate of at most $f_0$:

$$
U_r = \min_j \max_{\pi \in [\pi^-, \pi^+]} \left[\, 1 - \lambda_j f_0 - \frac{\ell_j - \lambda_j f_0}{\pi} \,\right],
\quad \text{clipped to } [0, 1]
$$

Which end of the prevalence interval is conservative depends on the cost:

- When $\ell_j > \lambda_j f_0$, the bracket increases in $\pi$, so the maximum sits at $\pi^+$.
- When $\ell_j < \lambda_j f_0$, it decreases, so the maximum sits at $\pi^-$ (unbounded, reported as 1, when $\pi^- = 0$).
- When they are equal, it is the constant $1 - \lambda_j f_0$.

This is why a recall envelope needs the lower prevalence bound, where an AP envelope needs only the upper one. The
requirement is excluded if and only if $U_r < r_0$, and then the five determination rules apply unchanged. A recall envelope
inherits its route's scope: local panels bound only models that give one answer per cell (`partition_restricted`), and
replicas bound every model reading the full input (`full_input`). It never says anything about one model. A certified
witness whose recall lower bound exceeds $U_r$ is a conflict, whether or not it reaches $r_0$. Allowances are not applied
to recall.

## How bounds are computed

Where the trials are independent items, each indicator (correct or not, a class decision or not, a label equal to the class
or not) is a Bernoulli trial. Feasibility bounds its mean with the exact one-sided Clopper–Pearson (1934) endpoint, a beta
quantile that holds at its stated confidence for any sample size ({func}`.binomial_endpoint`). This is used for:

- accuracy witnesses,
- the recall and false-positive bounds of a recall witness,
- the true-positive, false-positive and prevalence bounds of an AP witness,
- the prevalence bounds of local-panel envelopes.

It is not used on grouped (video) data, where items are not independent, or for consensus values and risk lower bounds,
which are bounded variables rather than Bernoulli trials. Those use a hybrid of a Hoeffding (1963) radius and an empirical
Bernstein radius (Maurer and Pontil, 2009, Theorem 4), each at half the bound's error share, or Hoeffding alone where
a source documents it. Each bound records the `method` it used.

## How the error budget is spent

A call spends one budget, `alpha` (0.05 by default), across every bound of every requirement. By a union bound, all the
bounds of a call hold together with probability at least `1 - alpha`, under the recorded assumptions. The determinations
of one call can therefore be read together, with no correction for the number of requirements.

For classification, each pair of a requirement and a source is one **claim**, and every claim gets an equal share
`alpha / n_claims`. Per requirement, local panels count as one claim (none for a `frame_pooled` requirement), replicas
as one, the built-in witnesses as two and your model as one, each when present. A call with no embeddings has no
local-panel or built-in claim. The claims of an object detection call are counted in the {class}`.Feasibility`
reference. Every bound records its claim's share in `alpha`, and inside a claim the share is split again:

| Source and quantity | Split inside the claim |
| --- | --- |
| Local panel, accuracy | Two Hoeffding steps, half each |
| Local panel, AP (one class) | Equally over the $m - 1$ positive costs and one prevalence upper bound; each cost's pooling halves its part again |
| Local panel, recall | Equally over the $m - 1$ positive costs and two prevalence bounds; each cost's pooling halves its part again |
| Replica, accuracy | One hybrid bound, or Hoeffding alone at the full share when items' panel sizes differ; a `frame_pooled` ratio spends half on numerator and half on denominator |
| Replica, AP and recall | Equally over the positive costs and the prevalence bound(s), using the replica bound method, never exact binomial |
| Witness, accuracy | One bound: exact binomial on ungrouped data, else hybrid |
| Witness, AP (one class, $T$ thresholds) | $2T + 1$ bounds, equal parts |
| Witness, recall | The recall and false-positive bounds, half each |

Macro AP first divides the claim's share equally among the classes.

The guarantee covers one call on one fixed audit. Comparing $k$ representations or models across calls, keeping the
best of $k$ seeds, or growing the audit and looking again is a selection among calls, and each call then needs
`alpha / k`.

## Order of the limitations

A final determination, `demonstrated_feasible` or `infeasible_under_recorded_assumptions`, has no limitation. A
conflict has the limitation `conflict`. For classification, any other determination names the first limitation that
applies, in this order. What each one means, and the evidence that addresses it, are in
[What to do about a non-final determination](PerformanceLimits.md#what-to-do-about-a-non-final-determination).

1. `no_envelope`: no envelope of any scope exists.
2. `scope_restricted`: no envelope at the judged scope or broader, but a narrower one is available.
3. `missing_bound`: an envelope is unavailable because `max_sequence_length` was not declared.
4. `envelope_unavailable`: every envelope is unavailable for lack of units or complete panels.
5. `no_eligible_witness`: no available witness is eligible at the judged scope.
6. `within_radius`: the determining envelope's point estimate is below the threshold, or an eligible witness's above
   it, but the bound is not.
7. `weak_witness`: otherwise, every eligible witness is weak.

For a recall requirement, the limitation follows the witness's observed rates:

- `within_radius` when observed recall is at or above the minimum and the observed false-positive rate at or below the
  limit, but a confidence bound falls short.
- `weak_witness` when observed recall is below the minimum or the observed false-positive rate is above the limit. A
  stronger model or a different frozen operating point is needed.

For a classification AP requirement, the limitation follows the eligible witnesses' AP at the observed rates, the
staircase with every endpoint at its observed value: `within_radius` when an eligible witness's is above the threshold
and its bound is not, and `weak_witness` when every eligible witness's is at or below it. A class with no positive on
the audit (for macro AP, any class) has no such value and also gets `weak_witness`, but what it needs is audit items of
that class, not a stronger model.

The exclusion of unlabeled items never displaces the limitation.

## The suggested minimum

What `suggested_minimum` means, and why it is a projection and not a promise, is in
[How many more items a requirement needs](PerformanceLimits.md#how-many-more-items-a-requirement-needs).

- `minimum_source` and `minimum_quantity` name the `bounds` row it projects from.
- For classification, it counts the same units as the `n` of that row, so `suggested_minimum / n` is how much that
  sample must grow. For witnesses and local panels these are audit units, and the audit is half of the independent
  units in this release. For a replica envelope they are units with replicas. For recall, see below.
- An exact binomial accuracy or recall bound is inverted directly: {func}`.units_to_cross` finds the smallest number of
  trials at which the Clopper–Pearson bound, evaluated at the observed rate projected to that size, clears the gap.
- An AP witness has no single radius. Its minimum recomputes each endpoint at the larger size and applies the staircase
  again, holding the thresholds fixed on this call's fit split, the split of the call's error budget across its claims
  and the endpoints, and each count's observed mean and variance. A sample of that size does not ensure that the bound
  crosses, because the rates held fixed are themselves estimates.
- For a recall requirement only a witness projects. The minimum counts the positives its recall bound needs and the
  negatives its false-positive bound needs, converts each to evaluation images through the estimated prevalence (rounded
  up), and takes the larger. `minimum_quantity` says which bound would cross.
- It is null when the determination is final or a conflict, when no bound's point estimate is past the threshold (for
  a recall witness, when its observed recall or false-positive rate fails the requirement), when the bound is a recall
  envelope or an AP envelope from local panels or replicas (no point estimate is recorded to project), when it is a
  `frame_pooled` accuracy ratio (no closed-form radius to invert), or when no size up to $10^7$ suffices.

## Assumptions and edge cases

The assumptions each source records are given with that source above, and
[Limits of Feasibility](PerformanceLimits.md#limits-of-feasibility) states each in plain words. The edge cases of this
release:

- `frame_pooled` video requirements get no local-panel envelope and spend no budget on one. Their envelopes come only from
  replicas.
- Feasibility always fits its own label-blind k-means partition. A partition you supply is not accepted, and because the
  partition is internal, no witness can read it. Both allowances are scalars, since a per-cell β would refer to the
  internal partition's cells, so a per-cell β is rejected.
- A recall requirement is for image classification only: one class per requirement, one frozen operating point per call,
  with the false-positive limit on the pooled negatives. It is refused on grouped (video) data and with
  `false_positive_scope="each_class"`.

What a demonstration supports about the model behind it is stated in
[When to use Feasibility](PerformanceLimits.md#when-to-use-feasibility).

## Bayes error rate and UAP estimators

{func}`.ber_mst` and {func}`.ber_knn` estimate bounds on the Bayes error rate of an embedding, and {func}`.uap` scores
the classification part of object detection. [Bayes error rate](PerformanceLimits.md#bayes-error-rate) and
[Upper-bound average precision](PerformanceLimits.md#upper-bound-average-precision) on Performance limits explain in
words what each estimates and how to read its result. The definition of the Bayes error rate, the two estimators of its
bounds and the formula of UAP follow.

### BER estimation: MST and KNN bounds

The Bayes error rate (BER) is the expected misclassification rate of the optimal classifier, which assigns each input
its most probable class:

$$\text{BER} = E_X\!\left[P\!\left(Y \neq \underset{i}{\arg\max}\; P(Y=i \mid X=x)\right)\right]$$

where $X$ is the input, $Y$ is its class label, $P(Y = i \mid X = x)$ is the probability of class $i$ given the input
$x$, and $E_X$ is the expectation over the inputs.

This expectation can only be estimated in practice. It requires the true conditional class distribution
$P(Y \mid X)$, which is what a classifier tries to learn. DataEval instead computes bounds on BER with two
graph-theoretic estimators that operate on the {term}`embedding <Embeddings>` space of the dataset.

Both estimators measure the rate of class label mismatches in the neighborhood structure of the embedding space.
Samples near a class boundary, where the same features are associated with more than one class, tend to have neighbors
with different labels. The frequency of these mismatches in the neighborhood graph estimates the confusion in the
feature space.

#### Minimum spanning tree estimator

{func}`.ber_mst` constructs a minimum spanning tree (MST) over the full set of $n$ embeddings: the $n - 1$ edges of
least total length that connect every sample. DataEval builds it from the graph of each sample's 15 nearest neighbors,
joining that graph's pieces through nearest neighbors between them when it is not connected, so the tree is the exact
MST when that graph holds the exact MST's edges. A tree that spans $m$ classes needs at least $m - 1$ edges between
classes, so the estimator subtracts these forced connections from the count of edges that cross a class boundary. The
upper bound is the remaining share of crossing edges:

$$\hat{e}_\text{upper} = \frac{R - (m - 1)}{n}$$

where $R$ is the number of MST edges whose two samples carry different labels, $m$ is the number of classes and $n$ is
the number of samples.

The lower bound is derived from the multi-class extension of the Hellman-Devroye inequality (Tumer and Ghosh, 1996;
Theorems 3 and 4 in Sekeh et al., 2020). Write $L(e)$ for the smallest Bayes error that the inequality allows for an
error rate $e$. The lower bound is $L$ of the upper bound:

$$\hat{e}_\text{lower} = L(\hat{e}_\text{upper}), \qquad
L(e) = \frac{m-1}{m}\left(1 - \sqrt{\max\!\left(0,\; 1 - \frac{m}{m-1}\,e\right)}\right)$$

where $e$ is an error rate in $[0, 1]$ and $m$ is the number of classes. The MST upper bound is not the error of any
classifier.

#### Nearest neighbor estimator

{func}`.ber_knn` constructs a $k$-nearest neighbor graph instead. Each sample takes the plurality class among its $k$
nearest neighbors, the sample itself excluded, with a tie going to the tied class whose member is nearest. The fraction
of samples that this leave-one-out vote misclassifies is the upper bound, an error that a $k$-NN classifier achieves:

$$\hat{e}_\text{upper} = \frac{\text{misclassified}}{n}$$

where $\text{misclassified}$ is the number of samples that the vote misclassifies and $n$ is the number of samples.

The lower bound inverts the asymptotic relation between the $k$-NN error and the Bayes error. Under nearest-tie voting
an even $k$ votes like $k - 1$, so the estimator uses the effective value $k' = k - 1$ for an even $k$ and $k' = k$ for
an odd $k$. For two classes and $k' > 1$:

$$\hat{e}_\text{lower} = \frac{\hat{e}_\text{upper}}{1 + a_{k'}}$$

where $a_{k'}$ is the tighter of $1/\sqrt{k'}$ (Renggli et al., 2021) and, for $k' \ge 5$, the constant of
Devroye (1981), which DataEval computes as

$$a^\text{D}_{k'} = \frac{\alpha \sqrt{k'}}{k' - 3.25}\left(1 + \frac{\beta}{\sqrt{k' - 3}}\right)$$

with $\alpha = 0.3399$ and $\beta = 0.9749$. These two constants are Devroye's, and unrelated to the error budget
`alpha` and the allowance β above. For $k' = 1$, or for more than two classes, the estimator instead inverts the Cover
and Hart (1967) inequality on the 1-NN error, which is $L$ applied to that error, the same formula as the MST case. The
$k$-NN error is achieved, so a lower bound above it is a finite-sample artifact, and DataEval clamps the lower bound to
the upper bound.

#### Choice of estimator and of `k`

The two estimators are complementary. The MST estimator uses global structure and tends to be more stable on smaller
datasets. The KNN estimator is sensitive to the choice of $k$ and can provide tighter bounds when $k$ is well chosen.
The recommended value is $k = 5$. Adaptive choices such as $k = \sqrt{n}$ or $k = c_0 n^{4/(4+d)}$, where $c_0$ is a
constant and $d$ is the embedding dimension, have theoretical support but are less practical for most users.

### Assumptions of the Bayes error bounds

Each assumption below is stated in plain words in [Bayes error rate](PerformanceLimits.md#bayes-error-rate) or
[Limits of BER](PerformanceLimits.md#limits-of-ber) on Performance limits.

- The bounds concern the Bayes error of the embedding $\phi(X)$, where $\phi$ is the feature map that produces it, not
  of the images $X$. For any feature map $\phi$, the Bayes error of $\phi(X)$ is at least that of $X$, so a lower bound
  excludes only classifiers that read $\phi(X)$ (see [Bayes error rate](PerformanceLimits.md#bayes-error-rate)).
- Both estimators rest on asymptotic relations: the lower bound of each inverts a relation that holds as
  $n \to \infty$. In high dimensions the finite-sample neighbor error sits above its limit, which pushes the lower
  bound up (see [Bayes error rate](PerformanceLimits.md#bayes-error-rate)).
- The samples are independent draws. Near-duplicates and samples from one sequence violate this. The `groups` argument
  of `ber_knn` restricts each sample's neighbors to other groups. `ber_mst` has no such argument: nothing establishes
  the consistency of the MST estimator when neighbors from the same group are excluded, and dependent samples make both
  of its bounds unreliable (see [Limits of BER](PerformanceLimits.md#limits-of-ber)).

### Validation of the Bayes error bounds

A ground-truth check runs both estimators on two equal-prior Gaussians in two dimensions, at four separations, whose
Bayes error is known in closed form. The bounds must contain it, with a slack of three standard errors, and stay within
a fixed factor of it. The check runs on one fixed random draw, with `ber_knn` at $k = 10$ and 4,000 samples per class,
so it does not cover high-dimensional embeddings or small samples.
[Validation evidence](../reference/ValidationEvidence.md#feasibility-and-performance-limits) lists it with the other
core functions.

### UAP estimation

{func}`.uap` scores one crop classifier on the objects of a dataset when every box is where the labelers drew it. The
method follows what Borji and Iranmanesh (2019) call an empirical upper bound. `uap` is experimental and may change in
future releases.

Each box becomes one crop, labeled with the box's class, and the crop classifier gives it a score for each class. The
score is the class-weighted mean of each class's average precision over this box-classification problem:

$$\text{UAP} = \sum_c w_c \cdot \text{AP}_c$$

where $w_c$ is the weight of class $c$, its share of the crops, and $\text{AP}_c$ is the average precision of class $c$,
the area under its precision-recall curve. Common classes count more than in an unweighted mean over the classes.

Because every box is in the right place, the score leaves out localization errors, and because it comes from one
classifier, it shows what that classifier reaches on correctly localized boxes and does not bound what any detector can
reach. [Upper-bound average precision](PerformanceLimits.md#upper-bound-average-precision) says what that means for a
requirement.

## Validation

[Validation evidence](../reference/ValidationEvidence.md#performance) describes how Feasibility's bounds are checked in
CI, with known-answer suites on constructed data, and a study of the object detection bounds on images resampled from
real datasets.

## References

1. Hoeffding, W. (1963). Probability inequalities for sums of bounded random variables. *Journal of the American
   Statistical Association*, 58(301), 13–30. [paper](https://doi.org/10.1080/01621459.1963.10500830)  
   (Every Hoeffding radius in Feasibility's bounds, including both steps of the local-panel pooling.)

2. Maurer, A., & Pontil, M. (2009). Empirical Bernstein bounds and sample variance penalization. *Proceedings of the 22nd
   Annual Conference on Learning Theory (COLT 2009)*. [paper](https://arxiv.org/abs/0907.3740)  
   (Theorem 4 gives the empirical Bernstein radius of the hybrid bounds.)

3. Reid, M. D., & Williamson, R. C. (2011). Information, divergence and risk for binary experiments. *Journal of Machine
   Learning Research*, 12, 731–817. [paper](https://jmlr.org/papers/v12/reid11a.html)  
   (The risk-to-AP envelope behind Feasibility's AP envelopes.)

4. Davis, J., & Goadrich, M. (2006). The relationship between precision-recall and ROC curves. *Proceedings of the 23rd
   International Conference on Machine Learning*, 233–240. [paper](https://doi.org/10.1145/1143844.1143874)  
   (The precision–recall interpolation behind the AP witness staircase.)

5. Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the
   binomial. *Biometrika*, 26(4), 404–413. [paper](https://doi.org/10.1093/biomet/26.4.404)  
   (The exact binomial bounds of Feasibility's Bernoulli witnesses and prevalence bounds.)

6. Detection Feasibility Envelope (DFE) manuscript: the consensus inequality (replicated-consensus section), the disjoint
   within-cell panels (local-pooling section) and the operating-point inequalities for precision, recall and AP.  
   (The constructions behind every classification envelope and the classification AP witness, cited as "DFE" in
   [the basis of each source](#the-basis-of-each-source). The post-stratified pooling of the local panels is
   DataEval's own, proved in `local_panel_bound`.)

7. Devroye, L. (1981). On the asymptotic probability of error in nonparametric discrimination. *The Annals of
   Statistics*, 9(6), 1320–1327. [paper](https://doi.org/10.1214/aos/1176345648)  
   (The constant $a^\text{D}_{k'}$ in the lower bound of `ber_knn`.)

8. Sekeh, S. Y., Oselio, B., & Hero, A. O. (2020). Learning to bound the multi-class Bayes error. *IEEE Transactions on
   Signal Processing*, 68, 3793–3807. doi: 10.1109/TSP.2020.2994807 [paper](https://arxiv.org/abs/1811.06419)  
   (Theorems 3 and 4 give the MST and KNN bound derivations used in DataEval.)

9. Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*,
   13(1), 21–27. [paper](https://doi.org/10.1109/TIT.1967.1053964)  
   (The inequality that the lower bound inverts for one nearest neighbor.)

10. Renggli, C., Rimanic, L., Hollenstein, N., & Zhang, C. (2021). Evaluating Bayes error estimators on real-world
    datasets with FeeBee. *NeurIPS 2021 Datasets and Benchmarks*. [paper](https://arxiv.org/abs/2108.13034)  
    (The constant $1/\sqrt{k'}$ in the lower bound of `ber_knn`.)

11. Tumer, K., & Ghosh, J. (1996). Estimating the Bayes error rate through classifier combining. *Proceedings of the
    13th International Conference on Pattern Recognition*, 2, 695–699.
    [paper](https://doi.org/10.1109/ICPR.1996.546912)  
    (The multi-class extension of the Hellman-Devroye inequality behind the MST lower bound.)

12. Borji, A., & Iranmanesh, S. M. (2019). Empirical upper bound in object detection and more. *arXiv preprint
    arXiv:1911.12451*. [paper](https://arxiv.org/abs/1911.12451)  
    (The empirical upper bound that `uap` follows.)
