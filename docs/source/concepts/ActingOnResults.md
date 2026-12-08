# Acting on results

DataEval produces evidence and rule-based classifications of that evidence, not decisions. Every evaluator returns
evidence, such as scores, indices, p-values and bounds, and many add a rule-based classification of it, such as a flag
or a determination. None of them makes the decision. That decision requires understanding what the result means in the
context of the program, its data collection constraints, and its performance requirements.

This page maps each category of DataEval output to the decisions it informs and the actions available. It is a
reference and not a procedure to follow linearly, because real datasets present several issues at once and fixing one
can reveal or interact with another.

The table lists each signal with the first check that its section describes.

| Signal | First check | Section |
| ------ | ----------- | ------- |
| Duplicate or near-duplicate group | Which projections agreed, and whether the labels differ | [Duplicates](#duplicates-and-near-duplicates) |
| Flagged outlier | A data quality problem or a legitimate but unusual sample | [Outliers](#outliers) |
| Image statistics | Inputs to outlier detection and characterization, not pass or fail | [Image statistics](#image-statistics) |
| High `error_rank` | Review the highest-ranked samples first | [Label errors](#label-errors-and-label-statistics) |
| High Balance value for a factor and the class | A collection artifact or intrinsic to the task | [Balance and diversity](#balance-and-diversity) |
| Low Diversity | Which factor values are underrepresented | [Balance and diversity](#balance-and-diversity) |
| Parity cell | The cell's `status`, then its `deficit` | [Parity](#parity) |
| Coverage gap or low completeness | The `uncovered_indices` samples as seeds for collection | [Coverage](#coverage-and-completeness) |
| Prioritize ranking | Where to draw the cutoff, a program decision | [Prioritize](#what-prioritize-does-not-do) |
| Class imbalance to correct | The `global` or `interclass` strategy | [Class balance](#class-balance-remediation) |
| BER lower bound above the allowance | Whether the representation is the bottleneck | [BER](#ber-upper-and-lower-bounds) |
| UAP below the requirement | A stronger crop classifier or embedding | [UAP](#uap) |
| Fitted Sufficiency curve | Whether the ceiling, $1 - c_0$, is below the requirement | [Sufficiency](#sufficiency-learning-curves) |
| Feasibility determination that is not final | The limitation names the evidence to collect | [Feasibility](PerformanceLimits.md#what-to-do-about-a-non-final-determination) |
| Drift flag | Characterize the drift before acting | [Drift](#drift-detection-results) |
| Out-of-distribution flag | Why the sample is distant from the training data | [OOD](#ood-detection-results) |
| Flagged samples from any evaluator | Which metadata factors set them apart | [Metadata](#diagnosing-findings-with-metadata) |
| Divergence score | How far the distributions differ | [Divergence](#divergence-scores) |

One framing applies across the page: DataEval reports evidence and classifies it by rule, and the decision belongs to
the practitioner. A high BER lower bound is evidence that class overlap may be irreducible. It does not establish that
a requirement is unachievable. A detected duplicate is evidence of potential redundancy and not an instruction to
delete. A {class}`.Feasibility` determination is a classification of the evidence it cites, under its recorded
assumptions, and not a decision to build or to stop. Every DataEval output is a prompt to investigate and not a
verdict.

## Data integrity findings

### Duplicates and near-duplicates

{class}`.Duplicates` finds collisions in up to three projections of a datum:
pixels, annotation, and (when asked) metadata factors. It reports which
projections agreed on each group. The available action differs by which
projection fired and, for a group found one way, by what the other projections
said once checked.

Pixel relations come back as one of five `dup_type` values: `exact`
(identical xxHash of the raw bytes), `near` (visually similar, by perceptual hash with
D4 variants for rotation/flip invariance, or by cluster-based grouping in
embedding space), and, for video, `segment`, `aligned`, and `redundant`.

Exact duplicates are the least ambiguous finding, because they need no threshold. An image appearing twice adds no new
image content to training or evaluation. In training data, exact duplicates inflate the effective weight of those
samples during gradient updates. In test data, they introduce data leakage if the duplicate also appears in training.
Review each exact-match group and apply a documented deduplication policy that fits the role of the dataset. In
training data, keeping one instance per group removes the redundancy. In a test set, removing instances changes the
prevalence of the repeated content and can invalidate a fixed evaluation protocol, so keep or account for repeated
observations that the protocol counts as operational frequency, and remove a copy that also appears in training. The
exception is when exact duplicates appear with different labels. That is a label error and not a redundancy issue, and
it requires human review before any removal. If the dataset carries targets, `Duplicates` surfaces this case
directly: an exact-match group whose `differs_on` contains `"annotation"` is that label-error case, found without any
manual cross-check.

Near-duplicates call for review. A perceptual hash match indicates that two images are
visually similar but not pixel-identical, typically the same image with
different compression, slight crop, minor brightness adjustment, or rotation.
Whether to remove one depends on whether the variation is meaningful for your
task. A slightly brighter version of the same image adds little; the same scene
from a marginally different angle may add enough viewpoint diversity to keep. In
evaluation datasets, near-duplicates between train and test are the primary
concern: they can degrade the validity of held-out metrics, while a near-duplicate
group sitting entirely within one split does not. However, near-duplicate
detection only reports that a duplicate group exists; it does not specify which
split each data point comes from unless each split is passed in as a separate
dataset. Because embeddings are approximate, cluster-based matches always report
as `near`, even at zero embedding distance. These are the **semantic clusters**:
images different in appearance but close in embedding space (similar scene
composition, same background type, or same target in very similar
configuration). They represent redundancy at a higher level of abstraction, and
a region of the feature space with heavy semantic redundancy indicates that training
examples are concentrated there at the expense of underrepresented regions. This
is where {class}`.Prioritize` becomes relevant: rather than deciding which
images to delete, use prioritization to select a subset that preserves coverage
while reducing redundancy.

Video relations (`segment`, `aligned`, `redundant`) extend the same exact/near
distinction to sequences. A `segment` group is a stretch of frames two videos share
verbatim. Treat it like an exact or near match at the frame level, and check
`dataset_a`/`dataset_b` in `aggregate_by_pair()` for leakage the same way. An
`aligned` group is the same, but matched under a detected warp (reordering, a
speed change). The two videos are not simple concatenations of one another, but
the shared content is present in both videos and can be removed from one side. A
`redundant` group is a video repeating itself internally, such as a dwell or a
loop, and is reported per sequence by `aggregate_by_sequence()`'s
`redundant_fraction`, which is a compression opportunity rather than a leakage
signal: it says how much of a sequence you could drop with little loss of
information, not that a split has been contaminated.

For large datasets with known high redundancy, such as full motion video,
overhead imagery with abundant background, or repeated collection passes over
the same area, systematic deduplication is a reasonable first step before any other analysis. It reduces the size of
the problem that all subsequent evaluators have to process, and it removes the effect that redundant samples can have on
coverage and bias metrics. It also reduces the risk of leakage between dataset splits.

Annotation collisions are on by default whenever the dataset carries targets,
with no configuration needed. Each item's boxes, labels, and (for tracking data)
track ids are reduced to a digest, and items whose digest agrees are grouped as
`dup_type="annotation"`, whether or not their pixels do. Two accessors narrow
straight to the cases worth acting on differently:

- `divergent()`: groups whose annotation was checked and found to disagree,
  consistent with one collection event carrying two conflicting label passes. This is a
  label-quality finding, not a redundancy one. Do not delete either side; route
  it to human review, using `aggregate_by_pair()`'s divergence columns (below)
  to see what the disagreement actually consists of before anyone looks at the
  images.
- `augmented()`: groups sharing one annotation over different pixels, which is
  consistent with a synthetic copy. Act on it the way you would a near-duplicate for
  leakage purposes (the two are different pixels, but not independent evidence)
  and the way you would an exact duplicate for training redundancy (the
  annotation truly repeats).

Factor collisions are the only opt-in projection. Pass `duplicate_factors=[...]`
naming {class}`.Metadata` factors to `evaluate()`. Items are grouped as
`dup_type="factors"` only when every named factor agrees. Factor names form a
conjunction, not alternatives. A pair agreeing on `capture_date` but differing
on `camera_id` is not grouped. Adding a factor narrows existing groups. Items
with unstated factors (null or NaN) are excluded from grouping. Use this option
only with identifying factors, such as capture timestamps, GPS fixes, or source
filenames. Avoid low-cardinality factors describing shared conditions like
`weather=rain`, which belong in {class}`.Balance` and {class}`.Coverage`. When
applicable, factor collision can be the least costly detection signal, because it
runs before either image is decoded: items sharing identifying attributes often
represent duplicate decodes of the same capture.

`methods` says which projection or projections found a group, and `differs_on` says what the other checked projections
concluded. It has three distinct states, and treating any two alike misreads the result: `null` means the axis was not
checked, `[]` means it was checked and the members agreed, and a list of `"content"`, `"annotation"` or both means it was
checked and they disagreed. Reading `null` as agreement overstates how clean the dataset is, and reading `[]` as "not
checked" throws away a real finding. For a divergent annotation pair, {meth}`.DuplicatesOutput.aggregate_by_pair` breaks
the disagreement down (boxes added and removed, labels changed, tracks split) so the review can start from what differs.

### Outliers

{class}`.Outliers` flags images with unusual image statistics (brightness, blur,
contrast, size) relative to the distribution of the dataset. The output includes
per-metric z-scores and which threshold each flagged image exceeded.

The first step with any outlier is to determine whether it is a data quality problem or a
legitimate but unusual sample. Low brightness outliers might be dark operational
images (keep) or corrupted/miscalibrated sensor captures (remove). High blur
might be motion blur in a class where motion blur matters for the task (keep) or
a focus failure (remove).

Systematic outliers are cases where many images from a particular collection
event, location, or sensor appear as outliers together. They can indicate a
collection condition that was not present in the rest of the dataset. Depending
on whether that condition represents a real operational scenario, the
appropriate response is either to collect more data under similar conditions (to
make the unusual condition normal) or to exclude the collection event (if it was
a known calibration or setup error).

Isolated outliers are individual unusual images not associated with a pattern.
They are candidates for manual review. If the image is valid and represents a
real scenario, it may be worth keeping but worth flagging as a hard case. If it
is a processing artifact or error, remove it.

Outliers in evaluation data deserve extra scrutiny. An outlier in the test set
that is unlike anything in the training set can produce a confident wrong
prediction, because the model was never shown anything like it. This is evidence
for expanding the training distribution and is not by itself evidence of model
failure.

### Image statistics

{func}`.image_stats` computes statistics (mean, standard deviation, entropy,
sharpness, and others) for whole images, for bounding boxes, and, with
`channels=`, for named groups of bands, with {class}`.ImageStats` flags
controlling which statistics are calculated. These are diagnostic inputs to
outlier detection and dataset characterization rather than pass/fail outputs on
their own.

When the statistics reveal systematic distributional differences between
conditions (day vs. night, sensor A vs. sensor B, collection campaign 1 vs. 2),
the action is to make those differences visible in your metadata and analyze
them explicitly with {class}`.Balance` and {class}`.Diversity`. A dataset where
two-thirds of the bright images are from one class and two-thirds of the dark
images are from another has a confound between image brightness and class label.
That confound is not visible in aggregate statistics and appears in the
correlation structure that Balance measures.

---

### Label errors and label statistics

Label error detection ({func}`.label_errors`) flags samples whose embedding
geometry is inconsistent with their assigned label, specifically samples that
are closer to a different class than to their own. The `error_rank` output is a
triage list: the highest-ranked samples are the strongest candidates for
mislabeling and should be reviewed first.

The output includes suggested replacement labels derived from rank-weighted
voting over the flagged sample's out-of-class nearest neighbors. Three outcomes
are possible for each flagged sample: a single confident suggestion (vote share
≥ 0.4 with a clear winner), an ambiguous pair (top two candidates within 0.2 of
each other), or no suggestion (neighborhood too noisy to recommend). No
suggestion does not mean the label is correct. It means the neighborhood is
mixed enough that a single replacement cannot be recommended with confidence.
Human review is required in all cases; the suggestion is a starting point, not a
verdict.

The `scores` array provides the raw intra/extra class distance ratio for every
sample, not just those above the threshold. Plotting the score distribution
often reveals whether flagged samples cluster sharply above 1.0 (clean dataset
with a few clear errors) or form a long tail (systematic mislabeling across a
class boundary).

Label statistics ({func}`.label_stats`) should be run before any other analysis
as a basic audit. The `empty_image_indices` field is the most immediately
actionable output: images with no annotations in an object detection dataset can be
a pipeline error, and training on them teaches the model to predict no objects
where objects are present. Verify whether empty images are intentional (background-only images
explicitly included as negatives) or accidental (annotation tool failure or
images dropped from the labeling queue). The `label_counts_per_class` and
`image_counts_per_class` outputs provide the input to class imbalance analysis
and are the prerequisite for {class}`.ClassBalance`.

---

## Dataset bias and coverage findings

### Balance and diversity

{class}`.Balance` measures mutual information (normalized to [0,1]) between
metadata factors and class labels, and between metadata factors themselves. A
high value between a metadata factor and class indicates that a model can use
that factor as a shortcut to predict class without learning the signal of
interest. It does not show that a trained model does so.

The action depends on whether the correlation is removable. Some correlations
are collection artifacts: if all images of class A were collected in summer and
all images of class B in winter, the seasonal metadata factor is spuriously
correlated with class. The fix is to collect more data that breaks the confound:
class A images in winter, class B images in summer. Other correlations are
intrinsic to the task: targets of a certain class tend to appear at certain
sizes or in certain contexts. Those correlations cannot be removed by collecting more data; they can
be acknowledged and accounted for when interpreting model performance on
operational data.

High inter-factor correlation (factor-to-factor rather than factor-to-class)
indicates redundancy in the metadata itself: two factors are measuring the same
underlying variation. This matters when designing metadata collection for future
data: capturing highly correlated factors adds little information. It also matters for
interpreting Parity results, where correlated factors can confound each other.

{class}`.Diversity` measures evenness of sampling across factor values. A low
diversity score means sampling is concentrated in a few values: most images have
the same lighting condition, the same background type, or the same target
aspect. The action is data collection: identify which factor values are
underrepresented and target collection toward them. When collection is not
possible, the low diversity should be documented as a known limitation and
matched against expected operational conditions. If the operational data will
also have low diversity in that factor (for example, operations only in daylight
or only over desert terrain), the training imbalance may not matter. If the operational
distribution is more diverse than the training distribution, the imbalance is a
risk.

### Parity

{class}`.Parity` ⚠️ (experimental) tests each metadata factor for association with the class labels over independent
images or sequences, and reports every combination of a factor level and a class as a cell. See [Parity](Parity.md) for
the method and its assumptions. Act on each cell's `status` and `deficit` (expected minus observed rows):

- `underrepresented` cells are collection candidates: the cell holds reliably fewer rows than independence predicts.
  Rank them by `deficit`. The deficit is measured against independence and not against a mission, and neither it nor the
  p-value measures collection cost or mission value. On grouped data it counts rows, so a deficit of 30 detections may
  be a few crowded images.
- `overrepresented` cells are shortcut evidence. The interpretation is the same as for Balance: decide whether the
  association is a collection artifact (addressable by collecting the under-represented combinations) or an intrinsic
  property of the task (documentable as a limitation).
- `too_thin` cells have too little expected data, or too few independent groups, to judge. Collect more data to judge
  them. A small p-value on a thin cell is still not a finding.
- `no_finding` includes cells that are significant but whose lift is inside the lift band. They stay visible through
  `is_deviant`.

At the factor level, `inconclusive` and `untestable` are never passes, and neither says the factor is independent of the
class. Parity cannot point at a combination the dataset never contains: a level or class that never occurs has no row,
and finding conditions the dataset lacks entirely is a coverage question. Check `group_source` before citing a p-value:
`"declared"` means the caller asserted that every row is independent, and the p-values hold only if that is true.
Dependence between groups, such as consecutive sequences from one flight, is not corrected in any case.

### Coverage and completeness

{class}`.Coverage` identifies regions of the embedding space with no reference
samples nearby, gaps in the feature space where the model will be operating
without having seen similar data during training. {func}`.completeness` measures
the effective dimensionality utilization of the embedding space: whether the
dataset spans the available dimensions or is concentrated in a low-dimensional
subspace.

Coverage gaps can indicate specific underrepresented regions. The
`uncovered_indices` output identifies existing samples nearest to the gaps, the
samples at the frontier of current coverage. These samples are candidates to use
as seeds for targeted collection: find more images that look like them,
or find images that would be neighbors to them in embedding space.

Low completeness (effective dimensionality well below the total embedding
dimensions) means the dataset does not occupy the full representational space.
This can indicate that the dataset is too narrow in its variation: all images
from similar conditions, similar viewpoints, similar backgrounds. Increasing
diversity on the identified low-utilization dimensions requires understanding
what those dimensions correspond to in the embedding model, which is an
interpretation task requiring domain knowledge.

Read completeness alongside the isotropy score returned by the same call
before deciding what to collect. Both divide the same effective dimensionality
$d_\text{eff} = e^H$, completeness by the ambient dimensionality and isotropy by
the numerical rank, so the pair separates two different shortfalls (see
[Completeness and isotropy](DatasetCoverage.md#measuring-coverage-geometry-in-embedding-space)):

- Low completeness, high isotropy: the data occupies a small subspace but fills
  it evenly. The missing variation may be in factors the current collection never
  varied at all. Collect along new axes: new sites, sensors, seasons,
  viewpoints.
- Low completeness, low isotropy: a few directions dominate. Some factor is
  varying much more than the rest, often an incidental one (a single dominant
  background, one camera's color response). Rebalance what you already collect
  before adding axes.
- High completeness: the data spans the embedding dimensions at the population level;
  move to coverage gaps for the region-level question.

Isotropy is also reported per class by {class}`.Coverage`, which is where it is
most actionable: a single class varying along one axis is a collection gap you
can name, while a dataset-level score is not. That column is null, not zero, for
classes with fewer samples than the embedding has dimensions.

Both metrics are contingent on the quality of the embedding. Coverage gaps and
completeness scores are only as meaningful as the embedding model is
discriminative for your task. See the [Embeddings](Embeddings.md) concept page
for guidance on embedding selection.

---

## Prioritization: acting on redundancy and coverage together

{class}`.Prioritize` ranks samples for selection. It returns a ranked list of sample indices that can be used to
build a representative subset or to choose which unlabeled samples to collect and annotate next.

### What Prioritize ranks

Prioritize ranks samples by their position in embedding space, from prototypical (dense, central, close to neighbors) to
atypical (sparse, peripheral, far from neighbors). Five ranking methods are available, all operating on embeddings:
nearest-neighbor distance (`knn`), distance to a k-means centroid (`kmeans_distance`) or to an HDBSCAN cluster
centroid (`hdbscan_distance`), and cluster-complexity scoring with k-means or HDBSCAN (`kmeans_complexity`,
`hdbscan_complexity`), which samples from each cluster in proportion to its score and mitigates class imbalance without
labels. HDBSCAN suits irregular or variable-density clusters because it needs no predetermined cluster count. The
methods are documented on {class}`.Prioritize`.

### Selecting a policy

The `PrioritizeOutput` returned by `evaluate()` stores the raw ranking and computes the index order lazily from a
policy, so changing the policy reorders the stored result without re-running the embedding or the ranking. The
`difficulty` policy orders samples by their score, easy-first or hard-first. Easy-first suits a small dataset whose model
must learn basic concepts before it sees hard cases. Hard-first tends to produce better models than easy-first for
moderate-sized datasets, possibly because hard samples lie near the decision boundary and not in the cluster core.
Neither consistently outperforms random decimation on clean, well-balanced image datasets. The `stratified` policy bins
the score range and draws uniformly from each bin, which avoids oversampling the dense, redundant core while not
ignoring prototypical samples. In DataEval's internal comparisons it was the most consistent policy for downstream model
improvement. The `class_balanced` policy keeps priority order within each class while equalizing class representation.
It requires class labels and is most valuable when the initial dataset has extreme class imbalance, where
difficulty-based pruning would itself worsen the imbalance.

The recommended starting point is `stratified` with either `knn` or `kmeans_distance`. In internal comparisons, neither
scoring method consistently outperformed the other across datasets, and both outperformed random decimation on several
datasets.

### Reference-based prioritization for new data

A distinct use case is evaluating new, unlabeled data against an
existing labeled dataset. The `reference` argument is what changes the frame of
the scoring: without one, difficulty is measured against the pool being ranked
itself, and with one, against the reference set instead. In hard-first order the
top-ranked samples are then those most unlike the reference, the candidates for
adding the most new information to the dataset. This addresses labeling budget
allocation: given limited annotation resources, Prioritize with a reference ranks
unlabeled samples by how far they lie from the reference set.

### What Prioritize does not do

Prioritize does not remove samples: it ranks them. The decision about where to
draw the cutoff (how many samples to include in the prioritized subset) is
yours, and it depends on your computational budget, target model performance,
and downstream evaluation requirements. Prioritize provides an ordering based
on embedding-space position; the threshold is a program decision.

Prioritize also does not account for label quality, metadata correctness, or
class distribution in its scoring (unless `class_balanced` policy is used). A
prioritized subset of a dataset with label errors will still contain label
errors. Cleaning the pool and ranking it are separate concerns, addressed by
{class}`.Duplicates` and {class}`.Outliers` rather than by the ranking.

---

## Class balance remediation

{class}`.ClassBalance` is a selection tool, not a diagnostic. It takes a dataset
with class frequency information and returns indices for a class-balanced
subset, using one of two strategies:

`global` samples with probability proportional to the inverse square root of
class frequency: $w_c = \max(1, \sqrt{\alpha / f_c})$, where $f_c$ is the
frequency of class $c$ and $\alpha$ is a scaling factor. This upweights rare
classes without completely equalizing them: it produces a gradient from common
to rare rather than forcing uniform counts.

`interclass` samples equal numbers from each class, completely equalizing class
frequency. Background class is excluded from the count and not drawn from.

Use `global` when you want to reduce imbalance while preserving some of the
original frequency information. Use `interclass` when you need strict balance
for evaluation purposes or when extreme imbalance is creating a known
performance problem.

`ClassBalance` addresses sampling imbalance: it helps you select a balanced
subset from what you have. If the imbalance exists because certain classes are
underrepresented in the dataset (not enough images of that class exist),
`ClassBalance` cannot fix that. Collection imbalance requires collecting more
data for the underrepresented classes.

---

## Performance limits findings

### BER upper and lower bounds

{func}`.ber_mst` and {func}`.ber_knn` return upper and lower bounds on the
Bayes Error Rate, the irreducible classification error given the current
feature representation, and the two bounds point in different directions. The
{func}`.ber_knn` upper bound is an error a nearest-neighbor classifier already
achieves, so an upper bound within your operational error allowance indicates the
requirement is reachable. The lower bound is what suggests a requirement is out
of reach: if it exceeds the allowance, no classifier reading this feature space
is expected to meet the requirement. It is an asymptotic estimate, so treat it as
evidence rather than proof.

If the BER lower bound exceeds the requirement, this does not mean the task is
impossible. It indicates that the requirement is out of reach with the current data and feature
representation. Three levers are available:

1. Better embeddings: if the current feature representation conflates classes
   that should be separable, a better embedding model may achieve lower BER. BER
   is always contingent on the embedding; recomputing with different embeddings
   is a cheap way to check whether the representation is the bottleneck.

2. More discriminative data: if the class overlap is genuine in the current
   feature space because the data does not contain the signal needed to separate
   the classes, additional data of the same type is unlikely to help. Different data,
   such as different sensors, different modalities, or different collection
   conditions, may reduce the irreducible overlap.

3. Task redefinition: if two classes are indistinguishable in the available
   feature space under real operational conditions, the task taxonomy may need
   revision. This is a program-level decision.

If the BER upper and lower bounds are far apart, the estimate is uncertain. The
bounds are wide when the data is small or the embedding is high-dimensional.
Collect more data, especially in regions of the feature space where class
overlap appears high (near decision boundaries), and recompute.

BER applies to classification only. Object detection users: BER and {func}`.uap`
measure classification feasibility without localization error. A favorable BER
result does not guarantee that a detection model will meet its requirements:
localization error is an additional, separate constraint.

### UAP

{func}`.uap` computes the Upper-bound Average Precision over bounding box crops,
treating the problem as classification and removing localization error. The
score comes from one crop classifier, so it shows what that classifier reaches on
correctly localized boxes, not a ceiling on what any detector can achieve: a
better crop classifier, or a detector that uses context the crop leaves out, can
score higher.

A UAP that meets the requirement is evidence that the classification part of the problem
is reachable and leaves headroom to lose to localization error; the gap between
UAP and your requirement is the tolerance budget for localization and
detection-specific factors. A UAP that falls short is a warning sign rather than
a verdict: try a stronger crop classifier or embedding before concluding the
classification problem is out of reach.

### Sufficiency learning curves

{class}`.Sufficiency` fits a power law $f(n) = c \cdot n^{-m} + c_0$ to the error of your
model's learning curve. The three parameters describe different aspects of the curve:

$c_0$ (asymptote) is the most important parameter. It is the error the fitted curve
approaches as $n \to \infty$, so the fitted performance ceiling is $1 - c_0$. If
$1 - c_0$ is below your operational requirement, the fitted curve indicates that
collecting more data of the same type will not close the gap under the current data
distribution and architecture. The appropriate response is a change in the data (different conditions, different
sensors, different label taxonomy) or a change in the model.

$m$ (exponent) governs how quickly performance improves with additional data. A
larger $m$ indicates faster improvement under the fitted curve, so modest data
additions are projected to produce measurable gains. A smaller $m$ indicates the
diminishing returns regime.

`inv_project(target_performance)` returns the number of samples estimated to be
required to reach a target performance level. When this returns -1, the target
exceeds the fitted ceiling $1 - c_0$, and the fitted curve does not reach it at
any data volume. When it returns a finite number, the result is a point estimate
with no confidence interval, so judge it by how well the power law fits the
observed learning curve. The estimate assumes the learning curve continues along
the same trajectory: distribution shift, label errors, or changes in model
architecture can all violate that assumption.

---

## Distribution shift findings

### Drift detection results

All drift detectors return a binary `drifted` flag, a distance and the threshold
it was compared against. The detectors built on a hypothesis test also report a
p-value, {class}`.DriftWasserstein` reports a ratio and
{class}`.DriftDomainClassifier` reports an AUROC. A drift detection is a signal
to investigate, not a signal to immediately retrain.

First response to drift detection: characterize the drift before acting.
{class}`.DriftUnivariate` identifies which features drifted.
{class}`.DriftDomainClassifier` provides feature importances indicating which
features most distinguish the operational batch from the reference. Use this
information to understand what changed: a seasonal shift in lighting, a sensor
hardware change, a change in the operational scenario, or a change in the target
population.

Drift that affects model performance (visible in uncertainty-based drift
detection or in ground-truth performance metrics when labels are available)
warrants retraining or fine-tuning on operational data. If operational data with
ground truth is available, it should be incorporated into the training set.
Prioritize the most novel operational samples for labeling using
{class}`.Prioritize` with the current training set as reference: the hard-first
ranking identifies the operational samples most unlike the training
distribution.

Drift that does not affect model performance (feature distribution changed but
uncertainty-based detection shows no confidence degradation) may not require
retraining. Document the drift and increase monitoring frequency.

Persistent structural drift, where the operational distribution has
systematically departed from the training distribution and is not expected to
return, is a dataset problem, not a monitoring problem. The training reference
needs to be updated to reflect the operational distribution. This is a program
lifecycle decision involving data collection, labeling, and model qualification.

### OOD detection results

OOD detectors return per-sample scores and a binary flag. After a sample is
flagged, the next step is to determine why it is distant from the training
distribution.

Isolated OOD samples in a batch that drift detection did not flag (the batch as
a whole is not shifted, but individual samples are anomalous) are candidates for
human review. They may represent: legitimate novel scenarios the model has never
seen (worth collecting more of), sensor or collection errors (remove), or rare
events that are operationally significant (flag for model attention, consider
oversampling in retraining).

When a high OOD rate in a batch coincides with drift detection, it can indicate that
the distribution has moved into a region the training data did not cover. The
combination of drift detection and OOD scoring provides a more complete picture
than either alone: drift detection says the population has shifted; high OOD
rate says the new distribution is in a sparse region of the training manifold.
This scenario can produce confident wrong predictions and may warrant prompt
retraining.

OOD detection with reconstruction-based methods provides feature-level error
maps that localize where in the image the anomaly is. When per-sample OOD flags
are reviewed, use the error maps to understand whether the anomaly is a
foreground change (new target type, new object configuration) or a background
change (new environmental condition). A foreground change may be more consequential
for model performance than a background change.

---

## Diagnosing findings with metadata

When any DataEval evaluator flags samples, whether as outliers, OOD, drifted, or
mislabeled, the immediate question is why. The flagged indices are a list of
samples; the metadata attached to those samples is often the fastest path to
understanding what they have in common.

DataEval provides two metadata diagnostic functions for this purpose:
{func}`.factor_deviation` and {func}`.factor_predictors`. Both take flagged
sample indices as input and operate on the metadata factors (image-level or
object-level attributes) that were collected alongside the samples.

### Identifying what is unusual about flagged samples

{func}`.factor_deviation` answers the question: for each flagged sample, which
metadata factors deviate most from the reference distribution?

It measures how far each flagged sample sits from the reference median of each factor, scaled separately above and
below the median, and returns the factors of each sample ordered by deviation. The top-ranked factor for a sample is the
metadata dimension that most strongly distinguishes it from the reference.

A practical use: after {class}`.Outliers` flags a set of images, run
`factor_deviation` on the flagged indices against the reference metadata from
the full dataset. If the top factor for most flagged samples is `altitude`, that
suggests the outliers were collected at unusual altitudes. That is actionable
information for both data collection planning and model limitation
documentation.

### Identifying which factors predict flagged samples

{func}`.factor_predictors` answers the question: which metadata factors are most
associated with being flagged?

It treats the flagged/not-flagged binary as a target variable and computes the
normalized mutual information between each metadata factor and that target. The result is a dictionary mapping
each factor name to its normalized mutual information. A score of 0 means the
factor carries no information about which samples were flagged; a score near 1
means the factor is predictive of flagging status.

Unlike `factor_deviation`, which characterizes individual flagged samples,
`factor_predictors` characterizes the flagged set as a whole. It answers: "Is
there a systematic metadata reason why these samples were flagged?" This is most
useful when there are many flagged samples and you want to understand the
population-level pattern rather than inspect each sample individually.

The two compose in one direction. Given the same flagged set,
`factor_predictors` describes the population (illustrative values): `time_of_day` at 0.84 and
`sensor_id` at 0.61 against `altitude` at 0.02 points at collection conditions
rather than at any one image. Then `factor_deviation` says, per flagged sample,
how far that sample sits from the reference on each factor. Population first,
then sample: the second is only interpretable once the first has narrowed which
factors are worth reading.

Mutual information is association, not causation. A high normalized MI (NMI)
score means the factor correlates with being flagged. It does not mean the
factor caused the problem, nor does it mean other factors with lower scores are
irrelevant. An NMI score is only as meaningful as the domain knowledge read
alongside it: what the factors represent, and how the data was collected.

Both functions take a plain mapping of factor name to array rather than a
{class}`.Metadata`, which is also why neither is subject to DataEval's binning:
they read the values as measured. See [Binning](Binning.md) for what that
exempts them from.

## Divergence scores

Where drift detectors return a binary signal, drifted or not, HP divergence
({func}`.divergence_mst`) returns a continuous score between 0 and 1. The two
are complementary: drift detection indicates whether to act; divergence indicates
how far the distributions differ, which is the information needed to calibrate
the urgency and scale of the response.

A divergence score near 0 between training and operational data indicates that
the operational data is close to the training data. Formal drift detection
results should be interpreted in this context: a statistically significant drift
result with low divergence is consistent with a small shift, worth documenting and
monitoring, but unlikely to require immediate retraining.

A divergence score approaching 1 means the two distributions are nearly
separable: the operational data differs substantially from the training data.
Model performance measured on the training data is then likely to be a poor
predictor of operational performance. Data collection, retraining, or escalation
should be considered promptly, depending on the operational stakes.

Tracking divergence over time can be more informative than a single score. A
slowly rising trend (each operational batch slightly more diverged from the
reference than the last) identifies gradual drift that may never trigger a
single-batch hypothesis test but is nonetheless eroding the relevance of the
training distribution. If you are running drift monitoring in production,
logging divergence scores alongside p-values adds trend information that
p-values alone do not provide.

Using divergence to localize drift: when a drift detector fires on a large
batch, run divergence on subsets (by collection date, sensor, geographic region,
or operational condition) to identify which subpopulation is driving the shift.
The subset with the highest divergence against the reference is where to focus
investigation and targeted data collection. Divergence is a score and not a
hypothesis test, so it does not incur the multiple-testing penalty of running
separate drift tests on each subset.

Pre-deployment gap assessment: before a model enters service, run divergence
between the training set and a sample of expected operational data. A high
divergence at this stage, before any monitoring has begun, is evidence that the
training distribution was not representative of the deployment environment. This
is typically the least costly point at which to close the gap: collect more data from the
operational distribution, or document the limitation explicitly in the test
report.

## Keeping results in context

DataEval's diagnostics are snapshots. They characterize the dataset at the time
of analysis. Datasets change: new data is collected, labels are corrected,
splits are revised. Monitoring data changes continuously. Any diagnostic result
that drives a significant decision should be recomputed after the relevant
changes have been made to verify that the action had the expected effect.

An important connection is the one between pre-deployment and operational
findings. BER and UAP results from pre-deployment data evaluation give estimated
performance bounds. Sufficiency curves give projected trajectories. When
operational monitoring detects drift or OOD conditions, those pre-deployment
baselines provide the context for interpreting whether the operational change is
within the expected envelope or threatens the estimated performance bounds.

## Related concept pages

- [Data integrity](DataIntegrity.md): what the cleaning, label error, and label
  statistics diagnostics measure
- [Clustering](Clustering.md): the algorithm underlying cluster-based
  Duplicates, Outliers, label_errors, and Prioritize
- [Dataset bias](DatasetBias.md) and [Dataset coverage](DatasetCoverage.md): what the bias and coverage
  diagnostics measure
- [Performance limits](PerformanceLimits.md) and [Dataset sufficiency](DatasetSufficiency.md): what BER, UAP,
  Feasibility, and Sufficiency tell you about achievability
- [Distribution shift](DistributionShift.md): what drift and OOD detection
  measure and how detectors work
- [Divergence](Divergence.md): the quantitative distance metric covered in the
  divergence scores section above
- [Embeddings](Embeddings.md): the representation that most DataEval evaluators
  depend on

## See this in practice

### How-to guides

- [Identify duplicates](../notebooks/h2_deduplicate.py)
- [Run clustering analysis](../notebooks/h2_cluster_analysis.py)
- [Measure dataset sufficiency for image classification](../notebooks/h2_measure_ic_sufficiency.py)
- [Measure train and test dataset divergence](../notebooks/h2_measure_divergence.py)

### Tutorials

- [Clean a dataset](../notebooks/tt_clean_dataset.py): finding and
  handling duplicates and outliers
- [Identify bias and correlations](../notebooks/tt_identify_bias.py):
  acting on balance and diversity findings
- [Assess an unlabeled data space](../notebooks/tt_assess_data_space.py):
  coverage gaps and embedding-space decisions
- [Identify gaps in a labeled dataset](../notebooks/tt_identify_dataset_gaps.py):
  choosing a fix for each coverage gap
- [Assess whether a classification requirement is reachable](../notebooks/tt_assess_ic_feasibility.py):
  responding to a feasibility determination
- [Monitor shifts in operational data](../notebooks/tt_monitor_shift.py):
  responding to drift detection
- [Identify out-of-distribution samples](../notebooks/tt_identify_ood_samples.py):
  responding to OOD detection
