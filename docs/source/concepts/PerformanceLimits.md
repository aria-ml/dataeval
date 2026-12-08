<!-- markdownlint-disable MD051 -->

# Performance limits

```{toctree}
:hidden:

FeasibilityEvidence
```

This page explains how DataEval judges what performance a dataset can support. That is worth knowing before effort goes
into building a model, tuning it or collecting more data. The page starts from a **requirement**, a goal for one
measure of performance, such as agreeing with the label on at least 90% of the images. It covers two questions. Is a
requirement out of reach on this data? And has some model already shown that it can be reached?

{class}`.Feasibility` answers both questions, for requirements that a {class}`.TargetSpec` states. It weighs
two kinds of evidence. Each is a **bound**, a limit on a measure of performance that Feasibility computes from the data.
An **envelope** is an upper bound on what any model in a stated set of models can reach. A **witness** is a lower bound
on what one real, finished model reaches. For each requirement, Feasibility asks whether the evidence shows that it can
be met, rules it out, or does neither. It answers with one of four **determinations**.

Feasibility is experimental and may change in future releases. In this release it covers image and video
**classification**, where a model, called a classifier, sorts each image into one of a set of classes. It also covers
object detection, for one class at a time. In object detection, a model draws a box around each object in an image and
names its class. Tracking datasets, which follow each object from frame to frame, are not supported. This release leaves
out other tasks and some options, and [Feasibility, BER and UAP
methods](FeasibilityEvidence.md#assumptions-and-edge-cases) lists the options.

Two other tools answer parts of the same question. {func}`.ber_mst` and {func}`.ber_knn` estimate the **Bayes error
rate** (BER), the lowest error that any classifier could make on a classification task. {func}`.uap` applies to object
detection. It reports the **upper-bound average precision** (UAP), the score that one classifier reaches on the objects
when every box around an object is in the right place. The [Upper-bound average
precision](#upper-bound-average-precision) section says what that score shows and what it does not.

How much training data a model needs is a separate question. {class}`.Sufficiency` answers it, and
[Dataset sufficiency](DatasetSufficiency.md) describes it.

## Why a requirement can be out of reach

A dataset can limit every model trained on it. When two classes look the same in the images, or when the people who
label the images disagree, no model can agree with the label on every image. The right answer itself is uncertain for
those images. Classes can look the same when sensor noise or limits of resolution make images of different things
alike. The images may also lack the detail that tells the classes apart, as in small, low-resolution thumbnails of
vehicles.

A requirement leaves room for some error: a requirement of 90% accuracy allows an error of 10%. Suppose a lower bound on
the least error that any model reading the same inputs can make is above the allowed error. Then the requirement is out
of reach for every model that the bound covers. A better model that reads the same inputs does not help, and the data or
the requirement has to change. A finding that a requirement is out of reach is as useful as a finding that it can be
met, because it shows which improvements the data cannot support.

Each of these findings can guide a program's decisions, under the assumptions of the method behind it.
[Limits of Feasibility](#limits-of-feasibility), [Limits of BER](#limits-of-ber) and [Limits of UAP](#limits-of-uap)
state them.

## How these tools relate

Performance limits analysis has three tools. Some of them read the **embeddings** of the images. An embedding is a list
of numbers that a model makes to summarize an image (see [Embeddings](Embeddings.md)). Two of them apply to object
detection, where a model is often judged by its **average precision** (AP). AP combines two shares: the share of real
objects that the model finds, and the share of its boxes that are right. It runs from 0 to 1.

| Tool | Question it answers | What it rests on | Can it rule a requirement out? | Can it show a requirement reachable? |
| --- | --- | --- | --- | --- |
| [Bayes error rate](#bayes-error-rate) (BER): `ber_mst`, `ber_knn` | What is the lowest error that any classifier reading this embedding could make? | How often images that sit near each other in the embedding carry different labels | As an estimate: a lower bound above the allowed error indicates that the requirement is out of reach for models that read the embedding (see [Bayes error rate](#bayes-error-rate)) | As an estimate: the upper bound of `ber_knn`, when it is within the allowed error, indicates that the requirement can be reached, and the upper bound of `ber_mst` does not (see [Bayes error rate](#bayes-error-rate)) |
| [Upper-bound average precision](#upper-bound-average-precision) (UAP): `uap` | What AP does one classifier reach on the objects when every box is in the right place? | The scores that one classifier gives the part of each image inside the boxes that the labelers drew | No. A score below the requirement does not rule it out (see [Upper-bound average precision](#upper-bound-average-precision)) | For the classification part only: its score is evidence that a level can be reached (see [Upper-bound average precision](#upper-bound-average-precision)) |
| [Feasibility](#feasibility-envelopes-witnesses-and-determinations) | Is a requirement ruled out, shown reachable, or neither, and what evidence says so? | Envelopes from labels that disagree or, for object detection, from counting the objects in each image, and witnesses from finished models tested on unseen images | Yes, when an envelope is below it, for the models that the envelope covers, at the stated confidence and if the recorded assumptions hold (see [Which models an envelope covers](#which-models-an-envelope-covers)) | Yes, when a witness reaches it, at the stated confidence and if the recorded assumptions hold (see [Two kinds of evidence](#two-kinds-of-evidence)) |

BER and Feasibility both speak to whether a requirement is out of reach. BER uses only the embeddings and the labels,
so it needs little setup. Its lower bound is an estimate that holds in the limit of a very large number of images.
Feasibility takes more setup, and each of its bounds holds at a stated confidence, under assumptions that it records.

In object detection, UAP leaves out finding the objects. Feasibility judges the AP of one class for a model that must
also find them (see [Object detection](#object-detection)).

## Feasibility: envelopes, witnesses and determinations

### Two kinds of evidence

Feasibility compares each requirement, such as at least 90% accuracy, with its envelopes and witnesses.

- If an envelope is below the requirement, no model in the envelope's set of models meets it, under the stated
  assumptions.
- If a witness reaches the requirement, the requirement can be met, because the witness's model meets it, under the
  stated assumptions.

An envelope is like a ceiling over what the models can reach, and a witness is like a floor under what one model has
reached. The picture stops holding in three places. An envelope covers only the models it was built for, as [Which
models an envelope covers](#which-models-an-envelope-covers) explains. A witness can sit above an envelope built for
other models without any contradiction, as [The four determinations](#the-four-determinations) explains. And neither
bound is certain, as [Margins for chance](#margins-for-chance) explains.

### Envelopes from disagreement between labels

For classification, envelopes rest on a mathematical result about labels that disagree. [Feasibility, BER and UAP
methods](FeasibilityEvidence.md#the-consensus-inequality) states it and names its source. Suppose the people who label
the data call one photo a truck 70% of the time and an SUV 30% of the time. If each label is made on its own, without
seeing the others, no model can agree with the labels more than 70% of the time on that photo. The disagreement in the
labels limits every model.

A **panel** is a small set of labels treated as repeated labels of one thing. Its disagreement is the share of its
labels that differ from its most common label. On average, a panel's disagreement is no larger than the smallest error
any model can make. So the average disagreement over many panels, lowered by a safety margin, is a safe low estimate of
that smallest error. One minus that estimate is an envelope on accuracy. A panel of a few labels tends to show less
disagreement than the true amount, so this envelope is safe but can be loose.

#### Repeated labels

When each item in a random sample has several labels, each made on its own, those labels form real panels. Feasibility
takes them through `replicas=`. A real panel describes the item itself, so its envelope covers every model that reads
the item. It covers the most models of any envelope, but the repeated labels have to be collected.

#### Local panels from look-alike images

Most datasets have one label per image, so there is nothing to compare. Feasibility then sorts the images into groups of
similar images, using their embeddings. It forms panels from the labels of several different images in one group.
These are **local panels**.

The labels of a local panel come from different images, so they show the mix of labels across the whole group. The
envelope they give limits only models that give one answer to a whole group of look-alike images. A model that tells
the images in a group apart can beat it. A group that mixes classes the embeddings fail to separate also lowers the
envelope. A low envelope from local panels can therefore describe the grouping more than the data.

### Which models an envelope covers

An envelope bounds one set of models, its **information scope**, which the `bounds` table reports in the
`information_scope` column. The sets nest, from the widest to the narrowest:

1. any model that reads everything the final model may read (`full_input`);
2. models that read only the embeddings (`fixed_representation`);
3. models that give one answer to each whole group of look-alike images (`partition_restricted`).

An envelope from [repeated labels](#repeated-labels) covers the widest set, and one from local panels the narrowest. An
envelope rules a requirement out for its own set and every narrower one, never for a wider one. A requirement is judged
for any model that reads the full input, unless its `scope` names a narrower set. So for classification without
repeated labels or allowances, an envelope from local panels cannot rule out a requirement judged for any model. A
witness can still show that such a requirement is met.

For accuracy on image data only, {class}`.Allowances` can widen an envelope from local panels: `beta` to models that
read the embeddings, and `beta` with `gamma` to any model. These **allowances** are stated limits on how much better a
broader model could do, and each needs a reason from outside the analysis, such as an argument or separate evidence.

### Witnesses from a model tested on unseen items

Feasibility splits the items in half, keeping related items together, such as the frames of one video. Anything it
builds from the data, such as the look-alike groups or its own models, is built from the first half only. The second
half is the **audit**. Every witness, and every envelope from local panels, is computed on the audit. Each independent
item of the audit, or each whole video, is one **unit**.

A **frozen** model is one whose training is finished before it is scored. Feasibility scores a frozen model once on the
audit. Its score there is evidence of how it does on the **population**, all the items that the dataset is a sample of.
A model that had trained on the audit would score too high, in the way that a student who has seen the questions scores
too high on a test. The comparison stops at what can be checked. A student can be asked whether they saw the questions,
but the images a model was trained on may not be known.

For classification with embeddings, Feasibility builds two simple models of its own from the first half, `knn` and
`linear_probe`. Each is frozen once it is built. Feasibility also accepts a user's frozen model through `model=`, or
that model's predictions through `predictions=`. A public model that others trained may have seen these images, so
train the model on items that are not in the dataset.

A witness counts only when its model belongs to the set of models the requirement is judged for. Feasibility's own
models read the embeddings, so their witnesses count for the two wider sets. A user's model may read the whole image, so
its witness counts only for the widest. In this release, no witness counts for the narrowest set, which only an envelope
can decide.

### Margins for chance

Each bound comes from a sample, so it could be off by chance. Feasibility therefore raises each envelope and lowers each
witness by a safety margin, so that the bound holds with high probability, not with certainty. The margin shrinks as the
sample behind a bound grows, so more items give sharper bounds. The gap between a panel's disagreement and the true
smallest error does not shrink with more items. So an envelope from panels can stay loose however much data is added.

Under the recorded assumptions, all the bounds of one call hold together with probability at least 95% by default. This
is the call's stated confidence. Feasibility shares one **error budget** of 5%, set by `alpha`, among the bounds of the
call, so the answers to every requirement can be read together. Put every requirement in one call for that reason. A
call with more bounds gives each one a slightly wider margin.

The 95% covers one call on one audit. Repeating the analysis with a different random split, other embeddings or other
models, or adding items and looking again, and then keeping the best answer spends the budget again. The 95% then no
longer holds for the answer kept. To keep 95% across several such calls, divide the budget equally among the calls.

### The four determinations

Feasibility gives each requirement one of four determinations. A determination is a claim about the population, under
the recorded assumptions.

| Determination | Meaning |
| --- | --- |
| `demonstrated_feasible` | A witness reaches the requirement. A frozen model meets it on the population, at the stated confidence, if the model was trained without the audit items and frozen before it scored them. |
| `infeasible_under_recorded_assumptions` | An envelope that covers the judged set of models is below the requirement. No model in that set meets it on the population, at the stated confidence, if the recorded assumptions hold. |
| `not_ruled_out` | An envelope that covers the judged set of models leaves room for the requirement, and no witness reaches it. This is not evidence that the requirement can be met. |
| `unresolved` | No envelope that covers the judged set of models says anything about the requirement, and no witness reaches it. Or a witness and an envelope conflict. |

The first two determinations settle a requirement, and they are called final. The other two do not settle it, and each
names a **limitation**, the reason the question stays open, which the `limitation` column reports. The figure shows
each determination with the bounds that lead to it.

```{figure} ../_static/images/concepts/feasibility/determinations.svg
---
alt: >-
  Five columns of constructed accuracy bounds, each compared with a dashed requirement line at 90%. Envelopes are
  downward triangles and witnesses upward triangles. Column 1, demonstrated_feasible: a witness at 93%. Column 2,
  infeasible_under_recorded_assumptions: an envelope at 85%. Column 3, not_ruled_out with limitation weak_witness: an
  envelope at 97% and a witness at 80%. Column 4, unresolved with limitation scope_restricted: a hollow envelope at 85%,
  labeled "covers only models that give one answer per group", and a witness at 80%. Column 5, unresolved with
  limitation conflict: an envelope at 85% and a witness at 93%.
---

How bounds turn into a determination for a requirement of 90% accuracy. An envelope, drawn as a downward triangle, is
an upper bound on what a set of models can reach. A witness, drawn as an upward triangle, is a lower bound on what one
model reaches. Compare each mark with the dashed line. A filled envelope covers every model that the requirement is
judged for, the witness's model included. The hollow envelope comes from local panels, so it covers only
the narrowest set of models (see [Which models an envelope covers](#which-models-an-envelope-covers)). The bounds are
constructed, and each determination follows the rules in [Feasibility, BER and UAP
methods](FeasibilityEvidence.md#how-a-determination-is-made).
```

A witness and an envelope contradict each other only when the witness's model is one that the envelope covers. When a
witness is above an envelope that does cover its model, both cannot hold, so Feasibility makes no claim: the requirement
is `unresolved` with the limitation `conflict`. Either a recorded assumption failed, or the call is one of the rare
calls, at most 5% of them by default, in which some bound is wrong by chance. The likely failures are a model trained on
audit items, related items split across both halves, and a model that reads more than the envelope allows.

### Recall at a limit on false alarms

A requirement can name one class and a limit on false alarms, for image classification only. An example is "find at
least 90% of tanks while calling at most 5% of the other vehicles tanks". Feasibility judges the share of tanks found,
the **recall**, together with the share of other vehicles wrongly called tanks, the **false-alarm rate**. Recall alone
would mean nothing, because calling every vehicle a tank finds every tank. A model's witness counts only when the same
model is also shown to stay within the false-alarm limit. Two models that each show one half of the requirement do not
show it met. A witness that does not count supports neither a demonstration nor a conflict.

### Object detection

In object detection the model is called a detector. A box is right when it overlaps a real object of the class closely
enough, by an amount the requirement states in its `iou`. The requirement also states `max_detections`, the most boxes
of the class in one image that the AP counts.

Object detection has no envelope from labels in this release. When some images hold more objects of the class than
`max_detections`, every detector must miss some of them, so counting the objects gives a **capacity envelope**. It
covers every detector at that `max_detections`, and a requirement it rules out needs a larger `max_detections`, which is
a different requirement. Feasibility also takes `max_objects`, a stated limit on how many objects of the class any image
can hold. The largest count seen in the data is only a lower limit for it. A `max_objects` set too low makes the bounds
wrong, and one set too high makes them weaker. A frozen detector gives a witness. Without one, a requirement can be
ruled out by the capacity envelope but never shown to be met.

### How many more items a requirement needs

A bound's estimate is its value before the safety margin. When an envelope's estimate is already below the requirement,
or a witness's estimate already above it, the bound misses only because of its margin. For many such bounds, Feasibility
projects how many units the bound would need to cross the requirement. This is the **suggested minimum**, reported in
the `suggested_minimum` column. It assumes that the scores and error rates seen in this call stay the same at the larger
size, though they are themselves estimates from this sample. So it is a projection and not a promise: a sample of that
size does not ensure that the bound crosses.

For a witness or an envelope from local panels, the minimum counts audit units. The audit is half of the data in this
release, so the whole dataset must hold about twice the minimum for the audit to reach it. In a study of object
detection, a witness computed on a fresh sample of twice its minimum crossed the requirement only about half the time
(see [Validation evidence](../reference/ValidationEvidence.md#performance)).

### What to do about a non-final determination

A final determination has no limitation. A conflict has the limitation `conflict`, whose likely causes [The four
determinations](#the-four-determinations) lists. Any other non-final determination names the first limitation in the
table below that applies. The table also gives the evidence that would address each one.

| `limitation` | What it means | Evidence to collect |
| --- | --- | --- |
| `no_envelope` | No envelope of any kind exists, as in a classification call with only a model or its predictions. For object detection, a requirement whose `max_detections` is at or above `max_objects` has none. | For classification, embeddings for local panels, or repeated labels. For object detection, only a detector's witness can settle the requirement. |
| `scope_restricted` | No envelope covers the judged set of models, but one covers a narrower set (see [Which models an envelope covers](#which-models-an-envelope-covers)). | Repeated labels on a random sample of items; for accuracy on image data, a justified `beta`, or `beta` and `gamma`; or a requirement judged for the narrower set. |
| `missing_bound` | A declared video setting is missing, so an envelope could not be computed. | Declare it: `max_sequence_length`, which the {class}`.Feasibility` reference describes. |
| `envelope_unavailable` | No envelope could be computed, for lack of units or of complete panels. | More independent units. |
| `no_eligible_witness` | No available witness belongs to the judged set of models. | A frozen model from the judged set, or its predictions, on units it was not trained on. For object detection, a frozen detector. Feasibility accepts no witness for the narrowest set in this release (see [Witnesses from a model tested on unseen items](#witnesses-from-a-model-tested-on-unseen-items)). |
| `within_radius` | A bound's estimate is past the requirement, but the bound is not, because of its safety margin. | More independent units (see [How many more items a requirement needs](#how-many-more-items-a-requirement-needs)). |
| `weak_witness` | Every witness that belongs to the judged set falls short: even its estimate misses the requirement. | A stronger model's predictions on units it was not trained on. For AP in classification, a class with no items in the audit needs items of that class instead. |

### Limits of Feasibility

- For classification, a model is right when it agrees with the label. Every claim is about labeled items, labeled under
  the dataset's labeling rules. Unlabeled items are left out, and nothing extends the result to them or to what an image
  really shows. Label the excluded items to extend the result to the whole dataset.
- For object detection, every image counts, images with no labeled objects included.
- How sure each bound is, and why that holds for one call on one audit only, is in [Margins for
  chance](#margins-for-chance).
- DataEval records each bound's assumptions, in the `assumptions` column, and does not verify them. They include:
  - that the embeddings come from a model that did not learn from the audit's labels and was not chosen by them;
  - that a user's model was trained without the audit items and frozen before it scored them;
  - that a user's class decisions, when given, follow a rule fixed before the audit;
  - that a user's model numbers its classes in the dataset's order, unless the model lists its own;
  - that the items with repeated labels are a random sample, and that each of their labels was made on its own under the
    same labeling rules;
  - for video, that each repeated label was made seeing as much of the video as the first label;
  - for video, that the videos and frames with repeated labels are a random sample of all of them;
  - that an allowance holds, since DataEval does not estimate or check one, and every claim of a widened envelope, a
    ruled-out requirement included, holds only if the allowance does;
  - for object detection, that no image holds more objects of the class than `max_objects`.
- A determination depends on the data, the embeddings, the models brought and the evidence collected. Better evidence
  can change it.

### When to use Feasibility

Use Feasibility when a requirement needs a stated confidence behind it. Before model development, it shows whether a
requirement is out of reach, already met or not yet settled, and which evidence would settle it.

Once a model exists, Feasibility can show that a requirement is reachable, with that frozen model as the witness. Such a
demonstration is not an acceptance test of the model, which needs images that nobody has looked at.

Collect repeated labels on a random sample, passed as `replicas=`, when ruling a requirement out matters, for the reason
that [Which models an envelope covers](#which-models-an-envelope-covers) gives. Bring a frozen model trained on other
data when showing that a requirement can be met matters.

## Bayes error rate

No classifier, however large or well tuned, can have a lower error rate on a task than its Bayes error rate. It
belongs to the data and not to any model, since it depends on how the images and their labels go together.

The Bayes error rate can only be estimated. {func}`.ber_mst` and {func}`.ber_knn` estimate it on an embedding, with a
lower bound reported as `lower_bound` and an upper bound reported as `upper_bound`. Both look at which images sit near
each other in the embedding. Images near the border between two classes tend to have neighbors with a different label.
How often neighbors disagree about the label estimates how much the classes overlap near their borders. Where the
classes overlap in the embedding, the lowest error is above zero.

`ber_mst` tends to be steadier on small datasets. `ber_knn` needs a number of neighbors, `k`, for which 5 is the
recommended value, and its bounds change with it. The steps of each function, and the choice of `k`, are in
[Feasibility, BER and UAP methods](FeasibilityEvidence.md#ber-estimation-mst-and-knn-bounds).

The two bounds answer different questions, and each is compared with the error that a requirement allows. The lower
bound estimates the least error that any model reading the embedding can make. If it is above the allowed error, the
estimate indicates that the requirement is out of reach for that embedding. The upper bound of `ber_knn` is the error
that its simple classifier, the vote of the nearest neighbors, already makes. If it is within the allowed error, the
estimate indicates that the requirement can be reached. The upper bound of `ber_mst` is not the error of any
classifier, so it does not show that a requirement can be reached.

When the requirement lies between the two bounds, the bounds do not settle whether it can be reached. The outcome then
depends on the model and its training. The bounds also do not show that a model trained for the task will reach either
of them.

A lower bound above the allowed error applies only to models that read the same embedding. An embedding can lose
information that the image held but cannot add any, so a model that reads the images in another way may do better than
the lower bound.

The lower bound of each function rests on a result that is asymptotic, which means that it holds in the limit of a very
large number of images. So it can be off for a dataset of a fixed size. With an embedding of many numbers per image, a
fixed number of images pushes the lower bound up, so it can overstate the lowest error.

### Limits of BER

The bounds of `ber_mst` and `ber_knn` are only as meaningful as the embedding's ability to show the differences between
classes that matter for the task. An embedding that suits the task poorly can put classes that are easy to tell apart
in the same region, which makes the estimate too high. It can also pull apart classes that are hard to tell apart in
the pixels, which makes the estimate too low. A Bayes error estimate therefore describes the embedding as much as the
data. It gives no sign of whether the embedding suited the task (see [Embeddings](Embeddings.md)).

The gap between the lower and the upper bound can be wide, mostly for small datasets or for embeddings with many
numbers per image. A wide gap means the Bayes error rate could be anywhere in a large range. More images narrow the
bounds.

Images that are not independent of each other can make the bounds unreliable. Near copies of one image and frames from
one video are examples. `ber_knn` takes `groups`, one group id per image, such as the video it came from. With it, the
neighbors of an image come only from other groups. A near copy, or another frame of the same video, is then never
counted as its neighbor. `ber_mst` has no such option, so related images can make both of its bounds unreliable.

The Bayes error rate applies to classification only. It does not judge requirements for tasks that predict a number or
that create images. In object detection, bounds computed on the part of each image inside a box speak only to the
classification part, like UAP, and not to finding the objects.

## Upper-bound average precision

Object detection asks two things about each object: where it is and what it is. Finding where it is means drawing a
box around it, a task called **localization**. Naming its class is a classification task. Programs often judge an
object detection model by its **mean average precision**, the average over the classes of each class's AP.

UAP measures the classification part on its own. It uses the boxes that the people who labeled the data drew around
the objects. The part of the image inside a box, called a **crop**, becomes an image to classify. A **crop
classifier** is a classifier that names the class of a crop. It gives each crop a score for each class. Because every
box is in the right place, the result leaves out errors of localization.

The score of {func}`.uap` is the class-weighted mean of each class's AP. Each class's weight is its share of the crops,
so common classes count more. Mean average precision instead counts every class the same. When some classes have far
more objects than others, UAP can differ from a requirement's mean average precision, even with the same AP for each
class. The method is based on what [Borji & Iranmanesh (2019)](#ref1) call an empirical upper bound, one measured from
data.

The score comes from one crop classifier on boxes in the right place. It is therefore evidence that a level can be
reached for the classification part of the problem. Despite its name, UAP is not an upper bound on what a detector can
reach. A better crop classifier can score higher. So can a detector that uses what lies around the object, which the
crop leaves out. A UAP below the requirement therefore does not rule the requirement out.

UAP is experimental and may change in future releases.

### Limits of UAP

UAP does not read an embedding. It depends on the scores of the crop classifier, and so on an embedding only when the
crop classifier is built on one. UAP also uses only the boxes that the labelers drew, and it takes their labels as
right. Objects without a box are left out of its score.

In object detection, UAP judges nothing beyond the classification score. A program can see a high UAP and still have
localization problems that keep it from meeting its requirement on mean average precision.

## When to use BER and UAP

Run `ber_mst` or `ber_knn` as a low-cost first check on a classification dataset, while judging whether it is ready and
before much is spent on model development. Then turn to Feasibility, as
[When to use Feasibility](#when-to-use-feasibility) describes.

The Bayes error rate also compares versions of a dataset. Suppose new data was collected to make the classes overlap
less. A lower upper bound after the collection is then measured evidence that the classes overlap less in that
embedding.

Use UAP in an object detection program whose requirement is stated as mean average precision. It gives evidence of
what the classification part reaches before a detector is trained. It needs a classifier run on the crops rather than
a full detector, so it typically costs less than training and testing a detector.

## The mathematics behind it

[Feasibility, BER and UAP methods](FeasibilityEvidence.md) gives the rules that turn bounds into determinations, the
error budget and [the basis of each source](FeasibilityEvidence.md#the-basis-of-each-source) of evidence. It then shows
how each bound is built, defines the Bayes error rate, and gives the steps of `ber_mst` and `ber_knn` and the formula of
UAP. The constructions for object detection are in the {class}`.Feasibility` API reference.

## Related concept pages

- [Embeddings](Embeddings.md): the summaries of the images that the look-alike groups, Feasibility's own models,
  `ber_mst` and `ber_knn` read, whose quality affects their results
- [Data integrity](DataIntegrity.md): label errors and sensor corruption can raise the estimated Bayes error rate by
  adding noise at the border between classes, so address them before reading the bounds
- [Dataset bias](DatasetBias.md) and [Dataset coverage](DatasetCoverage.md): poor coverage can raise the Bayes error
  rate on held-out data even when the training data looks easy to separate, and bias can make it higher in the
  conditions of use than on the training set
- [Divergence](Divergence.md): the distance between two datasets, whose estimators come from the same papers as those
  of `ber_mst` and `ber_knn`
- [Acting on results](ActingOnResults.md#performance-limits-findings): what to do with a finding from Feasibility, BER
  or UAP
- [Dataset sufficiency](DatasetSufficiency.md): how performance grows with more training data

## See this in practice

### How-to guides

- [Create embeddings](../notebooks/h2_create_embeddings.py)
- [Embed object detection crops and visualize class clusters](../notebooks/h2_embed_detection_crops.py)

### Tutorials

- [Assess whether a classification requirement is reachable](../notebooks/tt_assess_ic_feasibility.py): accuracy and
  recall requirements on vehicle name, vehicle category and tanks in MilitaryVehicles, the evidence behind each
  determination read as a table and a chart, and how to change a question the evidence cannot answer

## References

1. [Borji, A., & Iranmanesh, S. M. (2019). Empirical upper bound in object detection and more. *arXiv preprint
   arXiv:1911.12451.* [paper](https://arxiv.org/abs/1911.12451)]{#ref1}
