<!-- markdownlint-disable MD051 -->

# Dataset bias

```{toctree}
:hidden:

DatasetBiasMeasures
```

This page explains how DataEval checks a dataset for bias. It works from the class label on each image and from the
**metadata**, the facts recorded with each image, such as the sensor, the weather or the time of day. Each recorded fact
is a **factor**. DataEval keeps the metadata as a table. Each **row** holds the factors of one image, or of one object
marked in an image, depending on the level it is read at (see [Metadata levels](MetadataLevels.md)). The page covers
whether a factor goes along with the class label and whether the images are spread evenly across a factor's values. It
also covers how to test that link and how to correct an uneven mix of classes, and it says what each result shows and
what it does not.

These results describe how the dataset itself was sampled. On their own, they do not show that the dataset matches the
**conditions of use**, the places and situations where the model will run. The person doing the work defines those
conditions.

Checking whether a dataset is ready looks at five properties of the factors it records. Each is judged against the
conditions of use, and none is an ideal that every dataset must meet.

- Balanced: class labels do not depend on the factors, so no condition, sensor or setting is tied to one class. This is
  a reference point and not a rule. A link that also exists in the conditions of use is not, by itself, a sign of bias.
- Covered: the images leave no gap that the model will meet in use but did not see in training. DataEval checks this
  in the **embeddings** of the images, the lists of numbers a model makes from them (see [Embeddings](Embeddings.md)).
- Complete: the embeddings spread across all the dimensions available to them. The images are not so alike that, in
  effect, they fill only a few of those dimensions.
- Representative: the mix of images matches the conditions of use. The conditions in the dataset, how often each one
  appears and the settings it shows match what the model will meet once it is put to use.
- Relevant: every image belongs to the problem. The dataset holds no images from outside it and no images credited to
  the wrong collection or sensor. It also holds no traces of the labeling process that create class patterns the model
  should not learn.

The tools on this page check the first property. {class}`.Balance` and {class}`.Diversity` check whether the dataset is
balanced, and [Parity](Parity.md) tests it for each factor value and class. [Dataset coverage](DatasetCoverage.md)
describes the tools that check whether a dataset is covered and complete. No tool on either page measures whether a
dataset is representative or relevant. Those are judged by combining the metadata results with what the person doing
the work knows about the conditions of use.

## What dataset bias is

**Dataset bias** happens when something systematic about how data was collected or labeled pulls the training data away
from the conditions of use. It counts as bias when that gap can make a model work worse there.

Bias is systematic and not random. Random noise in a large dataset tends to cancel out, but bias pushes the boundaries a
model draws between classes in a consistent direction. A model trained on biased data can do well on data like
its training set and badly on data that is different.

Bias can enter the data in three places. [Dataset bias measures](DatasetBiasMeasures.md#kinds-of-bias-in-the-literature)
gives the names the literature uses for them.

The way data is collected can systematically favor some conditions over others. A dataset gathered at one test site,
with one sensor or in one time window can hold too many images of those conditions and too few of everything else. The
cause is what was collected, not a mistake in the labels. [Torralba & Efros (2011)](#ref4) showed this in widely used
public datasets that researchers compare models on. Models trained on one dataset did well on it but poorly on others.
This fits the idea that the collection conditions act as a hidden cause that the model learns to use.

Some classes, conditions or groups can have too few images. This can follow from sampling choices, and it can also
happen when the sampling itself was done correctly. The target may be rare, collection may have been limited, or gaps in
what seemed worth collecting may never have been noticed. A dataset sampled correctly from whatever data was easy to get
can still fail to match the conditions of use.

[Fabbrizzi et al. (2022)](#ref1) review the kinds of gaps found in image
datasets and show how often they appear, even in widely used public datasets. [Merler et al. (2019)](#ref3) illustrate
the effect
in face recognition, where gaps between groups of people led to systematic differences in how well the system worked.
Overall accuracy numbers can hide those differences.

The labeling process can make systematic mistakes. The people who label images may label inconsistently across classes,
between labelers or across conditions. Some classes may be labeled more carefully than others. Labelers may also
disagree more as a factor changes, for example with the time of day, the image quality or the object size. The model can
then learn the labeling habits instead of what is in the images.

Any of these, alone or together, can lead a model to learn a **shortcut**. A shortcut is a link in the training data
that predicts the class without being the thing the model should learn. Suppose a factor such as the background, the
sensor, the weather or the time of day goes along with one class in the training data. The model can then score well in
training by learning that link instead of the feature it should learn. [Geirhos et al. (2020)](#ref2) describe this
problem in computer vision, with the example of a model that labels a cow by finding grass and not the animal. Real
datasets can hold similar shortcuts. A model that finds targets may learn the sensor as a stand-in for the target class,
or it may work well only in the lighting of the original collection.

## Five questions about factors and classes

A look at the factors a dataset records answers one of five questions. The table gives each question and the tool that
answers it.

:::{list-table}
:widths: 24 76
:header-rows: 1

- - Question
  - Where it is answered
- - Class link: does a factor tell you the class?
  - The `balance` table of {class}`.Balance` scores each factor against the class label. {class}`.Parity` ⚠️ tests each
    factor, and each pairing of a factor value with a class.
- - Sampling within a class: inside one class, are the factor's values spread evenly?
  - The `classwise` tables of Balance and {class}`.Diversity`, and the cells of Parity.
- - Mismatch with use: do the dataset's factors match the conditions of use?
  - None of these tools. They read one dataset, and the comparison needs values from the conditions of use. See
    [Distribution shift](DistributionShift.md).
- - Shared links: is a factor's link with the class shared with another factor?
  - The `factors` table of Balance scores each pair of factors. It does not say which of two linked factors the class
    depends on.
- - Missing values: is a factor unrecorded for some rows, and does that follow the class?
  - Binning cuts a number factor into ranges called bins, and a missing value gets a bin of its own. Missing values that
    follow the class therefore show up as a link with that bin. See
    [Missing values get a bin with a position but no meaning](Binning.md#missing-values-get-a-bin-with-a-position-but-no-meaning).

:::

## Measuring bias: mutual information and evenness

{class}`.Balance` and {class}`.Diversity` look for bias in the metadata. Balance checks whether the class labels depend
on the factors. Diversity measures how evenly the images are spread across each factor's values. The formulas, the
correction for chance and the two ways of reading a factor are in [Dataset bias measures](DatasetBiasMeasures.md).

### How Balance scores a factor

Balance scores the link between the class label and each factor with **mutual information**, which it reports in the
`mi_value` column. Mutual information measures how much the value of a factor reveals about the class. Balance scales it
to run from 0 to 1. A score near 0 means the factor reveals almost nothing about the class. A score near 1 means the
factor reveals most of what the class label carries.

```{figure} ../_static/images/concepts/bias/balance.svg
---
alt: >-
  Two panels of stacked bars showing the share of car, truck and person images at each factor value, for 90
  constructed images. Time of day, mi_value 0.00: day 11 cars, 9 trucks, 10 people; dusk 10, 11, 9; night 9, 10, 11.
  Location, mi_value 0.47: highway 6 cars, 24 trucks, 0 people; street 21, 6, 4; sidewalk 3, 0, 26.
---

How Balance scores a factor against the class. On the left, every time of day holds about the same mix of cars, trucks
and people, and the score is 0.00. On the right, location goes along with the class: trucks are mostly on the highway,
cars on the street and people on the sidewalk, and the score is 0.47. The data is constructed.
```

Balance measures every factor against nearly the same yardstick, what the class label itself carries. That makes the
scores of different factors comparable, so they can be read as a ranking. The Limitations section says where the
ranking holds best.

Balance reads a factor in one of two ways. **Codes** are the bin numbers and category numbers. For a factor read as
codes, Balance counts how often each class goes with each code. **Values** are the numbers as measured. For a factor
read as values, Balance uses an **estimator**, a method that works from the distances between nearby values and needs no
bins. The `scored_as` column of the `factors` table records which way each pair was read. The `factor_source` parameter
chooses the way, and the {class}`.Balance` reference gives its rule. [Choosing bin
edges](BinEdges.md#binning-reaches-the-three-outputs-differently) compares the results.

For a factor read as codes, Balance also **corrects for chance**. Counts can show a link by luck, and the more values a
factor has, the more room luck has. Without the correction, an identifier column with a different value on every image
could outrank a real effect. With it, an unrelated factor scores near zero however many values it has, and an
informative factor's score changes little. A factor read as values is not corrected for chance.

Balance scores each factor in two ways. The `balance` table compares the factor with the class labels across the whole
dataset. The `classwise` table compares the factor with each class on its own, which finds a factor tied to one class
but not the others. A factor like time of day might score low overall and still be tied to one rare class whose images
were all taken at dawn.

Balance also scores each pair of factors, in its `factors` table. Two factors that are closely linked, such as a place
and a sensor that almost always go together, carry the same information twice. That makes it harder to read the effect
of each factor on its own. The class scores and the factor-pair scores are measured against different yardsticks, so
compare scores within one table and not between tables.

### How Diversity scores a factor

{class}`.Diversity` looks at each factor on its own, without the class labels. Where Balance asks whether the class
label goes along with a factor, Diversity asks whether the images are spread evenly across a factor's values. It reports
a score from 0 to 1 in the `diversity_value` column. The score is 1 when the images are spread evenly over the values
and 0 when all of them share one value.

Diversity offers two scores, both borrowed from ecology, where they measure the variety of living things. The default,
`method="simpson"`, is the **Simpson index**, which reacts more to values that hold most of the images. The other,
`method="shannon"`, is the **Shannon index**, which weighs all values more equally. The Simpson index is rescaled so
that factors with different numbers of values can be compared.

```{figure} ../_static/images/concepts/bias/diversity.svg
---
alt: >-
  Two bar charts of image counts per value, for 90 constructed images. Camera, Simpson index 0.98: A 34, B 30, C 26.
  Weather, Simpson index 0.17: clear 72, cloudy 10, rain 5, fog 3.
---

How Diversity scores how evenly a factor's values are filled. The three cameras took about the same number of images,
and the Simpson index is 0.98. Almost all images were taken in clear weather, and the index is 0.17. The data is
constructed.
```

Diversity scores each factor across the whole dataset, in its `factors` table, and within each class, in its `classwise`
table. A low score for one class and one factor can point to bias in how that class was collected. An example is a
dataset whose aircraft images were all taken at the same place.

## Testing the link with Parity

{class}`.Parity` ⚠️ tests the link between a factor and the class that Balance measures. It tests each factor against
the class labels. It also looks at each pairing of a factor value and a class, called a **cell**. For each cell, it
tests whether the cell holds more or fewer rows than it would if the two were unrelated. Its results come with
**p-values**. A p-value says how surprising a result would be by chance alone. Parity's p-values allow for rows that
come grouped in images or videos.

Its `underrepresented` cells are candidates for collecting more data, and its `overrepresented` cells point to possible
shortcuts. It does not measure coverage. The [Parity](Parity.md) page describes the method, what it assumes and how its
error rates were checked.

## Correcting for imbalance: ClassBalance

{class}`.ClassBalance` picks images from a dataset and measures nothing. Once Balance or Diversity has shown that the
classes are uneven, `ClassBalance` builds a rebalanced subset for training or testing without collecting new data.

It has two methods. The `"global"` method picks images at random, favoring the images of rarer classes. Rarer classes
are picked more often, and common classes can still appear. It can pick the same image more than once. At its default of
1 and above, `oversample_factor` has no effect, and a value small enough moves the picks back toward the dataset's own
mix of classes. The `"interclass"` method picks the same number of images from each class, whatever their original
counts. It fits when the classes must be exactly equal, as when building a balanced test set. In an uneven dataset,
though, it has to pick some images of the smaller classes more than once.

When one image holds several classes, as when each object in an image has its own label, its weight combines the weights
of its classes. The `aggregation_func` parameter of {class}`.ClassBalance` chooses how.

A rebalanced subset does different things for training and for testing. For training, it changes the mix of classes the
model learns from. For testing, the class counts set how common each class is, and accuracy and similar scores
depend on that. A score computed without weights on a rebalanced test set measures performance on the rebalanced
mix, not on the mix of the conditions of use. Weight the score back to the class shares of the conditions of use, or
state which mix the score describes. The make-up and the weights of a test set belong to the test plan.

## Reading the results

Each score describes the dataset's own numbers. None of them compares the dataset with the conditions of use, so none of
them shows that a dataset is biased or unrepresentative in that sense.

- The `mi_value` of Balance measures how strongly a factor and the class go together. A value near 1 means the factor
  accounts for much of what the class label carries, and a value near 0 means the two are nearly unrelated. The value
  shows a link. It does not show that the link is a flaw, that one causes the other or that a trained model uses it.
- The `diversity_value` of Diversity measures how evenly the images are spread over a factor's values. A low value means
  they bunch up in a few values. Whether that differs from the conditions of use depends on those conditions, which
  Diversity does not measure.

To decide what to do after checking for bias, see [Dataset bias and coverage
findings](ActingOnResults.md#dataset-bias-and-coverage-findings) in Acting on results.

## Limitations

When Balance scores a factor read as values, the score can change from run to run. Fixing the random seed, the
starting number for its random steps, stops that. The [Set the seed](../notebooks/h2_configure_defaults.py#set-the-seed)
section of a how-to shows how. Scores between the class and a factor read as codes, and between two factors both read
as codes, come from counts and do not depend on the seed.

The estimator for values looks at each value's nearest neighbors, and `num_neighbors` sets how many. With more
neighbors, the estimate varies less from one sample of images to the next. A `num_neighbors` that is large compared
with the number of rows pushes the score of a factor linked to the class too high.

The correction for chance grows with the number of values a factor has. A factor with very many values therefore scores
lower than it would without the correction. The ranking holds best between factors with a similar number of values. A
factor that takes only one value scores 0. Over a number factor that was cut into bins, the Diversity score measures
the binning as much as the data.

Balance and Diversity measure the risk of shortcuts and of uneven sampling, not whether a trained model has learned a
shortcut. A high `mi_value` between a factor and the class is a reason to look closer, not a promise that the model will
use the link. A low `mi_value` does not rule out shortcuts that work at a finer level of detail than the recorded
metadata.

Rows are not independent of each other. Balance and Diversity count each row as one separate example. When the table
has a row for each object, a factor recorded once per image is copied onto each object in that image. Images with more
objects then count more. Reading the factor at the level it was recorded at, with {meth}`.Metadata.at`, removes that
weighting (see [Propagation](MetadataLevels.md#propagation-values-move-down-never-up)).

In a video, a **track** is one object followed across frames. The rows of one track share an object, its scene and
usually its class, so they carry less information than their number suggests. Balance adjusts its correction for
chance when a factor recorded once per image or video is copied onto many rows. Parity groups the rows of each image or
video (see [Why rows are not independent](Parity.md#why-rows-are-not-independent)).

Scores from two datasets can be compared only when both were cut at the same bin edges. Otherwise each dataset sets its
own edges from its own values. Pass the first dataset's {meth}`.Metadata.encoding` mapping, or the description that
{meth}`.Metadata.export_encoding` writes, as `encoding=` to the second dataset. The `encoding_digest` of a result
identifies how its factors were cut, so two results with the same digest were encoded the same way. See [Control and
reuse a factor's binning](../notebooks/h2_control_factor_binning.py).

Parity is experimental. Its p-values assume that groups of rows are independent. They also need enough independent
groups at each factor value, which Parity reports in its `effective_groups` column. See [Assumptions and their
limits](Parity.md#assumptions-and-their-limits).

## When to use it

Run Balance and Diversity on any dataset before training starts, as long as it has metadata. They help most when the
dataset was built from many different collection events or merged from several sources, since those can create
systematic links between the metadata and the classes. They also help before you split the data into training,
validation and test sets, because a good split needs the metadata to look alike across the sets.

Use Parity when you need to know where a factor and the class stop being unrelated, cell by cell, with p-values that
allow for grouped rows. See [When to use it](Parity.md#when-to-use-it) on the Parity page.

ClassBalance fixes a problem and does not find one. Use it after Balance or Diversity has found an imbalance, to build a
training or test subset that corrects it.

## The mathematics behind it

[Dataset bias measures](DatasetBiasMeasures.md) gives the formulas behind Balance and Diversity. It covers the kinds of
bias that research names and how mutual information becomes a score from 0 to 1. It also covers the correction for
chance, the estimators, the Simpson and Shannon indices and the assumptions behind each formula.

## Related concept pages

- [Parity](Parity.md): the test of the link between a factor and the class, with results for each factor value and
  class
- [Binning](Binning.md): Balance, Diversity and Parity all read binned factors,
  so the cut points decide what these evaluators can see
- [Dataset coverage](DatasetCoverage.md): coverage and completeness in the embedding space
- [Data integrity](DataIntegrity.md): quality problems in single images, as opposed to bias across the dataset
- [Performance limits](PerformanceLimits.md): when bias problems have been
  addressed but performance is still bounded by the task itself
- [Acting on results](ActingOnResults.md): how bias findings map to decisions and actions

## See this in practice

### How-to guides

- [Add intrinsic factors to Metadata](../notebooks/h2_add_intrinsic_factors.py)
- [Find crowded, truncated and conflicting annotations](../notebooks/h2_find_annotation_review_candidates.py)
- [Measure label independence](../notebooks/h2_measure_label_independence.py)
- [Configure global DataEval defaults](../notebooks/h2_configure_defaults.py)
- [Build a MetadataLike object from a DataFrame](../notebooks/h2_metadata_from_dataframe.py)
- [Build dataset views with View and Operation](../notebooks/h2_build_dataset_views.py)

### Tutorials

- [Identify bias and correlations](../notebooks/tt_identify_bias.py): end-to-end
  walkthrough of balance and diversity analysis on a realistic dataset

## References

1. [Fabbrizzi, S., Papadopoulos, S., Ntoutsi, E., & Kompatsiaris, I. (2022). A
   survey on bias in visual datasets. *Computer Vision and Image Understanding*,
   223, 103552. [paper](https://doi.org/10.1016/j.cviu.2022.103552)]{#ref1}

2. [Geirhos, R., Jacobsen, J.-H., Michaelis, C., Zemel, R., Brendel, W., Bethge,
   M., & Wichmann, F. A. (2020). Shortcut learning in deep neural networks.
   *Nature Machine Intelligence*, 2(11), 665–673.
   [paper](https://arxiv.org/abs/2004.07780)]{#ref2}

3. [Merler, M., Ratha, N., Feris, R. S., & Smith, J. R. (2019). Diversity in
   faces. *arXiv preprint arXiv:1901.10436*.
   [paper](https://arxiv.org/abs/1901.10436)]{#ref3}

4. [Torralba, A., & Efros, A. A. (2011). Unbiased look at dataset bias. In
   *Proceedings of the IEEE Conference on Computer Vision and Pattern
   Recognition* (pp. 1521–1528).
   [paper](https://ieeexplore.ieee.org/document/5995347)]{#ref4}
