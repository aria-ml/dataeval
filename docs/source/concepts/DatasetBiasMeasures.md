<!-- markdownlint-disable MD051 -->

# Dataset bias measures

[Dataset bias](DatasetBias.md) explains in words what {class}`.Balance` and {class}`.Diversity` measure and how to
read their results. The definitions, the normalizations and the estimators behind them follow.

## Kinds of bias in the literature

[Friedman & Nissenbaum (1996)](#ref1) grouped bias into pre-existing bias (inherited from social or institutional
practice), technical bias (introduced by design choices in the system) and emergent bias (arising from deployment in a
context the system was not designed for). That framework describes the origins of bias. DataEval's pages use a
distinction based on where in the data pipeline the bias entered:

- **Sampling bias** arises when the mechanism of data collection systematically favors certain conditions over others.
- **Representation bias** is the distributional consequence of sampling choices. It is treated separately because it
  can arise without any flawed sampling mechanism, for example when the target phenomenon is rare.
- **Label bias** arises when the annotation process introduces systematic errors, for example when annotator
  disagreement correlates with a metadata factor.

Any of the three can produce **shortcut learning**, in which a model reaches a low training loss by learning a
metadata correlation in place of the intended feature. [Dataset bias](DatasetBias.md#what-dataset-bias-is) gives the
examples, and the studies behind them.

## Mutual information

{class}`.Balance` measures the statistical dependence between the class label and a metadata factor, or between two
metadata factors, with {term}`mutual information (MI) <Mutual Information (MI)>`. Mutual information quantifies how
much knowing one variable reduces uncertainty about another:

$$I(Y; M) = \sum_{y, m} P(Y=y, M=m) \log \frac{P(Y=y, M=m)}{P(Y=y)\, P(M=m)}$$

where $Y$ is the class label (or the second metadata factor) and $M$ is a metadata factor. When $Y$ and $M$ are
independent, $I(Y; M) = 0$. When knowing $M$ completely determines $Y$, $I(Y; M)$ equals the entropy $H(Y)$ of $Y$.

## Normalized mutual information between two factors

Raw MI values are difficult to interpret, so DataEval reports a value between 0 and 1 in the `mi_value` column.
Between two metadata factors, the `scored_as` column of the `factors` table names the regime that produced it. Each
factor is read either as codes (bin and category indices) or as measured values (see
[Estimators for codes and for measured values](#estimators-for-codes-and-for-measured-values)).

- `"table"`: both factors are read as codes, and at least one has an alphabet of its own (categories, or discrete
  values that were not binned). The pair is tabulated, corrected for chance and divided by the most it could share
  after the same correction:

  $$I_\text{norm}(M_1; M_2) = \frac{I(M_1; M_2) - \mathbb{E}[I(M_1; M_2)]}{\min_i H(M_i) - \mathbb{E}[I(M_1; M_2)]}$$

  where $H(M_i)$ is the entropy of factor $M_i$, the minimum runs over the factors with an alphabet of their own, and
  $\mathbb{E}[I(M_1; M_2)]$ is the mutual information expected by chance (see the next section). Mutual information
  never exceeds the smaller of two discrete entropies, so the result lies in $[0, 1]$.
- `"linfoot"`: both factors are read as codes and neither has an alphabet of its own, because both were binned, so
  neither entropy is a ceiling the pair cannot exceed. DataEval corrects for chance and applies the Linfoot
  transformation to the corrected value and to the most the pair could share:

  $$I_\text{norm}(M_1; M_2) = \frac{1 - e^{-2(I - \mathbb{E}[I])}}{1 - e^{-2(\min(H(M_1), H(M_2)) - \mathbb{E}[I])}}$$

  where $I = I(M_1; M_2)$ in nats. The result is clipped to $[0, 1]$.
- `"estimator"`: at least one factor is read as measured values. The neighbor-based estimate is not corrected for
  chance. It is divided by the entropy of a partner that has an alphabet of its own. When neither has one, DataEval
  reports the Linfoot transformation $1 - e^{-2I}$, which for two jointly normal variables equals the square of their
  correlation coefficient ([Linfoot, 1957](#ref5)).

## Normalization against the class label and the correction for chance

Between the class label and a factor, the question is directed: how much of the class label does this factor account
for? Every factor is measured against one common denominator, the class label's own entropy, after a correction for
chance:

$$I_\text{norm}(Y; M) = \frac{I(Y; M) - \mathbb{E}[I(Y; M)]}{H(Y) - \mathbb{E}[I(Y; M)]}$$

where $\mathbb{E}[I(Y; M)]$ is the mutual information expected under a random assignment that holds the same margins.
The formula applies to a factor read as codes. A factor read as measured values is divided by the class entropy
without the correction.

Dividing every factor by the same class entropy makes the values comparable to each other, so the result can be read
as a ranking of the factors. Dividing each factor by its own entropy instead would reward a factor for having few
categories rather than for being informative. A coarse grouping of the class label reaches 1.0 under the minimum while
accounting for only a fraction of what the class label conveys, and it would outrank a factor that explains more.

The correction is subtracted from the denominator as well, and it grows with a factor's cardinality, so the denominator
is not identical across factors. The effect is small over the range a binned factor occupies and grows from there. The
ranking therefore holds between factors of comparable width, and a very wide factor receives a lower score than an
uncorrected measure would give. [Dataset bias](DatasetBias.md#limitations) states this limit.

Subtracting $\mathbb{E}[I(Y; M)]$ corrects for chance. Mutual information estimated from a contingency table grows with
the number of categories even when the two variables are independent: every extra category is another opportunity for
the counts to line up by luck, and with finite data some of them do. Uncorrected, an identifier column that takes a
distinct value per sample can outrank a genuine effect. With the correction, an unrelated factor scores near zero
regardless of its cardinality, and the score of an informative factor changes little. The correction can make the
numerator negative for an unrelated pair, and the reported value is clipped to $[0, 1]$.

Between two metadata factors read as codes, the same correction applies, as the previous section shows. Without it, a
factor binned finely enough can report a correlation with everything it is measured against. [Vinh et al. (2010)](#ref7)
analyze normalization schemes for information-theoretic association measures, including their behavior under chance and
the conditions under which each is most appropriate.

Values close to 1 indicate high dependence, and values close to 0 indicate near-independence. When one variable has
zero entropy (a degenerate factor that takes a single value), DataEval sets the mutual information and its normalized
value to zero.

A class-to-factor value is a share of the class entropy, and an inter-factor value is scored against what the pair
could share. The correction for chance does not put the two on one scale.

## Estimators for codes and for measured values

MI is computed differently for a factor read as codes and for one read as measured values, and {class}`.Balance` can
read either. Codes, which are bin and category indices, are tabulated and corrected for chance. Measured values go to
the neighbor-based estimators of scikit-learn ([Kraskov et al., 2004](#ref4); [Ross, 2014](#ref6)), which need no bins
and are not corrected for chance. `factor_source` selects the reading, and the {class}`.Balance` reference gives the
rule its default applies. The `scored_as` column of `factors` records the regime of each pair, and [Choosing bin
edges](BinEdges.md#binning-reaches-the-three-outputs-differently) compares them.

The neighbor-based estimators take `num_neighbors` neighbors and a random seed. scikit-learn uses the seed to add a
small noise to measured values that breaks ties between equal values, so when values repeat, estimates can differ
between seeds. The variance of the estimate falls as `num_neighbors` grows, but a `num_neighbors` that is large
relative to the sample count inflates the estimate for a factor associated with the class. A score between the class
and a factor read as codes, or between two factors both read as codes, comes from a contingency table and does not
depend on the seed.

DataEval decides whether a numeric factor is continuous with {func}`.is_continuous`, a heuristic that combines three
signals: the uniformity of the spacing between neighboring values, the fraction of exact duplicates, and whether the
distinct values lie on a lattice. Discreteness is a statement about a
factor's support and does not imply that the support is small. A numeric factor that reads as discrete but takes more
distinct values than the sample can fill, such as pixel areas, timestamps or a non-reserved identifier-like column, is
binned as well, against the same budget a histogram would use. Without that, the contingency table would hold more
cells than there are observations to fill them. A non-numeric factor has no line to place edges on, so it keeps one
category per distinct value however many there are. A near-unique string column that is not a reserved identifier is
best dropped from the metadata rather than measured. The reserved identifier of each datum is never a factor.

## Diversity indices

{class}`.Diversity` supports two diversity indices, both drawn from ecological diversity measurement
([Hill, 1973](#ref3); [Heip et al., 1998](#ref2)). The **inverse Simpson index** is:

$$d = \frac{1}{N \sum_i p_i^2}$$

where $p_i$ are the discrete probabilities of each bin and $N$ is the number of unique values. It is linearly rescaled
to $[0, 1]$:

$$d' = \frac{dN - 1}{N - 1}$$

The rescaling removes dependence on $N$, making values comparable across factors with different numbers of
categories.

The **normalized Shannon entropy** is:

$$d = -\frac{1}{\log N}\sum_i p_i \log p_i$$

Both indices reach 1 when samples are uniformly distributed and 0 when all samples belong to a single category. The
Simpson index is more sensitive to dominant categories, and the Shannon index weights all categories more equally. The
default is Simpson. DataEval reports the index in the `diversity_value` column.

## Assumptions

Each assumption below is stated in plain words on [Dataset bias](DatasetBias.md#limitations).

- Each row of the level being read counts as one observation. Rows that share an image, a track or a sequence are not
  independent, and a factor copied onto the detections of an image is weighted by detections per image.
- The neighbor-based estimators assume that `num_neighbors` is small relative to the sample count.
- The correction for chance grows with a factor's cardinality, so it lowers the score of a factor with very many
  values.

The evidence behind each measure is listed in [Validation evidence](../reference/ValidationEvidence.md).

## References

1. [Friedman, B., & Nissenbaum, H. (1996). Bias in computer systems. *ACM
   Transactions on Information Systems*, 14(3), 330–347.]{#ref1}

2. [Heip, C. H. R., Herman, P. M. J., & Soetaert, K. (1998). Indices of
   diversity and evenness. *Océanis*, 24(4), 61–87.]{#ref2}

3. [Hill, M. O. (1973). Diversity and evenness: A unifying notation and its
   consequences. *Ecology*, 54(2), 427–432.]{#ref3}

4. [Kraskov, A., Stögbauer, H., & Grassberger, P. (2004). Estimating mutual
   information. *Physical Review E*, 69(6), 066138.
   [paper](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.69.066138)]{#ref4}

5. [Linfoot, E. H. (1957). An informational measure of correlation.
   *Information and Control*, 1(1), 85–89.
   [paper](https://www.sciencedirect.com/science/article/pii/S001999585790116X)]{#ref5}

6. [Ross, B. C. (2014). Mutual information between discrete and continuous data
   sets. *PLOS ONE*, 9(2), e87357.
   [paper](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0087357)]{#ref6}

7. [Vinh, N. X., Epps, J., & Bailey, J. (2010). Information theoretic measures
   for clusterings comparison: Variants, properties, normalization and
   correction for chance. *Journal of Machine Learning Research*, 11,
   2837–2854. [paper](https://jmlr.org/papers/v11/vinh10a.html)]{#ref7}
