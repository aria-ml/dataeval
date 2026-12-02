# Migration

Version-to-version upgrade guides. Each one covers what changed for existing code, what to
change now, and what disappears in the following release.

DataEval retires a deprecated API one minor release after deprecating it, so a guide's
"removed in" notes are the deadline for migrating off it.

:::{toctree}
:hidden:

v1.3
v1.2
v1.1
:::

:::{list-table}
:widths: 20 80
:header-rows: 0

- - [](v1.3.md)
  - v1.2 to v1.3: experimental blur statistics for `image_stats` (`ImageStats.BLUR`) and `video_stats`
    (`VideoStats.BLUR`), and `Resize`, `SelectChannels("gray")` and `TorchvisionTransform` declare the image ones as
    invalidated. Spatial statistics (`ImageStats.SPATIAL`) compare a box with its neighbors, and context statistics
    (`ImageStats.CONTEXT`) read the intensity of the pixels around a box and how far the box stands from it. A
    saturation statistic (`ImageStats.PIXEL_SATURATED_FRACTION`, in `PIXEL`) reports the share of values at a clipping
    endpoint, so the default image statistics gain a column, and `DetectionCrops` declares it invalidated too.
    Experimental color statistics (`ImageStats.COLOR`, in `ALL`) measure lightness, chroma and hue from channels you
    declare are sRGB. Noise statistics (`ImageStats.NOISE`, in `ALL`) estimate the noise from the pixels alone, and
    `Resize`, `SelectChannels("gray")` and `DetectionCrops` declare them invalidated. A dataset can declare each image's
    `value_range` in its metadata. `Duplicates` searches videos with long static stretches for shared segments with
    experimental `hash_neighbors` arguments `partition` and `k`, and a `segment_neighbors` option. An experimental
    `frame_stats` measures the time between frames and exact repeats, `track_stats` returns two more columns, the
    longest gap and the net heading of a track, an experimental `track_steps` measures the step each detection takes
    from where its track was last seen, an experimental `track_path_stats` measures how far, and in which direction,
    the embeddings of each track travel, and an experimental `track_switches` flags where two tracks may have exchanged
    identities. An experimental `View(record_reads=True)` lets `Metadata` reuse what an earlier
    pass read. An experimental `set_load_threads` loads dataset items in several threads wherever DataEval
    reads a whole dataset. An experimental `Embeddings.compute_multi` computes several
    extractors' embeddings from one read of a dataset, and an experimental `TorchLayers` reads several layers of one
    torch model in one forward pass for it. An experimental `noise_pca` estimates each channel's noise from the
    covariance of its 7x7 patches. What v1.2 deprecated for removal in v1.3 is removed: `compute_ratios`,
    `SourceIndex.target` and `Relabel`'s `reduce_detection_scores`.
- - [](v1.2.md)
  - v1.1 to v1.2: the removal of everything v1.1 deprecated (metadata level shims, the
    `selection` module, `per_channel` and the renamed preprocessing helpers, the
    `is_discrete` protocol fallback, `discrete_features` and
    `ClassifierUncertaintyExtractor`), and `SourceIndex` becomes an address:
    `SourceIndex.target` is renamed `key` and its third field becomes `level`.
- - [](v1.1.md)
  - v1.0 to v1.1: metadata levels, `View` and operations, image statistic scales, and
    chance-corrected `Balance`. Everything deprecated here is removed in v1.2.0.
:::
