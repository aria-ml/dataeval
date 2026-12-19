# Release and documentation workflow

## Notebook architecture

Notebooks live in `docs/source/notebooks/` as paired `.py` and `.ipynb` files managed by
[jupytext](https://jupytext.readthedocs.io/). The pairing is configured in
`docs/source/notebooks/jupytext.toml`.

- **`.py` files** are the committed source of truth (jupytext percent format)
- **`.ipynb` files** are gitignored and generated locally for editing in VS Code / Jupyter
- **Google Colab** links reference `.ipynb` files stored on `docs-artifacts/*` orphan branches

## Working with notebooks

### Initial setup (after cloning)

```bash
zox run docsync    # generates .ipynb files from .py source
```

### Creating a new notebook

1. Create `docs/source/notebooks/<name>.ipynb` in VS Code or Jupyter
2. Edit cells and run them
3. Run `zox run docsync -- adopt <name>` to generate the `.py` pair
4. Commit only the `.py` file

### Editing an existing notebook

1. Open the `.ipynb` in VS Code or Jupyter
2. Make changes, save
3. Run `zox run docsync` to sync changes back to `.py`
4. Commit the `.py` changes

### Editing scripts directly

1. Edit the `.py` file in any editor
2. Run `zox run docsync` to regenerate the `.ipynb`

### How `docsync` works

`zox run docsync` runs two steps in order:

1. **Orphan detection** -- reports any `.ipynb` without a `.py` pair and leaves it alone
2. **Bidirectional sync** -- `jupytext --sync` updates whichever side is stale based on
   file modification timestamps

Because `.ipynb` files are gitignored, they survive branch switches: a notebook that only
exists on another branch is left behind as an orphan when you check this one out. Generating
a script for it would resurrect that notebook on the wrong branch, so orphans are never
adopted implicitly. Two posargs act on them explicitly:

```bash
zox run docsync -- prune            # delete every orphan .ipynb (leftovers from other branches)
zox run docsync -- adopt <name>     # generate the .py pair for a genuinely new notebook
```

Both accept one or more notebook names (stems, without the extension) to act on a subset;
with no names, they act on every orphan.

## Documentation build

`zox run docs` builds the full documentation site:

1. Converts `.py` notebooks to `.ipynb` via jupytext
2. Fetches cached notebook execution results from `docs-artifacts/<branch>` orphan branches
   (`docs/fetch-docs-cache.sh`)
3. Runs `sphinx-build` with MyST-NB (executes notebooks on cache miss)
4. Pushes updated cache and generated `.ipynb` files to the artifact branch
   (`docs/push-docs-cache.sh`)

## Artifact branches (`docs-artifacts/*`)

Orphan branches named `docs-artifacts/<ref>` store build artifacts that are too large or too
transient for the main branch:

```text
docs-artifacts/<ref>/
  .jupyter_cache/    # cached notebook execution results (speeds up builds)
  notebooks/         # generated .ipynb files (for Google Colab links)
  README.md
```

### Branch lifecycle

| Branch                            | Created by                                       | Cleaned up by                                     |
| --------------------------------- | ------------------------------------------------ | ------------------------------------------------- |
| `docs-artifacts/main`             | Docs CI on every main commit                     | Never (always kept)                               |
| `docs-artifacts/<feature-branch>` | Docs CI on MR builds                             | `remove_docs_artifact_branches.py` after MR merge |
| `docs-artifacts/<version-tag>`    | `push-docs-cache.sh` when HEAD has a version tag | Never (preserved for Colab links)                 |

> **Note:** Release branches (`release/v*`) do **not** create `docs-artifacts/release/v*` branches.
> They only push to `docs-artifacts/<tag>` once the patch release is tagged.

### Colab links

In the checked-in documentation, Colab links point to `docs-artifacts/main`:

```text
https://colab.research.google.com/github/aria-ml/dataeval/blob/docs-artifacts/main/notebooks/<file>.ipynb
```

During a release, [`scripts/release.py`](../scripts/release.py) rewrites these to the versioned artifact branch:

```text
https://colab.research.google.com/github/aria-ml/dataeval/blob/docs-artifacts/v0.96.0/notebooks/<file>.ipynb
```

## Release process

Releases are cut locally with [`scripts/release.py`](../scripts/release.py) and published by pushing the tag.
See [BRANCHING.md](../BRANCHING.md) for the full strategy; this section covers what happens to the docs.

```bash
git switch main && git pull
python scripts/release.py --dry-run   # review version and changelog
python scripts/release.py             # changelog, commit, annotated tag
git push --follow-tags origin main    # publish
```

The branch decides the bump: `main` gives a minor release, `release/vX.Y` a patch. `release.py major` forces a
major bump, and `release.py prerelease [a|rc]` cuts a prerelease. Nothing is published until the tag is pushed.

A patch release writes its changelog section on its release branch only. The next release cut from `main` copies that
section in from the patch's tag, so the changelog on `main` lists every published version, newest first. A fix that
shipped in a patch and again in the next minor release appears in both sections, in each one's own words.

### What the tag triggers

1. **GitLab tag pipeline** runs the `docs` job as a clean build, and `push-docs-cache.sh` pushes the notebooks and
   Jupyter cache to `docs-artifacts/vX.Y.Z` -- the branch the Colab links now point at
2. **GitLab tag pipeline** also runs `publish verification` and `export-merged-sbom`
3. **The GitLab push mirror** copies the tag to `github.com/aria-ml/dataeval`, where **GitHub Actions**
   (`publish.yml`) builds the package, publishes to PyPI with a signed PEP 740 attestation for each file, and creates
   the GitHub Release. Publishing happens on GitHub, not GitLab, and the mirror hop is asynchronous. The mirror's status
   is permanently red from a backlog of historical tags GitHub refuses, so confirm a release on the GitHub releases page
   rather than from GitLab.

### Prereleases

| Command                       | Tag          | PyPI version | Purpose                                                    |
| ----------------------------- | ------------ | ------------ | ---------------------------------------------------------- |
| `release.py prerelease a`     | `v1.0.0-a0`  | `1.0.0a0`    | Early snapshot of main for downstream projects to build on |
| `release.py prerelease`       | `v1.0.0-rc0` | `1.0.0rc0`   | Candidate for the release that follows                     |

Versions order as `1.0.0a0 < 1.0.0rc0 < 1.0.0`, so repeated `prerelease a` runs bump `-a0` -> `-a1`, and a later
`prerelease` run promotes to `-rc0` on the same base version. Going the other way (an `a` after an `rc`) is refused,
since it would publish a version that sorts before one already on PyPI.

Each prerelease adds a changelog section with the changes since the tag before it. The release replaces those
sections with one section that lists everything since the last full release, grouped by category.

pip and uv skip prereleases unless the specifier asks for them, so a downstream pin reads:

```toml
"dataeval>=1.0.0a0",   # accepts 1.0.0a1, 1.0.0rc0 and the final 1.0.0
```

### MR title prefixes

Every MR targeting `main` must have a `[type]` prefix on its title; CI rejects the rest. The prefix decides the
changelog section and the version bump. See [Commit Prefixes](../BRANCHING.md#commit-prefixes) for the full table.

## CI jobs

### Documentation stage

| Job            | Trigger                                              | Purpose                                |
| -------------- | --------------------------------------               | -------------------------------------- |
| `docs`         | Main commits, version tags, MRs with doc/src changes | Full docs build with GPU, pushes cache |
| `doctest`      | Main commits, MRs                                    | Runs doctests                          |
| `linkchecker`  | Main commits, MRs                                    | Validates markdown links               |
| `markdownlint` | Main commits, MRs                                    | Lints markdown formatting              |

### Release stage

| Job                             | Trigger      | Purpose                                             |
| ------------------------------- | ------------ | --------------------------------------------------  |
| `validate commit prefix`        | MRs to main  | Rejects titles without a known `[type]` prefix      |
| `publish verification`          | Version tags | Pushes test evidence and VCRM to the meta repo      |
| `export-merged-sbom`            | Version tags | Exports the merged SBOM                             |
| `remove docs artifact branches` | Main commits | Cleans up artifact branches for merged MRs          |

## Key files

| File                                               | Purpose                                                                |
| -------------------------------------------------- | ---------------------------------------------------------------------- |
| `scripts/release.py`                               | Cuts releases: changelog, Colab links, commit, tag                     |
| `zox.toml`                                         | Build orchestration (`docs`, `docsync`, `doctest` tasks)               |
| `docs/source/notebooks/jupytext.toml`              | Configures py/ipynb pairing                                            |
| `docs/push-docs-cache.sh`                          | Pushes cache + notebooks to artifact branches                          |
| `docs/fetch-docs-cache.sh`                         | Fetches cached results from artifact branches                          |
| `docs/check_notebook_cache.py`                     | Validates and cleans jupyter cache state                               |
| `docs/source/conf.py`                              | Sphinx configuration (MyST-NB, cache settings)                         |
| `.gitlab/ci/docs.yml`                              | Documentation CI jobs                                                  |
| `.gitlab/ci/release.yml`                           | Release CI jobs                                                        |
| `.gitlab/scripts/remove_docs_artifact_branches.py` | Cleans up stale artifact branches                                      |
