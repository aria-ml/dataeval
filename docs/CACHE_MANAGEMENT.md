# Documentation cache management

This directory contains scripts for managing Jupyter notebook execution cache using Git orphan branches.

## Overview

To keep the main branch clean and avoid committing large binary files, we store `.jupyter_cache` artifacts in separate
orphan branches following the pattern `docs-artifacts/<branch-name>`.

### Benefits

- **Smaller repository**: Main branch doesn't contain large cache files
- **Persistent cache**: Cache survives across CI runs (no 7-day expiration)
- **Faster builds**: Reuse cached notebook execution results
- **Branch isolation**: Each branch has its own cache

## Architecture

```text
main branch (code only)
  ↓
  CI builds docs
  ↓
docs-artifacts/main (orphan branch, cache only)
```

### Orphan branches

Orphan branches have no parent commits and are disconnected from main branch history:

- `docs-artifacts/main` - Cache for main branch
- `docs-artifacts/release/v1.0` - Cache for release/v1.0 branch
- `docs-artifacts/feature/xyz` - Cache for feature branches (optional)

**Important**: These branches should NEVER be merged into working branches.

## Scripts

### `fetch-docs-cache.sh`

Fetches the `.jupyter_cache` from the artifact branch before building documentation.

**Usage:**

```bash
./docs/fetch-docs-cache.sh [branch-name]
```

**Environment variables:**

- `CI_COMMIT_REF_NAME` (GitLab) or `GITHUB_REF_NAME` (GitHub) - Auto-detected in CI
- Falls back to current branch name if not in CI

**Behavior:**

- If artifact branch exists: Extracts cache to `docs/source/.jupyter_cache/`
- If artifact branch doesn't exist: Continues gracefully (first-time build)

### `push-docs-cache.sh`

Pushes the generated `.jupyter_cache` to the artifact branch after building documentation.

**Usage:**

```bash
./docs/push-docs-cache.sh [branch-name]
```

**Environment variables:**

- `CI_REPOSITORY_URL` (GitLab) or `GITHUB_TOKEN` (GitHub) - For authenticated push
- `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL` - Git commit metadata

**Behavior:**

- Creates/updates orphan branch with latest cache
- Includes metadata (timestamp, file count, size) in commit message
- Force pushes (safe because orphan branch has no shared history)

## CI/CD integration

### GitHub Actions

The `docs.yml` workflow:

1. **Checkout** with full history (`fetch-depth: 0`)
1. **Build docs** with zox (the `docs` task calls `fetch-docs-cache.sh`)
1. **Push cache** is disabled (CI is primarily operated on GitLab)

```yaml
permissions:
  contents: write # Required to push to artifact branches
```

### GitLab CI

The `docs` job in `.gitlab/ci/docs.yml`:

1. **before_script**: Install dependencies (uv, git, graphviz)
1. Restore notebook outputs with `fetch-docs-cache.sh`, compare the saved execution inputs with the checkout, and remove
   the cached outputs of the notebooks that import a changed source file
1. Build docs with zox, using `--clean` when a shared input changed, on a scheduled main build, and on a version tag
1. Record execution inputs after the build succeeds, then push the cache and generated notebooks with `push-docs-cache.sh`

The job sets `DOCS_CACHE_RESTORED=1` so zox uses the cache that was checked instead of fetching it again.

```yaml
variables:
  GIT_STRATEGY: clone # Full clone needed for artifact branch operations
```

## Cache policy

### When cache is pushed

Successful GitLab docs builds push cache to:

- `docs-artifacts/main` for main
- `docs-artifacts/<branch>` for merge request branches and release branches
- `docs-artifacts/<tag>` for tags, including version tags used by Colab links

A release branch keeps its own cache, so its next build starts from it, not from the last version tag's older cache.
A merge request into a release branch starts from that branch's cache. Orphaned feature artifact branches are removed
after merge.

### Cache invalidation

GitLab main, merge request, and tag builds reuse cached notebook outputs. Jupyter's code-cell hashes decide which
individual notebooks need execution, so a notebook edit reruns that notebook without clearing every other result. Prose
edits reuse existing outputs; Sphinx still rebuilds the site.

`docs/notebook_cache_inputs.py` stores `execution-inputs.json` inside `.jupyter_cache` after a successful GitLab build,
except on a merge request. It compares file contents and execution settings against that restored manifest, rather than
just the previous commit. Canceled or skipped builds therefore cannot hide changes that the saved cache has never
executed against.

CI re-executes a notebook when a shared input changed or when a source file the notebook imports changed. Imports are
followed statically through `src/`, so a change to a widely imported file such as `protocols.py` can re-execute every
notebook, and a comment edit counts as a change. The exact inputs, and why the other files are not tracked, are in
`docs/notebook_cache_inputs.py`. Imports the static analysis cannot see, a mutable image tag, and anything outside
`src/` that no listed input covers are not tracked. Generated and ignored files such as `_version.py` and bytecode do not
invalidate the cache. An older cache without a manifest requires one clean build to initialize it.

Merge request pipelines are best effort. They start from the cache of the merge request's branch, or from
`docs-artifacts/main` on the first run (from the target branch's own cache, else the latest version artifact of the
release line, for a merge request into a `release/v*` branch), and re-execute only the notebooks whose code cells
changed. They skip the check above and leave `execution-inputs.json` as they found it, so it still describes the tree
the cached outputs were last validated against. A merge request that changes the library can therefore show notebook
outputs that are older than its code, and the assertion cells in the notebooks that are not re-executed do not run.
Merge train pipelines do not build the docs. Main, release branches and tags run the check, so a notebook that a change
breaks or whose numbers move first fails on main, after the merge. Merge request caches are never used to seed main, a
release branch or a tag.

Scheduled main builds (`DOCS_NIGHTLY`) and version tags always run a clean build, to refresh external datasets and model
downloads and to rebuild what a release publishes. To request a clean build on main or a release branch, run a pipeline
there with the variable `DOCS_CLEAN` set to any non-empty value.

To remove the saved cache entirely:

```bash
# Delete the artifact branch
git push origin --delete docs-artifacts/main

# Or delete locally and remotely
git branch -D docs-artifacts/main
git push origin :docs-artifacts/main
```

The next CI run will create a fresh cache.

## Local usage

### Fetch cache for local builds

```bash
# Fetch cache for current branch
./docs/fetch-docs-cache.sh

# Fetch cache for specific branch
./docs/fetch-docs-cache.sh main
```

### Push cache after local build

```bash
# Build docs first
uvx zox@latest run docs

# Push cache for current branch
./docs/push-docs-cache.sh

# Push cache for specific branch
./docs/push-docs-cache.sh main
```

**Note**: Pushing requires write access to the repository.

## Troubleshooting

### "Artifact branch does not exist yet"

This is normal for first-time builds. The cache will be created after the first successful docs build.

### "Cache directory not found"

The docs build failed or didn't generate a cache. Check the build logs for errors.

### Permission denied when pushing

Ensure the CI has proper permissions:

- **GitHub**: `permissions: contents: write` in workflow
- **GitLab**: Repository settings > CI/CD > Enable "Push to repository"

### Large artifact branches

If artifact branches grow too large:

```bash
# Check size
git clone --single-branch --branch docs-artifacts/main <repo-url> cache-check
du -sh cache-check

# If too large, delete and recreate
git push origin --delete docs-artifacts/main
```

## Implementation details

### Why orphan branches?

- **Isolated history**: No commit ancestry, can't accidentally merge
- **Simple structure**: Just cache files, no code
- **Garbage collection**: Can delete entire branch without affecting main
- **Atomic updates**: Each push is a complete snapshot

### Why force push?

Orphan branches are force-pushed because:

- They have no shared history to preserve
- We only need the latest cache, not historical versions
- Force pushing prevents branch bloat

### Security

- Scripts validate branch existence before operations
- Only writes to `docs-artifacts/*` branches
- Requires explicit CI permissions configuration
- Local usage requires repository write access
