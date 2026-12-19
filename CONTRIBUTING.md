# Contributing

Thank you for your interest in being part of our community of active
developers!

## Development setup

DataEval uses [uv](https://docs.astral.sh/uv/) for environment management and
[zox](https://zox.sh) as its task runner. `uv` is the only thing you need
installed up front — it fetches everything else on demand. Install zox once with
`uv tool install zox`, or run it without installing as `uvx zox@latest`, which is
the form the commands below use for the first step.

### Bootstrapping an environment

```bash
git clone https://github.com/aria-ml/dataeval.git
cd dataeval
uvx zox@latest dev
```

That builds `.venv` with DataEval and every development dependency. On a terminal
it asks for the Python version and the PyTorch build the first time, and remembers
your answers in `.zox/dev.toml`. Pass them as options to skip the questions, or add
`--ask` to be asked again:

```bash
uvx zox@latest dev --python 3.12 --device cu130
```

| Option | Values | Default |
| ------ | ------ | ------- |
| `--python` | `3.11` – `3.14` | `3.11` |
| `--device` | `cpu`, `cu126`, `cu130` | `cpu`, or the device in an existing `.cuda-version` |
| `--path` | any directory | `.venv` |

`zox dev` pins the Python it built with in `.python-version`, so that `uv run` keeps
the environment (a build with `--path` leaves the pin alone). The device you chose
is also what `zox run docs` builds against.

Activate the result and you are ready to work:

```bash
source .venv/bin/activate
```

#### Optional: ffmpeg

Part of the test suite runs against synthetic video clips that are rendered with
OpenCV and transcoded with `ffmpeg`. `ffmpeg` is a system package rather than a
Python dependency, so `uv` cannot fetch it:

```bash
sudo apt-get install ffmpeg      # Debian/Ubuntu
brew install ffmpeg              # macOS
conda install -c conda-forge ffmpeg
```

It is optional. Without `ffmpeg` and `ffprobe` on `PATH` those tests skip rather
than fail.

:warning: **Run `zox dev` from outside `.venv`.** It rebuilds `.venv`, so a zox
installed in `.venv` would be deleted mid-run; zox detects this and refuses to
start. `uvx zox@latest dev` and a zox installed with `uv tool install zox` both live
outside it.

### Running checks

Every task is declared in `zox.toml` — `zox list` lists them, and a bare `zox` runs
the default set: `test` and `type` on Python 3.14, `deps`, `lint`, `doctest` and
`check`. The common ones:

```bash
zox run test -m python=3.14   # unit tests with coverage
zox run lint                  # ruff, codespell, typos
zox run type -m python=3.14   # pyright and type-completeness
zox run doctest               # docstring examples and docs/tests
zox run docs                  # build the documentation
```

A task with a Python matrix (`test`, `type` and `verify`) runs on every supported
Python unless you pick one with `-m python=3.14`. zox runs tasks in parallel; pass
`--parallel 1` to run them one at a time on a small machine. Options come after the
task (`zox run test --help` lists them), and arguments after `--` go to the
underlying tool, as in `zox run test -m python=3.14 -- --no-cov tests/core -k hdbscan`. A part of the
suite cannot reach the coverage gate, so pass `--no-cov` when you run only some of it.

`test` is the comprehensive lane: it runs everything under `tests/`, including the `ffmpeg`-marked
integration tests that work against generated video content. `deps` is the opposite
end — the minimum supported Python with the lowest declared dependencies and no
optional extras — and it is what guarantees the unit tests carry coverage on their
own. Anything that needs `ffmpeg`-generated content belongs behind the marker so it
stays out of that lane:

```python
pytestmark = pytest.mark.ffmpeg
```

Run or skip that set directly with `pytest -m ffmpeg` and `pytest -m 'not ffmpeg'`. The documentation tests live in
`docs/tests` and run only in `doctest`, so a documentation change gets them without the whole suite.

zox builds each task's environment itself, outside the checkout, so tasks never use
`.venv` and `zox` works from any directory in the project. `zox cache list` shows
those environments and `zox cache clean` removes them.

## How can I contribute?

### Reporting bugs

Bug reports can be submitted in several forms. Here are some general guidelines
to keep in mind when submitting a bug report for consideration.

#### Crafting a bug report

The bug report should be in the following format and contain as much detail as
possible.

```text
Steps to Reproduce:
 1. 
 2.
 3.
 ...

Expected Behavior:

Actual Behavior:

Frequency of Behavior:
```

#### Submitting a bug report

Bugs are tracked via issues in our internal GitLab repository, but issues can
be reported via GitHub or by emailing us at <dataeval@ariacoustics.com>. For
issues created in GitHub, please follow the above bug report template.

#### Making it good(tm)

Bugs can be notoriously difficult to pin down and eliminate, but following the
tips below can help the maintainers do the best they can.

- Use a clear and descriptive title
- Describe the exact steps (before and during) which led to the issue
- Provide specific examples (such as data inputs or models used)
- Describe the behavior observed after following each step
- Explain what was the expected behavior compared to what was observed
- Include full callstacks and error messages when possible

### Suggestions for improvement

We are always excited to hear back from our users for ideas for new features
and/or improvement of existing features and workflows.

Feel free to reach out to <dataeval@ariacoustics.com> as we would love to hear
from you.

### Writing documentation

Tutorials, how-to guides, concept pages and docstrings follow the
[documentation style guide](https://github.com/aria-ml/dataeval/blob/main/docs/STYLE_GUIDE.md). It covers which kind of
page to write, the voice, the structure of a tutorial and a how-to, headings, code cells, links and the checks to run
before you open a merge request. Run `zox run docs` to build the documentation and execute the notebooks you
changed.
