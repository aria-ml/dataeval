"""Sync notebook .py/.ipynb pairs.

python scripts/docsync.py               # sync, and warn about orphan .ipynb files
python scripts/docsync.py adopt [stem ...]   # generate .py scripts for orphan .ipynb files
python scripts/docsync.py prune [stem ...]   # delete orphan .ipynb files
"""

import subprocess
import sys
from pathlib import Path

NOTEBOOK_DIR = Path("docs/source/notebooks")


def orphans(ipynb: set[str], py: set[str], args: list[str]) -> "tuple[str | None, list[str]]":
    """The action `args` asks for, and the orphan stems it acts on. Exits with a message on a bad request.

    The .py scripts are the committed source of truth and the .ipynb files are gitignored build artifacts, so an
    .ipynb without a script pair is usually left over from another branch rather than a new notebook. Adopting one
    into a script, or deleting it, is opt-in.
    """
    adopt, prune = "adopt" in args, "prune" in args
    if adopt and prune:
        sys.exit("Pass either 'adopt' or 'prune', not both")
    selected = {arg for arg in args if arg not in {"adopt", "prune"}}
    if selected and not (adopt or prune):
        sys.exit(f"Notebook names require 'adopt' or 'prune': {', '.join(sorted(selected))}")
    found = sorted(ipynb - py)
    if selected:
        if unknown := selected - set(found):
            sys.exit(f"Not an orphan notebook: {', '.join(sorted(unknown))}")
        found = sorted(selected)
    return ("adopt" if adopt else "prune" if prune else None), found


def main(args: list[str]) -> None:
    action, stems = orphans(
        {p.stem for p in NOTEBOOK_DIR.glob("*.ipynb")}, {p.stem for p in NOTEBOOK_DIR.glob("*.py")}, args
    )
    for stem in stems:
        notebook = NOTEBOOK_DIR / f"{stem}.ipynb"
        if action == "adopt":
            print(f"Generating script for notebook: {notebook.name}")
            subprocess.run(["jupytext", "--to", "py:percent", str(notebook)], check=True)
        elif action == "prune":
            print(f"Removing orphan notebook: {notebook.name}")
            notebook.unlink()
        else:
            print(f"Skipping orphan notebook (no {stem}.py pair): {notebook.name}", file=sys.stderr)
    if stems and not action:
        print(
            "Orphan notebooks are usually left over from another branch. Delete them with "
            "'zox docsync -- prune [name ...]', or keep a new one with 'zox docsync -- adopt [name ...]'.",
            file=sys.stderr,
        )
    # Bidirectional sync through jupytext.toml's pairing: whichever side is stale is updated. jupytext expands the
    # pattern itself.
    subprocess.run(["jupytext", "--sync", f"{NOTEBOOK_DIR}/*.py"], check=True)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
