import pytest

from scripts import docsync

pytestmark = pytest.mark.infrastructure


def test_adopt_and_prune_together_are_rejected():
    with pytest.raises(SystemExit, match="Pass either 'adopt' or 'prune', not both"):
        docsync.orphans({"a"}, set(), ["adopt", "prune"])


def test_names_need_an_action():
    with pytest.raises(SystemExit, match="Notebook names require 'adopt' or 'prune': a"):
        docsync.orphans({"a"}, set(), ["a"])


def test_a_named_notebook_must_be_an_orphan():
    with pytest.raises(SystemExit, match="Not an orphan notebook: b"):
        docsync.orphans({"a", "b"}, {"b"}, ["prune", "b"])


def test_without_arguments_orphans_are_only_listed():
    assert docsync.orphans({"a", "b"}, {"b"}, []) == (None, ["a"])


def test_an_action_without_names_takes_every_orphan():
    assert docsync.orphans({"a", "b", "c"}, {"b"}, ["adopt"]) == ("adopt", ["a", "c"])
