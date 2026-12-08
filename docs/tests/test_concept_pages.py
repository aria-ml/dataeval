"""Check the reading limits and the absence of math on the concept pages.

A concept page explains an idea to a high school reader, and the mathematics behind it moves to a technical page that
belongs to it (see "Write a concept page" and "Write a technical page" in ``docs/STYLE_GUIDE.md``). Review judges the
reading level. This test checks what a script can: no sentence over 30 words, no page average over 20 words per
sentence, no paragraph over 8 sentences, no math, and a section `The mathematics behind it` that links each of the
page's technical pages.

The toctrees decide which page is which. A page listed in a toctree of ``concepts/index.md`` is a concept page, and a
page listed in a toctree of a concept page is one of its technical pages, which may hold math. A page listed in two
toctrees would show twice in the navigation, so it fails.
"""

import re
from collections.abc import Iterator
from pathlib import Path

import pytest

pytestmark = pytest.mark.required

CONCEPTS = Path(__file__).resolve().parents[2] / "docs" / "source" / "concepts"

# Andrew's 10th-grade reading target (2026-11-20), from the reading-level pilot (!1333). It replaced an 8th-grade
# target with a cap of 14 words per sentence in each block, whose short sentences read as choppy. Provisional: the mean
# is per page, so a block can mix short and long sentences, and 20 leaves room above the 10th-grade pilot pages (17 to
# 18 words per sentence, Flesch-Kincaid 7 to 8). The 30-word cap stops run-on sentences; drafts written without it
# reached 44. A limit of 3 sentences per paragraph read as too choppy, so Andrew set 8. A code name or a link target
# counts as one word, whatever its length. The two-layer design (2026-11-22) kept these limits as guards against long
# sentences on the concept pages; they do not measure the reading level.
MAX_SENTENCES_PER_PARAGRAPH = 8
MAX_MEAN_WORDS_PER_SENTENCE = 20
MAX_WORDS_PER_SENTENCE = 30
NOT_WORDS = re.compile(r"\{[a-z]+\}`[^`]*`|`[^`]*`|\]\([^)]*\)")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")  # a colon continues its sentence

# Concept pages whose rewrite for a high school reader has not landed. The set shrinks with each rewrite. When it is
# empty, delete it and its skip in test_concept_page.
NOT_YET_REWRITTEN = {
    "ActingOnResults",
    "BinEdges",
    "Binning",
    "BlurStatistics",
    "Clustering",
    "DataIntegrity",
    "DatasetCoverage",
    "DatasetSufficiency",
    "DistributionShift",
    "Divergence",
    "Embeddings",
    "ExtrinsicFactors",
    "ImageStatistics",
    "Leakage",
    "MetadataLevels",
    "MetadataOutliers",
    "Ontology",
    "Parity",
    "ParityCalibration",
    "ValidationAndTrust",
}


FENCE = re.compile(r"^\s*(`{3,}|~{3,}|:{3,})\s*(?:\{([\w-]+)\})?")
TITLED_ENTRY = re.compile(r"<([^>]+)>\s*$")  # Title <page>


def toctree_entries(text: str) -> list[tuple[int, str]]:
    """Return ``(line number, page)`` for each page that a toctree on this page lists."""
    entries: list[tuple[int, str]] = []
    close: str | None = None  # the fence that closes the open toctree
    for number, line in enumerate(text.split("\n"), 1):
        fence = FENCE.match(line)
        if close is None:
            close = fence.group(1) if fence and fence.group(2) == "toctree" else None
        elif line.strip() == close:
            close = None
        elif line.strip() and not line.lstrip().startswith(":"):  # an option such as :hidden:
            titled = TITLED_ENTRY.search(line)
            entries.append((number, (titled.group(1) if titled else line.strip()).removesuffix(".md")))
    return entries


def listed_twice(pages: dict[str, str]) -> list[str]:
    """Return a problem for each page that two toctrees list, given each page's name and text."""
    places: dict[str, list[str]] = {}
    for name, text in pages.items():
        for number, entry in toctree_entries(text):
            places.setdefault(entry, []).append(f"{name}.md line {number}")
    return [
        f"{entry} is listed {len(where)} times ({', '.join(where)}); list a page in one toctree"
        for entry, where in places.items()
        if len(where) > 1
    ]


HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
# A table row, a label such as (name)=, a MyST comment, a directive option such as :class:, or a horizontal rule.
NOT_PROSE_LINE = re.compile(r"^(\|.*|\(.+\)=|%.*|:[\w-]+:.*|-{3,}|\*{3,}|_{3,})$")
# The closing sections hold link lists and references, with their subsections.
CLOSING = {"Related concept pages", "See this in practice", "References"}
# An admonition's body is prose. Every other directive, such as a figure or a list-table, is not.
ADMONITIONS = {
    *("admonition", "attention", "caution", "danger", "error", "hint", "important", "note", "seealso", "tip", "warning")
}
CODE_DIRECTIVES = {"code", "code-block", "code-cell"}


def _lines(text: str) -> Iterator[tuple[int, str, str]]:
    """Yield ``(line number, kind, line)`` for each line of a page.

    The kind is ``"code"`` in a code fence, ``"math"`` in a ``$$`` block, ``"prose"`` for a line of prose, ``"blank"``
    for an empty line, and ``"markup"`` for any other line: a heading, a table, a comment, a label, a line of a
    directive that is not an admonition, or a line of a closing section.
    """
    code: str | None = None  # the fence that closes the open code block
    directives: list[tuple[str, bool]] = []  # the open directives, as (closing fence, is an admonition)
    closing = 0  # the level of the closing section the line is in, or 0
    math = comment = False
    for number, line in enumerate(text.split("\n"), 1):
        stripped = line.strip()
        fence = FENCE.match(line)
        heading = HEADING.match(line)
        kind = "markup"
        if code is not None:
            code, kind = (None if stripped == code else code), "code"
        elif directives and stripped == directives[-1][0]:
            directives.pop()
        elif fence and (fence.group(2) in CODE_DIRECTIVES or (fence.group(2) is None and fence.group(1)[0] != ":")):
            code, kind = fence.group(1), "code"
        elif fence and fence.group(2):
            directives.append((fence.group(1), fence.group(2) in ADMONITIONS))
        elif comment or stripped.startswith("<!--"):
            comment = "-->" not in stripped
        elif math or stripped.startswith("$$"):
            math ^= stripped.count("$$") % 2 == 1
            kind = "math"
        elif heading:
            level = len(heading.group(1))
            if not (closing and level > closing):
                closing = level if heading.group(2) in CLOSING else 0
        elif not stripped:
            kind = "blank"
        elif not closing and not NOT_PROSE_LINE.match(stripped) and all(admonition for _, admonition in directives):
            kind = "prose"
        yield number, kind, line


def _paragraphs(text: str) -> list[tuple[int, str]]:
    """Return ``(first line number, text)`` for each paragraph of prose. A list item is a paragraph of its own."""
    paragraphs: list[tuple[int, list[str]]] = []
    current: list[str] | None = None
    for number, kind, line in _lines(text):
        item = LIST_ITEM.match(line)
        if kind != "prose":
            current = None
        elif current is None or item:
            current = [line[item.end() :] if item else line]
            paragraphs.append((number, current))
        else:
            current.append(line)
    return [(number, "\n".join(lines)) for number, lines in paragraphs]


def reading_problems(text: str) -> list[str]:
    """Return a problem for each reading limit that a concept page's prose breaks."""
    found: list[str] = []
    lengths: list[int] = []
    for first, paragraph in _paragraphs(text):
        # Each code span, role and link target becomes the one word "code", keeping its line breaks.
        words = NOT_WORDS.sub(lambda m: " code " + "\n" * m.group().count("\n"), paragraph)
        sentences, position = 0, 0
        for sentence in SENTENCE_END.split(words):
            count = len(sentence.split())
            if not count:
                continue
            start = words.index(sentence, position)
            position = start + len(sentence)
            sentences += 1
            lengths.append(count)
            if count > MAX_WORDS_PER_SENTENCE:
                line = first + words.count("\n", 0, start)
                found.append(f"line {line}: a sentence has {count} words, above the limit of {MAX_WORDS_PER_SENTENCE}")
        if sentences > MAX_SENTENCES_PER_PARAGRAPH:
            found.append(
                f"line {first}: a paragraph has {sentences} sentences, above the limit of {MAX_SENTENCES_PER_PARAGRAPH}"
            )
    if lengths and sum(lengths) / len(lengths) > MAX_MEAN_WORDS_PER_SENTENCE:
        found.append(
            f"the page averages {sum(lengths) / len(lengths):.1f} words per sentence, above the limit of "
            f"{MAX_MEAN_WORDS_PER_SENTENCE}"
        )
    return found


CODE_SPAN = re.compile(r"(\{[\w:-]+\})?`[^`]*`")  # a code span, or a role with its content


def math_problems(text: str) -> list[str]:
    """Return a problem for each piece of math on a concept page."""
    found: list[str] = []
    previous = ""
    for number, kind, line in _lines(text):
        bare = CODE_SPAN.sub("", line)
        fence = FENCE.match(line)
        what = None
        if kind == "code" or (kind == "math" and previous == "math"):
            pass  # code, or a $$ block reported at its first line
        elif fence and fence.group(2) == "math":
            what = "the {math} directive"
        elif any(span.group(1) == "{math}" for span in CODE_SPAN.finditer(line)):
            what = "the {math} role"
        elif "$$" in bare:
            what = "a $$ block"
        elif "$" in bare:
            what = "a $ sign, which MyST reads as inline math"
        previous = kind
        if what:
            found.append(
                f"line {number}: {what}; a concept page has no math, so write the quantity in words or by its code "
                "name, and put the formula on its technical page"
            )
    return found


MATH_SECTION = "The mathematics behind it"


def technical_link_problems(text: str) -> list[str]:
    """Return a problem for each technical page of a concept page that its section on the mathematics does not link."""
    section = re.search(rf"^## {MATH_SECTION}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return [
        f"the section '{MATH_SECTION}' does not link {page}.md; give the technical pages that section, and link each "
        "one from it"
        for _, page in toctree_entries(text)
        if not (section and f"]({page}.md" in section.group(1))
    ]


# --- Synthetic pages -------------------------------------------------------------------------------------------------


def _words(n: int) -> str:
    """Return a sentence of ``n`` words."""
    return " ".join(["word"] * (n - 1)) + " end."


def _page(body: str) -> str:
    return f"# Title\n\n(target)=\n\n## Section\n\n{body}\n"


def test_a_sentence_over_thirty_words_fails():
    assert reading_problems(_page(f"{_words(30)} It holds. It reads. It ends.")) == []
    found = reading_problems(_page(f"{_words(31)} It holds. It reads. It ends."))
    assert found == ["line 7: a sentence has 31 words, above the limit of 30"]


def test_a_page_averaging_over_twenty_words_per_sentence_fails():
    # If the label line or the list marker counted as a sentence, the mean would fall to 17.
    found = reading_problems(_page(f"{_words(25)}\n\n1. {_words(25)}"))
    assert found == ["the page averages 25.0 words per sentence, above the limit of 20"]


def test_a_paragraph_of_more_than_eight_sentences_fails():
    assert reading_problems(_page("It reads. " * 8)) == []
    found = reading_problems(_page("Short words.\n" + "It reads. " * 9))
    assert found == ["line 7: a paragraph has 10 sentences, above the limit of 8"]


def test_a_colon_does_not_end_a_sentence():
    # Split at the colon, each half would pass the cap, so the whole must fail.
    long = (
        "This plain sentence about the statistic has two halves that each stay short enough to pass alone: the "
        "second keeps going past where a reader stops, at 0.95 in 3 of 4 cases."
    )
    assert reading_problems(_page(f"{long} It holds. It reads. It ends.")) == [
        "line 7: a sentence has 33 words, above the limit of 30"
    ]


def test_code_and_link_targets_do_not_count_as_words():
    # Counted as words, the code span would make this one sentence 39 words long.
    code = "f(" + ", ".join(f"a{k}" for k in range(30)) + ")"
    link = "[the guide](../how_to/a_page.md#an-anchor)"
    page = _page(f"Call `{code[:40]}\n{code[40:]}` once, as\n{link} and {{func}}`.f` say.")
    assert reading_problems(page) == []


def test_a_list_item_is_its_own_paragraph():
    assert reading_problems(_page("\n".join(f"- Item {k} is\n  short." for k in range(12)))) == []
    assert reading_problems(_page("\n".join(f"{k}. Item {k} is short." for k in range(1, 12)))) == []


def test_an_admonition_body_counts():
    note = ":::{note}\n:class: dropdown\n\nShort one. Short two.\n:::"
    important = f"````{{important}}\nShort one.\n\n```python\n{_words(40)}\n```\n\nShort two.\n````\n\n{_words(31)}"
    assert reading_problems(_page(note)) == []
    assert reading_problems(_page(note.replace("Short two.", _words(31)))) == [
        "line 10: a sentence has 31 words, above the limit of 30"
    ]
    # After the admonition closes, the prose below it counts again.
    assert reading_problems(_page(important)) == ["line 17: a sentence has 31 words, above the limit of 30"]


LONG = _words(40)
NOT_PROSE = [
    f"## {LONG}",
    f"| {LONG} | b |\n| --- | --- |\n| {LONG} | b |",
    f"```{{figure}} x.svg\n---\nalt: {LONG}\n---\n{LONG}\n```",
    f":::{{list-table}}\n:header-rows: 0\n\n- - {LONG}\n  - {LONG}\n:::",
    f"```python\n{LONG}\n```",
    f"<!-- {LONG}\n{LONG} -->",
    f"% {LONG}",
    (
        f"## Related concept pages\n\n- {LONG}\n\n## See this in practice\n\n### How-to guides\n\n- {LONG}\n\n"
        f"## References\n\n1. {LONG}\n\n### Books\n\n1. {LONG}"
    ),
]


@pytest.mark.parametrize("markup", NOT_PROSE)
def test_text_that_is_not_prose_is_not_counted(markup: str):
    assert reading_problems(_page(f"Short one.\n\n{markup}\n\nShort two.")) == []


def test_prose_after_the_closing_sections_counts_again():
    page = _page(f"## References\n\n1. {LONG}\n\n## Appendix\n\n{_words(31)} It holds. It reads. It ends.")
    assert reading_problems(page) == ["line 13: a sentence has 31 words, above the limit of 30"]


MATH = {
    "an inline $": "The share $p$ is small.",
    "a $$ block": "$$\nx = 1\n$$",
    "the {math} directive": "```{math}\nx = 1\n```",
    "the {math} role": "The share {math}`p` is small.",
}


@pytest.mark.parametrize("markup", MATH.values(), ids=MATH.keys())
def test_math_fails(markup: str):
    found = math_problems(_page(markup))
    assert len(found) == 1
    assert found[0].startswith("line 7: ")
    assert "technical page" in found[0]


NOT_MATH = [
    "Run `cost = $5` once.",
    "```python\nx = '$$'\n```",
    "Write `{math}` roles.",
    "````{note}\n```\n$x$\n```\n````",
]


@pytest.mark.parametrize("markup", NOT_MATH)
def test_math_inside_code_passes(markup: str):
    assert math_problems(_page(markup)) == []


def test_classification_reads_the_toctrees():
    index = "# Index\n\n:::{toctree}\n:caption: Group\n:hidden:\n\nA\nB.md\n:::\n\n```{toctree}\nTitle <C>\n```\n"
    assert toctree_entries(index) == [(7, "A"), (8, "B"), (12, "C")]


def test_a_page_in_two_toctrees_fails():
    pages = {
        "index": ":::{toctree}\n:hidden:\n\nA\nB\n:::\n",
        "A": "# A\n\nText.\n\n```{toctree}\n:hidden:\n\nATechnical\n```\n",
        "B": "# B\n\n:::{toctree}\n:hidden:\n\nATechnical\n:::\n",
    }
    assert listed_twice({**pages, "B": "# B\n"}) == []
    assert listed_twice(pages) == [
        "ATechnical is listed 2 times (A.md line 8, B.md line 6); list a page in one toctree"
    ]


def test_each_technical_page_is_linked_from_the_section_on_the_mathematics():
    toctree = "# A\n\n```{toctree}\n:hidden:\n\nATechnical\n```\n\n## Section\n\nSee [it](ATechnical.md).\n\n"
    section = f"## {MATH_SECTION}\n\n[A technical page](ATechnical.md) holds the formulas.\n\n## Related\n"
    assert technical_link_problems("# A\n\nNo technical page.\n") == []
    assert technical_link_problems(toctree + section) == []
    # A link elsewhere on the page, or under a later section, does not count.
    found = technical_link_problems(toctree)
    assert len(found) == 1
    assert found[0].startswith(f"the section '{MATH_SECTION}' does not link ATechnical.md; ")
    moved = f"## {MATH_SECTION}\n\nThe formulas.\n\n## Related concept pages\n\n- [It](ATechnical.md)\n"
    assert len(technical_link_problems(toctree + moved)) == 1


# --- The pages --------------------------------------------------------------------------------------------------------

PAGES = {path.stem: path.read_text() for path in sorted(CONCEPTS.glob("*.md"))}
CONCEPT_PAGES = [page for _, page in toctree_entries(PAGES["index"])]


def test_no_page_is_listed_twice():
    assert listed_twice(PAGES) == []


def test_only_concept_pages_await_a_rewrite():
    assert set(CONCEPT_PAGES) >= NOT_YET_REWRITTEN


@pytest.mark.parametrize("page", CONCEPT_PAGES)
def test_concept_page(page: str):
    if page in NOT_YET_REWRITTEN:
        pytest.skip("not yet rewritten for a high school reader")
    text = PAGES[page]
    problems = reading_problems(text) + math_problems(text) + technical_link_problems(text)
    found = [f"concepts/{page}.md, {problem}" for problem in problems]
    advice = (
        "A page not yet rewritten belongs in NOT_YET_REWRITTEN until its rewrite (see 'Rewrite an existing page' in "
        "docs/STYLE_GUIDE.md)."
    )
    assert not found, "\n".join([*found, advice])
