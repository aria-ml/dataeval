# Documentation style guide

This guide records how DataEval documentation is written. Follow it when you add or change a notebook, a concept page,
a technical page, a getting-started page or a docstring.

Each rule says how it is checked. A rule with a named test or session fails the build when you break it. A rule marked
"review" has no automated check, so a reviewer holds you to it. The last sections list the commands to run before you
open a merge request.

## Choose the kind of page

DataEval follows the [Diataxis](https://diataxis.fr) framework. Every page has one purpose.

| Kind | Purpose | Lives in | Name |
| ---- | ------- | -------- | ---- |
| Tutorial | Teaches by working end to end on a realistic dataset. The reader learns by doing. | `docs/source/notebooks` | `tt_<topic>.py` |
| How-to guide | Solves one task for a reader who already knows what they want. A recipe. | `docs/source/notebooks` | `h2_<task>.py` |
| Concept page | Explains an idea to a reader who is not a specialist: what a tool measures, why it matters, how to read its result and when the result does not hold. | `docs/source/concepts` | `CamelCase.md` |
| Technical page | Gives the mathematics and the method behind one concept page. | `docs/source/concepts` | `CamelCase.md` |
| Getting started | Orients a new reader: installation, quickstart, which tool, what data each tool needs. | `docs/source/getting-started` | `kebab-case.md` |
| API reference | Generated from docstrings. | `src/dataeval` | not applicable |
| Reference page | A table or list that a reader looks things up in and does not read through, such as the validation evidence of each evaluator. Written by hand and kept in step with the code. It states facts and links to the concept page that explains them, and it does not restate a docstring. | `docs/source/reference` | `CamelCase.md` |

A tutorial is heavy and a how-to is light. A tutorial takes the reader through a whole workflow in ten to thirty
minutes and ends by summarizing what they learned. A how-to is the shortest path to one result.

Rules (review):

- Teach through links. A how-to does not explain why something works. It links to the tutorial that teaches the topic
  and the concept page that explains it. A tutorial links to a concept page for the idea, or to its technical page for
  the mathematics, and does not repeat them.
- Write a tutorial only when the notebook works end to end on a dataset and teaches a concept. Everything else is a
  how-to.
- Give a how-to one task. If it needs two recipes, write two how-tos.
- Link to the page that owns a recipe instead of teaching it again.
- Call a page by its kind. A how-to says "this guide" and not "this tutorial".
- Name the class or function your code calls, with a role (for example `` {class}`.Coverage` ``), and not "the
  coverage tool".

## Write for your readers

Readers come from three backgrounds. Every page except a technical page has to work for all three. A technical page is
written for the data scientist, and for the student who wants the mathematics.

| Reader | Understands | Wants |
| ------ | ----------- | ----- |
| Data scientist | The concepts, and nothing about DataEval's implementation | To check that DataEval's interpretation of a concept matches their own, and to learn how to call the tools on their own data |
| Student | The basics of machine learning, and is new to the concepts in the documentation | To learn the concepts, and perhaps to apply them in their own studies |
| Policymaker | What they want to do, with no hands-on experience of coding or machine learning | To be convinced that DataEval is worth adding to their processes, and to learn which tools help them most |

These are reader backgrounds. They are not the personas in the metadata lines of a tutorial, although the names
overlap.

A reader may land on any page, from a search about a topic or from knowing DataEval and looking for a page directly.
No page is completely standalone, and every page should be understandable by a reader who has not read the rest.

Rules (review):

- Name the prior read when a page is best understood after another page. Do it at the start of the page, with a link
  and without a clause about the page's reliance on it (see the What to avoid section). As an alternative, make the
  introduction say that the page is a spinoff of the other page.
- In a how-to, put the prior read in the lead, where it counts toward the 120 words. In a tutorial, list it under
  `What you will need`.

## Write the prose

Narrative text is kept plain. Notebooks and getting-started pages are written to the reader in the second person. A
concept page is written in plain, neutral prose for a reader who is not a specialist, and a technical page in a
scientific register (see the Write about concepts section). The rules in this section apply to every page, except
where a rule names the pages it covers. They do not loosen the docstring rules in the docstrings section. Pages written
before this guide may not follow them yet. Bring a page into line when you edit its prose. A concept page that has not
been rewritten for non-specialists is the exception: its own merge request rewrites it (see the Rewrite an existing
page section).

### Voice

- In a notebook or a getting-started page, use the directive voice: "You should check ...", "You will create ...", "You
  can drop ...". Do not write "Note that one can ...", and do not describe what the library does when the sentence
  tells the reader to do something. A concept page and a technical page follow the Register rules in the Write about
  concepts section instead.
- Write short declarative sentences. Two plain sentences are better than one sentence with a colon, a dash and a
  dependent clause. A scientific register does not call for longer sentences, so this rule holds on a technical page
  too. A concept page follows the reading-level rules in the Write a concept page section instead.
- Write contractions out: "do not", "it is", "you will". A possessive `'s` is not a contraction and stays.
- Use American spelling. `codespell` is configured to convert British spellings.
- Say "dataset" and never "corpus". DataEval is a computer-vision library, and "corpus" reads as text terminology. In
  a core function that takes arrays, name what the function receives ("the input", "the codes").

### What to avoid

| Avoid | Write instead |
| ----- | ------------- |
| A metaphor or figurative framing: "retire the sentinels", "a factor sat out the analysis" | The plain verb: "replace the sentinels", "one factor is still dropped" |
| An em-dash aside or a trailing flourish | Two plain sentences, or cut it |
| Rhetorical stress: italics for emphasis, bold stress, "exactly", "simply", "genuinely", "quietly", "on your behalf" | Delete the word or the markup |
| A not-X-but-Y contrast, a one-line closer, a forced triad, filler or sales language | Say the point once. Keep a contrast that carries a real qualification |
| A clause that says what the page does with a page it links, or what the page is for: "and this page assumes it", "which this page builds on", "stating these is one purpose of this page" | Delete it. A link names the prior read. Say what the reader needs from it only when the page uses a specific term or result of it |
| A figurative heading, such as a numbered "lens" | A heading that names what the section does |
| Commented-out code or links left in a notebook | Remove them. Keep a commented alternative only when the text explains it |

The only em dash allowed is the separator in a Next steps entry (see the Next steps section).

`docs/tests/test_notebook_structure.py` fails on an em dash outside a Next steps entry, a contraction, "we", "us" and
"our", "corpus", and "simply", "genuinely", "quietly", "exactly" and "on your behalf", in the Markdown cells of a
notebook. It skips code spans, roles, link targets, math and fenced code. Review checks the rest, and checks the concept
and getting-started pages, which the test does not read.

### Emphasis

Do not use italics for emphasis. Use bold only at the first mention of a term that the page defines. Do not use bold
for a list-item label, a heading or stress. Use `*` for emphasis markup and never `_`, because a dunder such as
`__init__` is itself valid strong emphasis (`.markdownlint-cli2.yaml` enforces this).

These rules cover the cells of a table too. Do not bold a row label, and do not put an em dash in a cell. Write a column
heading in sentence case, with a capital on the first word only.

`docs/tests/test_notebook_structure.py` fails on italics, on a bold label that starts a list item or a paragraph
(`**Label:** text`), on a bold row label in a table and on a column heading in title case. Review checks that bold
marks the first mention of a term that the page defines.

### Claims, numbers and limits

- State every limit, assumption and caveat the reader needs, in plain words. Do not soften or remove a hedge when you
  edit for style.
- Quote a number in prose only after you have checked it against the executed output. Protect it with an assertion
  cell (see the code cells section).
- Do not state a cause you did not trace. Write what you measured.
- Do not describe a library behavior in a docstring or page without running it. A docstring once said that batch size
  never changes embeddings, and a test showed that it changes their last digits.
- Do not describe future work as if it were a feature ("to follow", "planned").

### Length and repetition

A reader who is learning something new is helped by repetition. Repeat the name of a thing and not the argument.

Rules (review):

- Write the full term wherever a short form could be read two ways. In a section about measuring performance, write
  "performance metrics" each time and not "metrics".
- Say each point once, as the table in the What to avoid section requires. Repeating a name does not mean repeating a
  claim.
- Balance the length. A page that is too long gets skimmed. A page that is too concise leaves the reader feeling that
  something is missing. In both cases the reader leaves without understanding the concept.

### Line length and Markdown

- Wrap Markdown at 120 columns. Tables are exempt (`.markdownlint-cli2.yaml`).
- Wrap the Markdown cells of a notebook at 120 columns, counting the `#` and the space that start each line. `ruff`
  ignores line length in `docs/source/notebooks`, so `docs/tests/test_notebook_structure.py` checks it. It skips a table
  row, the three metadata lines of a tutorial, which stay on one line each, and a line that is one unbreakable token,
  such as a long URL.
- Run `uv run nox -s lint` before you push. It runs `ruff`, `codespell` and `typos`.

## Structure a tutorial

A tutorial's sections come in this order. The headings are fixed strings. A how-to has its own structure, in the next
section.

| Section | Level | Required | Content |
| ------- | ----- | -------- | ------- |
| Title | H1 | yes | An imperative verb phrase, for example `Clean a dataset` |
| Opening | | yes | One or two sentences, then the three metadata lines below |
| `What you will do` | H2 | yes | The steps, as a list |
| `What you will learn` | H2 | yes | The outcomes, as a list |
| `What you will need` | H2 | yes | The prerequisites |
| `Introduction` | H2 | yes | Why the topic matters |
| `Setup` | H2 | yes | Imports and configuration |
| Working sections | H2 | yes | One per step, named for what the reader does |
| `Conclusion` | H2 | yes | What the reader did |
| `What you learned` | H2 | no | The takeaways |
| `Next steps` | H2 | yes | See the Next steps section |
| `On your own` | H2 | yes | How to repeat the analysis on the reader's own data |

The three metadata lines follow the opening, each on one line and in this form:

```text
Estimated time to complete: 15 minutes

Relevant ML stages: [Data Engineering](../getting-started/roles/ML_Lifecycle.md#data-engineering)

Relevant personas: [Data Engineer](../getting-started/roles/data_engineer.md)
```

List one or more personas, separated by commas. Base the estimate on how long the notebook takes to execute in the
docs build and on tutorials of similar length. `docs/tests/test_notebook_structure.py` checks the opening, the metadata
lines and the order of the sections.

## Structure a how-to

| Section | Level | Required | Content |
| ------- | ----- | -------- | ------- |
| Title | H1 | yes | An imperative verb phrase, for example `Create embeddings` |
| Lead | | yes | No heading. At most 120 words in up to three short blocks: the problem and the tool that solves it, with a link to its concept page, or to its API reference when no concept page covers it; when to use it, as a sentence or a short list; and any requirement beyond `pip install dataeval` |
| Working sections | H2 | yes | One per step, named for the action, for example `Create embeddings with PyTorch` |
| `Next steps` | H2 | yes | See the Next steps section |

The hidden Colab cell and the imports cell follow the lead, with no heading above them. The lead replaces the
`Problem statement`, `When to use`, `What you will need` and `Getting started` headings, so a how-to has none of them,
and none named `Introduction`, `Setup`, `Summary`, `What you learned`, `Key takeaways` or `Conclusion`. It ends with its
Next steps. If a closing paragraph holds something the reader needs, move it into the section where the reader needs it.

Keep a how-to short (review):

- Aim for 600 words or fewer of prose outside the Next steps list. Count the words of the markdown cells, without the
  headings. The four models in this guide, `h2_cluster_analysis`, `h2_deduplicate`, `h2_measure_divergence` and
  `h2_measure_label_independence`, run from 322 to 501 words.
- Stay on the task. Leave out topics the task does not need, and keep tests out of the visible page. A check that the
  result is right, such as a comparison of two paths or a proof that a number matches, goes in a hidden assertion cell
  and not in a section.
- Write a step as a short lead-in, the code, and at most two sentences on what to read in the output. The lead-in is at
  most two sentences, or one short list when the step implements a contract. Use five steps or fewer. A how-to that
  needs more is two how-tos.
- Treat more than 80 lines of code as a prompt to check the scaffolding: a dataset, a model or a helper that the recipe
  does not need. Hide it, as the code cell rules describe, or cut it. Do not cut the recipe's own cells.
- Cut an explanation of why something works and link the tutorial or concept page that owns it. Cut a sentence that
  repeats what a code line says or what an output just showed. Keep every limit, assumption and caveat.
- A how-to that needs more than the budget because it carries two tasks or several alternative paths is two how-tos. A
  how-to that has to teach a concept to be useful is a tutorial.

`docs/tests/test_notebook_structure.py` fails on a lead over 120 words, on more than five steps and on a boilerplate or
teaching heading, and warns on more than 600 words of prose. Review checks the rest.

## Write about concepts

Two kinds of page explain DataEval's ideas. A concept page explains an idea in clear and straightforward words that a
high school reader can follow. A technical page gives the mathematics and the method behind it, for a reader who wants
them. Every topic has a concept page. A topic has a technical page only when its formulas, or the details of its
method, need more than the concept page can say in words.

Scientific credibility comes from precision, qualification and reproducibility. It does not come from dense language
or from more mathematics, so plain words do not lower the standard of a claim. A concept page states each claim with
its scope and limits, and its technical page derives it. The two never disagree. The rules in this section hold on
both.

### Register

Rules (review):

- Explain a concept neutrally, clearly and directly. Get the reader up to speed on the topic quickly, and give the
  context they need to follow it. Neutral means no sales language and no emphatic language. A policymaker is convinced
  by what a tool claims, the scope that claim holds in and its limits, stated plainly.
- State what a method computes and what the result supports. Do not argue for the method. Do not write a rhetorical
  question, a slogan such as "garbage in, garbage out", or a sentence that explains a design choice the way an engineer
  would in a code review.
- Do not use the directive voice, or address the reader, to state a scientific fact. Write "DataEval computes ..." or
  "The statistic is ...". Address the reader only to give practical guidance, as in "Review the flagged samples before
  removing them."
- Use an analogy only when it makes an idea easier to see, and say where it stops holding. An analogy says that it
  compares the idea with something familiar. It is not the figurative framing that the What to avoid table bans, which
  puts a figurative word in place of the plain one.
- Keep a paragraph to one idea. Use one term, one capitalization and one citation format for a thing on every page.
- Name an output by what it is: a score, a bound, a p-value, a flag or a determination. Do not call the output of a
  deterministic rule a "judgment call".
- Give a heading the words a reader would search for. Write "Effect of bin width on correlation estimates", not "What
  a coarse cut costs a correlation".

### Claims

Every claim on a concept page or a technical page is one of the kinds below. Word it as the table shows, and do not
word one kind as another.

| Kind of claim | Wording |
| ------------- | ------- |
| Mathematical guarantee | Under assumptions A and B, the bound guarantees ... |
| Statistical evidence | The result provides evidence consistent with ... |
| Heuristic diagnostic | The method flags samples that may ... |
| Empirical tendency | This often occurs when ... |
| Implementation behavior | DataEval computes ... |
| Recommended practice | Review the samples before ... |

On a concept page, word each claim in plain words and keep its kind. "Under these conditions, the bound guarantees
..." stays a guarantee, and "The method flags samples that may ..." stays a heuristic.

Rules (review):

- Do not write "guarantees", "proves", "always", "never" or "strictly" unless the statement establishes an invariant or
  a mathematical result, and the page states the assumptions it holds under. A non-cryptographic hash can collide, so a
  matching hash is evidence of identical content and not a guarantee of it.
- Say what a claim depends on, such as the model, its training objective, the domain or the sample size.
- Present a property of a dataset as a finding to judge against the operational population, and not as an ideal that
  every dataset should meet.
- Distinguish a theoretical property from an empirical observation, and distinguish what DataEval implements from the
  general method.
- State the assumptions and limitations of a method where the page describes it.

### Visuals

Rules (review):

- On a concept page, show an idea in a figure when a picture shows it faster than words: a distribution and where a
  threshold falls on it, example images from each group, a before and an after, or the steps of a method.
- Make every chart with a script in `docs/`, as `docs/generate_parity_figures.py` does, and commit the script with the
  image. A figure that illustrates a definition may use constructed values, and its caption says so. A figure that
  shows what a tool finds on data uses real data.
- When a figure or its page quotes a value that DataEval computes, recompute the value in a test in `docs/tests`, as
  `docs/tests/test_bias_figures.py` does, so a change to the library cannot leave the figure stale.
- Save a chart as SVG on a white background, so it reads in the dark theme too.
- Draw the steps of a method with the `{graphviz}` directive rather than an image, and check it in both themes.
- Give every figure alt text that says what it shows, including the values a reader would read off it, and a caption
  that says what to look at. Label the marks or vary their shape, so that no meaning rests on color alone.

### Placement

Put each kind of content where its reader looks for it (review):

| Content | Where it goes |
| ------- | ------------- |
| What a tool measures and why it matters, the idea in words and figures, how to read a result, and every assumption and limit that changes what a result supports | Concept page |
| The mathematical formulation, the estimators, the assumptions in formal terms, derivations, calibration and power studies, and implementation choices that need more than one example | Technical page |
| How to run an evaluator, and a worked reading of its output on real data | Tutorial or how-to |
| Exact parameters, defaults, return types and implementation edge cases | API reference |
| The evidence level and the contraindications of each evaluator | Reference page (Validation evidence), linking the technical page that holds the study |

Link to the API reference and do not repeat its parameters.

## Write a concept page

### Reading level

Rules (review):

- Write for a high school reader, at about the 10th grade. Use everyday words and vary the length of your sentences.
- Do not write math. Write a quantity by its code name or in words, not as a Greek letter or a symbol. Say what a
  calculation does and what changes it, as in "the score falls as more of the images share one value". When the reader
  needs the steps, give all of them in the order they are done. The formula goes on the technical page.

`docs/tests/test_concept_pages.py` fails, on every concept page it does not exempt, on a sentence over 30 words, a
page average over 20 words per sentence, a paragraph over 8 sentences, and on math. These limits guard against long
sentences. They do not measure the reading level, which review judges.

### Vocabulary

Rules (review):

- Use a specialized term only when it names part of DataEval: a class, function, parameter, option value or output
  column, or the title of a concept page. Say everything else in everyday words. The `mi_value` column of `Balance`
  puts "mutual information" on the Dataset bias page, and the `"simpson"` method of `Diversity` puts the Simpson index
  there. The expected mutual information under chance names neither, so the concept page says that the score "is
  corrected for chance", and the technical page gives the term and its formula.
- Explain a term once on each page, at its first use, in a clause or a sentence of its own, never between a subject
  and its verb. Connect the plain name to the code name there: "mutual information, which `Balance` reports in the
  `mi_value` column". When the explanation needs more than two sentences, give one sentence and link to the page that
  explains it. A `{term}` link to the glossary may follow the explanation, but it does not replace it.
- Keep a qualifier that has no plain wording in its technical words, and explain it. A hedge outranks this vocabulary
  rule.

### Interpretation

Explaining what a number does not establish matters as much as explaining what it measures. For every metric it
covers, a concept page answers three questions (review):

1. What does it measure?
2. What can the result support?
3. What can it not establish?

A statistic is not a conclusion, and a flagged sample is not an error that must be removed. The decision belongs to
the reader.

### Order of a concept page

Answer these questions in this order (review):

1. What is this page about, and what questions does it help answer?
2. Why does the reader care?
3. How does it work? Give the idea in words and figures.
4. Which DataEval tools use it, and which of their choices change what a result means?
5. How does the reader read a result?
6. What are the assumptions and limits? State every one that changes what a result supports.
7. When should the reader use it, and where does it fit in a dataset evaluation?

The questions are not fixed headings. Give each section a heading that follows the heading rules. A short page may
answer adjacent questions in one section. A reader should understand the central idea, and what it means in practice,
within the first few paragraphs. Do not set a word count for a page.

Link to the technical page from the section where a reader would want more, and say in the sentence what the reader
finds there, as in "The formulas, and the correction for chance, are in
`[Dataset bias measures](DatasetBiasMeasures.md)`. Then give the technical pages a section of their own,
`The mathematics behind it`, that links each one and says what it holds, so a reader who wants the mathematics finds it
without reading the whole page. `docs/tests/test_concept_pages.py` fails on a rewritten concept page whose section does
not link each of its technical pages.

End a concept page with `The mathematics behind it` when it has a technical page, then `Related concept pages`, then
`See this in practice` (with `How-to guides` and `Tutorials` lists), then `References`, when they apply. List the
page's technical pages in a hidden toctree right after its title (see the Place a technical page in the navigation
section).

### Rewrite an existing page

- Write the new pages from the old page and the code, never from a summary of either.
- Put every limit on the concept page. Put every other claim, qualifier, number and citation of the old page on
  exactly one of the new pages, and add none without evidence. Check each against the code or the executed output
  before you move it.
- When a heading moves, update every link to its anchor. Point a link from a tutorial, a how-to or a getting-started
  page at the concept page unless its sentence is about the mathematics. A link to `#references` still resolves after
  its entry moves, so check each one by hand.
- `docs/tests/test_concept_pages.py` lists the pages not yet rewritten in `NOT_YET_REWRITTEN`. Remove a page from it
  in the merge request that rewrites the page.

## Write a technical page

A technical page gives the mathematics and the method behind one concept page. It reads like the user guide of SciPy
or scikit-learn: technical, objective and dry. It does not read as a design note, a tutorial or a pitch.

### Formulas and terms

Rules (review):

- Keep the terms of the source literature. Define each term on the technical page, even when its concept page defines
  it, since a reader may land on either page. When a distinction is subtle, give one representative example.
- Say what a formula computes before you give it, and define every symbol in the sentence after it, as in "where $p_i$
  is the share of samples in bin $i$".

### Order of a technical page

Answer these questions in this order (review):

1. Which concept page is the prior read? Link it in the first sentence (see the Write for your readers section).
2. What is the formulation? Give the definitions and the formulas.
3. Which estimators does DataEval use, and which implementation choices change a result? Give an example for each.
4. What are the assumptions in formal terms, and how does the method fail when one does not hold? Link each to the
   limit on the concept page that states it in plain words.
5. When a calibration, power or validation study exists, what does it show, for which designs and at what scope?

Leave out the motivation and the reading of results, which the concept page gives, and the parameters, which the API
reference gives. End with `References` when the page cites a source.

### Place a technical page in the navigation

A technical page belongs to one concept page. List it in a hidden toctree right after the title of that page, and not
in `docs/source/concepts/index.md`, so that the navigation shows it under its concept page. Sphinx files a toctree
under the section that holds it, so a toctree placed after a heading shows the technical page under that heading.
`docs/tests/test_concept_pages.py` fails on a page that two toctrees list.

## Write headings

These rules apply to every heading in a notebook. Apply them to the headings of other pages as well, including page
titles, the sidebar titles and captions of a toctree, and card titles.

| Rule | Statement | Example |
| ---- | --------- | ------- |
| Sentence case | Capitalize the first word and proper names only | `Marginal class probability shift`, not `Marginal Class Probability Shift` |
| Titles | Tutorials and how-tos use an imperative verb phrase. Omit the `How to` prefix. No `Introduction to`, no gerund, no colon subtitle | `Clean a dataset`, not `Introduction to data cleaning` |
| No numbering | No `Step 3:` and no `3.`. Position carries the order, and numbers go stale when steps move | `` Choose your level with `at()` ``, not `` Step 3: Choose your level with `at()` `` |
| Plain text | No bold, no em dash and no trailing colon. Use backticks only around an identifier | `Quick decision table`, not `**Quick decision table:**` |
| One H1, no skips | A notebook has one H1, and heading levels never skip | |
| Fixed template headings | Use the strings in the two structure tables | `What you will do`, not `What you'll do` |
| No teaching closer in a how-to | See the how-to structure | |
| Required sections present | Every required section in the structure tables exists | |

When you refer to a section in prose, name it: `see the "Measure your own factors" section`. Do not refer to it by
number.

`docs/tests/test_notebook_structure.py` checks the case, numbering, plain-text, title and template-heading rules. Review
checks that each heading names what the reader does.

## Write the Next steps section

Every notebook ends with `Next steps`. Each entry has this form, and the em dash is the only one allowed in
documentation prose:

```text
- [Embeddings](../concepts/Embeddings.md) — Learn what embeddings represent and how they are used across DataEval.
```

`docs/tests/test_notebook_structure.py` checks the entry form, the first two rules below and the link text. Review
checks the rest.

Rules:

- List two to four entries in a tutorial and two or three in a how-to.
- Include at most two concept pages and at most two notebooks.
- Choose the concept page of the evaluator or topic the notebook is about. Add a second only when the notebook relies
  on a second distinct idea. Leave out general pages, such as Acting on Results or Data Integrity, unless they are the
  topic.
- For a how-to, choose the tutorial that teaches the topic first, then the natural next task. For a tutorial, choose
  the how-to that applies its main step in depth, or the next tutorial in the learning path.
- Leave out a link the body already makes for a side detail, such as an optional setting or an alternative way to do
  the step. Keep the topic's concept page and the natural next task even when the body links them. Leave out a link to
  a notebook about an unrelated evaluator and a link to a notebook that is going to be removed.
- Use the exact title of the target page as the link text, and a one-sentence description. When the link has an
  anchor, use the heading that the anchor names, as the page shows it. Do not repeat the link text in the description.
  A tutorial and a how-to use the same form.

## Write the code cells

### Format

- Write the notebook as a `py:percent` script in `docs/source/notebooks`. The `.py` file is the committed source. The
  `.ipynb` file is generated and ignored by git.
- Copy the header from a neighboring notebook, including its `jupytext_version`.
- Do not run `nox -s docsync`. It rewrites every notebook, including ones you did not touch. `uv run nox -s docs`
  converts the scripts for you.
- Import from the public modules shown in the API reference. Never import from a module whose name starts with an
  underscore.
- Keep notebooks self-contained so they run on Colab: no helper imported from the repository. Use `maite-datasets` or
  a small synthetic dataset, and list what the reader needs under `What you will need` in a tutorial or at the end of
  the lead in a how-to.
- Keep scaffolding short. The recipe is the point of a how-to. Label a model or dataset that stands in for the
  reader's own as a stand-in.
- Hide scaffolding. Tag a cell that only builds a dataset or model for the example, and that the reader would replace
  with their own, with `tags=["hide-input"]`. The page shows the cell collapsed under "Show code cell source", the cell
  still runs, and the `.py` file and Colab show it in full. Do not hide a cell that is part of the recipe, and do not
  hide a cell whose code the text refers to.
- Comment only what is not obvious from the code, and keep the comment short.

### The Colab cell

Put the install line in a hidden cell at the start of the setup. List the extras and packages the notebook needs.

```python
# %% tags=["remove_cell"]
try:
    import google.colab  # noqa: F401

    # specify the version of DataEval (==X.XX.X) for versions other than the latest
    # %pip install -q dataeval maite-datasets
except Exception:
    pass
```

### Assertion cells

A sentence that states a result needs a check that fails when the result changes. Put the check in a hidden cell:

```python
# %% tags=["remove_cell"]
# TEST ASSERTION CELL ###
assert 0 < len(outliers) <= 0.05 * len(dataset)
```

The docs build executes a notebook whose code cells changed and fails if an assertion fails
(`nb_execution_raise_on_error`). Assert a threshold or a range for anything that varies between hardware or runs.
Training results differ between CPU and GPU, and some statistics vary slightly between runs. When you merge, trim or
delete a notebook, keep every assertion cell it had or replace it with an equivalent one.

In a how-to, the visible sections show the task and the assertion cells hold the tests.

### Seeds, devices and output

- Set the seed once near the top with `set_seed`. Set the device once with `set_device`, and do not pass `device=` to
  each extractor unless the example is about devices.
- Do not let the prose depend on output that varies between machines, such as paths, timings, the device or training
  results.
- The notebook cache is keyed on the code cells, comments included. Editing a code comment re-executes that notebook
  in the next build. A change in `src/` does not invalidate the cache locally, so run `uv run nox -e docs -- clean`
  when a library change could alter outputs.

## Create embeddings the standard way

Every notebook, page and docstring example that creates embeddings follows one recipe.
[Create embeddings](source/notebooks/h2_create_embeddings.py) runs it with PyTorch, ONNX and the extractors that
need no model.

```python
extractor = TorchExtractor(model, transforms=transforms, layer_name="avgpool")
embeddings = Embeddings(dataset, extractor=extractor, batch_size=64)
```

Rules (review):

1. Pass the dataset positionally and everything else by keyword: `Embeddings(dataset, extractor=..., batch_size=...)`.
2. Always pass `batch_size=` to `Embeddings`, so the value is visible in the cell. Set an extractor's own `batch_size`
   only to bound GPU memory, and say so.
3. Set the device once with `set_device`.
4. Subset the dataset and not the embeddings: `View(dataset, Limit(n))`.
5. Pass the `Embeddings` object itself to evaluators and `core` functions. Use `np.asarray(embeddings)` when you need
   a plain array. Never write `np.asarray(embeddings[:])`.
6. Build one `Embeddings` for each dataset and share it. Build one extractor for each configuration.
7. For PyTorch, use a pre-trained model, pass `transforms=` by keyword and name the embedding layer with `layer_name`.
   Never replace the head with an untrained layer.
8. For ONNX, mirror PyTorch: `to_encoding_model(path)`, then
   `OnnxExtractor(encoding_model, transforms=..., output_name=layer)`, with the same model and preprocessing as the
   PyTorch example.
9. Call `FlattenExtractor` a baseline wherever you use it. It suits small images, such as MNIST, and is not an
   assessment.
10. Fit `BoVWExtractor` explicitly on a reference set before it goes into `Embeddings` or `Duplicates`. An unfitted
    one fits on its first batch only.
11. Keep extractors that return one row for each detection, or a dictionary, out of `Embeddings`. That includes
    `ScoresExtractor` on a detection model, `DetectionGeometryExtractor`, `TorchExtractor(postprocess_fn=...)` and
    `ClasswiseUncertaintyExtractor`. Pass them to a drift detector as `extractor=`, or call them and pass the array.
    For `ClasswiseUncertaintyExtractor`, select one class's array from the result.
12. Do not rescale embeddings by hand. `Coverage` rescales them, and `coverage_adaptive` takes
    `force_unit_interval=True`.

`Embeddings` checks the row count of every batch. A matching count does not prove that each row belongs to the image
at the same position, so rule 11 matters even when no error is raised. Different batch sizes can change embeddings in
their last digits. They do not change them otherwise.

## Links, roles and fences

### Roles

Write roles in the MyST spelling in Markdown, and in the reST spelling in docstrings.

| Where | Spelling | Example |
| ----- | -------- | ------- |
| Markdown pages and notebook cells | MyST | `` {class}`.Coverage` ``, `` {func}`.cluster` ``, `` {meth}`.Metadata.agg` ``, and the same form for `attr`, `mod`, `term` and `doc` |
| Docstrings | reST | `` :class:`~dataeval.scope.Coverage` `` |

`docs/tests/test_doc_markup.py` fails when a reST role appears in Markdown, because Sphinx renders it as literal text.
`docs/tests/test_doc_cross_references.py` resolves every role target against the public API. A role that points at a
private member fails it, so write a private name as plain code, such as `_bin`.

### Links

- Link to a notebook by its source path: `./h2_create_embeddings.py` from another notebook and
  `../notebooks/h2_create_embeddings.py` from a concept page. Never link to the `.html` or `.ipynb` file.
- Use the exact title of the target page as the link text, or the heading that an anchor names. When you retitle a page,
  search for the old title and update every link that repeats it. `docs/tests/test_notebook_structure.py` checks the
  links in Next steps.
- Heading anchors are generated to depth 4, and the docs build fails on a missing anchor. Prefer a link to a page over
  a link to a section of a notebook. Links from outside the documentation to a section cannot be checked, and they
  break when you rename the heading.
- Use an explicit label, `(name)=` on the line before a heading, for an anchor that must survive a rename.

### Fences and admonitions

- Put the opening and the closing fence of a directive on lines of their own. Do not put text on the fence line.
- A fence closes only with a fence of the same length or longer. Put a code example that uses three backticks inside a
  directive that uses four.
- Use `:::{note}` or a backtick fence for admonitions.

`docs/tests/test_doc_markup.py` checks that every fence closes the block it opened and that no code block is empty. When
you re-wrap a paragraph by script, stop at fence lines, or the script joins them into the text.

## Register, rename or remove a notebook

### Add a notebook

1. Add the file name to the `toctree` of the matching section in `docs/source/tutorials/index.md` or
   `docs/source/how-to/index.md`.
2. Add a row to the list table of that section, copying a neighboring row. The title comes from the notebook's H1 when
   you write `[](../notebooks/<name>.py)`. Add a one-sentence description and the Colab badge.
3. Define the Colab reference at the end of the page, for example
   `[label]: https://colab.research.google.com/github/aria-ml/dataeval/blob/docs-artifacts/<version>/notebooks/<name>.ipynb`.
4. Link the notebook from the concept page it belongs to, under `See this in practice`.

### Rename or remove a notebook

- Search every reference with `git grep -n <name>`, and update the toctree entry, the list row, the Colab reference
  and every link in the same commit.
- The Colab link points at the artifacts of the last release, and the release script rewrites only the version in the
  URL. The file name in the URL must therefore be right. A new or renamed notebook does not open from its badge until
  the next release publishes it.
- A rename changes the published address. The documentation has no redirects.
- Check the open merge requests for new links to the old name before you merge the rename.

## Write docstrings

- Use numpydoc. Write full blocks (Parameters, Returns, Raises, Notes, Example) on every public member, including
  dunder methods and property setters. Give the reason for a design choice in the docstring.
- Write a one-line summary, or a short paragraph, on a private member. Do not add Parameters or Returns sections.
- Run the examples in docstrings with `uv run nox -s doctest`, and pass `batch_size=` to `Embeddings` in them.
- Edit a public docstring only when its content is wrong, and say in the merge request that the edit is a correctness
  fix.

## Check your work

Run the checks that apply before you open a merge request.

| Command | What it checks |
| ------- | -------------- |
| `uv run nox -s lint` | `ruff`, `codespell` (American spelling) and `typos` |
| `uv run nox -s doctest -- docs/tests` | The documentation tests: reST roles in Markdown, fence closing, role targets, deprecated documentation, cited sources, the quickstart and "New in" code, the notebook cache inputs, the reading level and math of the concept pages and the section that links their technical pages, the values their figures quote, and the headings, template sections, Next steps, voice, emphasis and line width of the notebooks |
| `uv run nox -s type` | `pyright` over `src`, `tests`, `verification`, `docs/tests` and `docs/source/notebooks`. Run it after you change a code cell in a notebook or a test, because it checks them too |
| `npx --yes markdownlint-cli2 '*.md' 'docs/**/*.md' '#node_modules'` | The Markdown rules that CI enforces, such as 120 columns, one blank line between blocks and no repeated heading in a page. Run it after every change to a `.md` file. It needs Node, and `npx` fetches the tool on first use |
| `uv run nox -s docs` | Converts the notebooks, executes the ones whose code cells changed, runs their assertions and builds the site with `--fail-on-warning`, which catches broken links, anchors and toctree entries |
| `uv run nox -s docs -- skip` | The same build without executing notebooks, for a change to prose only |
| `uv run nox -e docs -- clean` | Clears the notebook cache and re-executes everything, for a library change that could alter outputs |
| `uv run nox -s doctest` | The examples in docstrings, and the documentation tests |

What is not automated today: how plain and directive a sentence is, whether bold marks a first mention, what a heading
or a Next steps description says, the choice of Next steps links, the `See this in practice` lists of the concept
pages, the voice of the concept, technical and getting-started pages, the reading level and vocabulary of a concept
page, whether a limit on a technical page is also on its concept page, the order of the questions a concept page or a
technical page answers, whether a page names its prior read, whether a term is written in full and the 600-word limit
(it warns). A reviewer checks them.

A notebook that needs more memory than your machine has cannot execute in your local docs build. Run its cells one at
a time instead, and rely on the CI docs job for the full run. Say in the merge request what you could and could not
run.

## Review a prose-only change

A change that only rewrites wording must leave these unchanged in every notebook: code cells, headings, link targets,
roles, labels, numbers and the values in tables. It must also leave the three tutorial metadata lines and the Next
steps separators as they are. The emphasis and the column heading case of a table follow the rules above, so the pass may
change them.

Compare the before and after trees to confirm it. Read the diff for sentences that gained a condition or lost a hedge.
"We recommend using image embeddings" becoming "Use image embeddings if you can" adds a condition and is a wording
change that alters the meaning.

## Open a documentation merge request

- Start the title with `[docs]`, and write it so that it reads as a changelog entry. The changelog is generated from
  the title and from commit subjects. [BRANCHING.md](../BRANCHING.md) explains the prefixes.
- Make one deliverable for each merge request. Do not bundle unrelated documentation changes, because they become one
  changelog line.
- Write each commit message as one line, `[docs] Subject`, with no body and no trailer.
- Leave the cache alone. CI decides what to re-execute.
- List the checks you ran and the ones you could not run.
