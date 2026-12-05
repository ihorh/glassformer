# Contributing to the Book

This file holds the conventions for writing the book's pages: how the text
flows and what it calls the book's parts. [README.md](README.md) says who the
book is for.

## Flow and Voice

- **Say how a new view relates to the last one.** Introduce a chart before it
  appears. When two views look alike, such as attention scores and attention
  weights, say what the second one adds.
- **It reads as a book, not a site.** The text names the book's parts as
  [Names for Parts of the Book](#names-for-parts-of-the-book) lists them.
- **Use an approximate number where the exact one doesn't matter,** as in
  "just under 20,000 parameters".
- **Structure is welcome:** bullet points, bold lead-ins, and now and then a
  table.

## Names for Parts of the Book

The book's text names its parts the same way everywhere. This file says
"page" for an `st.Page` in `main.py`, because that's what a contributor edits.
The book's text never says "page".

| In `main.py` | In the book's text | Example |
|---|---|---|
| The whole app | the book | "In this book we train small transformers" |
| The Overview page | the introduction | "the three tasks from the introduction" |
| A group between the Introduction and Appendices groups | a chapter | "later in this chapter" |
| A page in a chapter | a section | "this section", "the next section" |
| A page under Appendices | an appendix | "this appendix" |
| A `##` heading inside a page | its title alone | "All Eight Passes, below" |

- **Name a section or an appendix by its title, with a link,** and put the
  word before it: `the section [Running the Model](/running-the-model)` or
  `the appendix [Reading a Model](/reading-a-model)`. The address is the
  page's `url_path` in `main.py`. In a Markdown page, this form is all you
  need, since `main.py` makes the link open in the same tab. In a Python page,
  `st.markdown` would open such a link in a new tab, so write the link as HTML
  and pass `unsafe_allow_html=True`:
  `<a href="/running-the-model" target="_self">Running the Model</a>`.
- **Point to a chapter by where it sits,** such as "this chapter" or "a later
  chapter". A chapter has no address of its own to link to.
- **About is outside the book,** so the text never points to it.
