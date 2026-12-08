Changes on `main` since DLMKit 0.2.2 that no release contains yet. At the next release this file becomes the note of that version.

## Fixed

- On the documentation site, list items that followed an indented paragraph inside a list item were shown as one paragraph with their markers as text (in "Block diffusion", "Likelihood bound" and "Benchmarks"); they render as lists again. CI now also reads the built pages and fails on a code fence or a list marker shown as text, and on a page whose numbers of code blocks and headings differ from its source's.
