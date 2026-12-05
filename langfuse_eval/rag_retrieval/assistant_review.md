# Assistant review of the 40-question verification sheet (issue #255)

Reviewer: the supervising assistant (an LLM), 2026-12-05. This is NOT human verification. No
`verified` flag was changed: `questions.yaml` still has `verified: false` everywhere, and run
descriptions still report "0 of 127 human-verified". Report this as an LLM pre-check, never as the
human-verified share.

Method: each evidence quote was compared with the text of the original PDF page (pdfplumber,
independent of the VLM parse that the quotes came from); figure tables were also looked at as
rendered images; unanswerable questions were checked for the named entities across all 11 PDFs.

## Verdicts (40 questions)

- **correct (36)**: fact-004, fact-021, fact-041, fact-059, fact-051, fact-038, fact-003,
  fact-024, table-017, table-009, table-013, table-015, table-019, table-010, multi-015,
  multi-006, multi-020, multi-010, multi-014, multi-016, multi-002, multi-009, cross-003,
  cross-006, cross-008, cross-009, cross-013, cross-011, unans-012, unans-007, unans-003,
  unans-004, unans-005, unans-008, unans-006, unans-010.
- **wrong (2)**:
  - `table-005`: the quote `| 225 | Airplane | 404 | Swimming Pool |` is a parser misreading. The
    Runway table (gradcam.pdf p. 20, Fig. 21b) lists the negative concept Swimming Pool under
    neuron 494; there is no neuron 404 in that table, and no row "225 Airplane".
  - `table-020`: the quote rows (78 Book, 518/517/158 Shelf) are a parser misreading. The positive
    concepts in Fig. 9a (gradcam.pdf p. 11) are Book (78), Book (318), Striped (502), Shelf (311),
    Swirly (156), so the stored evidence and any reference answer built from it are incomplete.
- **ambiguous (2)**:
  - `cross-005`: the question asks about participant recruitment and the tasks; the evidence
    quotes cover recruitment only (the SIMXAI task is not in the gold passage).
  - `cross-004`: "differ in their assessment" is a loose framing; the sanity checks paper in fact
    reports that Grad-CAM passes its tests, so the two papers do not clearly disagree.

Totals: 36 correct, 2 wrong, 2 ambiguous.

## Whole-set mechanical check (127 questions, 149 evidence quotes)

Every non-unanswerable evidence quote was matched against its gold page of the original PDF.
Only `table-005` and `table-020` have numbers that are missing from the page. Quotes that are
mostly LaTeX could not be matched by text and were not checked mechanically: fact-001, fact-018,
fact-022, fact-032, fact-037, table-011, multi-001, multi-007, multi-013, cross-012. Tables that
are figures (images) can only be checked for their numbers, as above.

## Recommendation

Drop or rewrite `table-005` and `table-020`, and treat `cross-005` and `cross-004` as
ambiguous. Other table-from-figure questions drawn by the VLM may carry the same misreading even
though their numbers matched, so keep a human pass over the table questions.
