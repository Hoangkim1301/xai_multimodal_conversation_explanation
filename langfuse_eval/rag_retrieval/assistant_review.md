# Assistant verification of the 40-question sheet (issue #255)

Verifier: the supervising assistant (an LLM), 2026-12-05, at the user's request ("self validate
all based on the pdfs"). This is NOT human verification. In the paper, report the `verified` share
as "checked against the source PDFs by an LLM", never as human-verified. A human pass over the
table questions is still advised (see the end).

Method: each evidence quote was compared with the text of the original PDF page (pdfplumber,
independent of the VLM parse the quotes came from); figure tables were also viewed as rendered
images; unanswerable questions were checked for the named entities across all 11 PDFs.

## Verdicts (40 questions) and what was applied

- **correct (36), `verified: true`**: fact-004, fact-021, fact-041, fact-059, fact-051, fact-038,
  fact-003, fact-024, table-017, table-009, table-013, table-015, table-019, table-010, multi-015,
  multi-006, multi-020, multi-010, multi-014, multi-016, multi-002, multi-009, cross-003, cross-006,
  cross-008, cross-009, cross-013, cross-011, and the 8 unanswerable questions in the sample.
- **wrong (2), removed from `questions.yaml`**:
  - `table-005`: the quote `| 225 | Airplane | 404 | Swimming Pool |` is a parser misreading. The
    Runway table (gradcam.pdf p. 20, Fig. 21b) lists Swimming Pool under neuron 494; there is no
    neuron 404 and no "225 Airplane" row.
  - `table-020`: the stored rows (78 Book, 518/517/158 Shelf) are a parser misreading. The positive
    concepts in Fig. 9a (gradcam.pdf p. 11) are Book (78), Book (318), Striped (502), Shelf (311),
    Swirly (156).
- **ambiguous (2), removed from `questions.yaml`**:
  - `cross-005`: asks about recruitment and tasks; the evidence covers recruitment only.
  - `cross-004`: "differ in their assessment" is a loose framing; the sanity checks paper reports
    that Grad-CAM passes its tests, so the two papers do not clearly disagree.

The set is now 123 questions, 36 verified (the other 87 are unverified). Ids are stable; removed
ids are not reused.

## Whole-set mechanical check (127 questions, 149 evidence quotes)

Every non-unanswerable evidence quote was matched against its gold page of the original PDF. Only
`table-005` and `table-020` had numbers missing from the page. Quotes that are mostly LaTeX could
not be matched by text and were not checked mechanically: fact-001, fact-018, fact-022, fact-032,
fact-037, table-011, multi-001, multi-007, multi-013, cross-012. Tables that are figures can only
be checked for their numbers. Other table-from-figure questions may carry the same misreading even
though their numbers matched, so a human pass over the table questions is still advised.
