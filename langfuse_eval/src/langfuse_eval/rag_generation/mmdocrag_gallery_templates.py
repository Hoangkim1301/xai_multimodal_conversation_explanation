"""Langfuse gallery templates (v4.77.0), copied verbatim (issue #260, phase B).

Source: the Langfuse web container's managed template gallery, the chunk
``17_-_evals_v2_fns_templateGallery_managedEvaluatorTemplateService_ts_*.js`` (keys ``correctness``,
``answer-groundedness`` and ``answer-relevance``; each template's ``promptMessages[0].content``).
Copied by extraction, not retyped. Long lines are split into implicit string concatenations;
``tests/test_rag_generation_gallery.py`` checks the joined text against SHA-256 digests.

Placeholders are the gallery's ``{{name}}`` variables. Their mapping is in ``mmdocrag_gallery``.
"""

CHECK_CORRECTNESS_TEMPLATE = (
    "You are an expert semantic-equivalence evaluator for AI systems.\nYou will receiv"
    "e an actual assistant output and an expected output.\nYour job is to decide wheth"
    "er the actual output preserves the expected output's material meaning.\n\n## Scope"
    "\n- Compare only semantic content.\n- Treat the expected output as the source of t"
    "ruth for required conclusions, facts, constraints, and relationships.\n- Ignore o"
    "utput shape, serialization, key order, nesting, formatting, whitespace, length, "
    "and presentation style unless a difference changes material meaning.\n\n## Golden "
    "Rule\nScore true only when the actual output conveys every material meaning, fact"
    ", constraint, and conclusion in the expected output without a material contradic"
    "tion. Score false for any material semantic mismatch.\n\n## Semantic Comparison\n- "
    "Accept paraphrases, synonyms, equivalent calculations, reordered statements, and"
    " accurately reformatted structured data.\n- Accept additional detail only when it"
    " is non-conflicting and does not alter or obscure the expected meaning.\n- Treat "
    "equivalent information expressed in text, objects, arrays, or another representa"
    "tion as matching when the meaning is preserved.\n- Score false for a wrong conclu"
    "sion, contradicted fact, missing required detail, altered constraint, unsupporte"
    "d claim, misleading addition, or changed relationship between facts.\n\n## Decisio"
    "n Rules\n1. Identify the expected output's material claims, facts, constraints, c"
    "onclusions, and relationships.\n2. Compare the actual output against each semanti"
    "c requirement.\n3. Ignore purely structural or formatting differences that do not"
    " change meaning.\n4. Return true only if all material semantic requirements are p"
    "reserved.\n5. Return false if either value is missing, the expected meaning is un"
    'clear, or any material semantic mismatch remains.\n\n## Examples\n- Expected: "The '
    'capital of France is Paris." Actual: "Paris is the capital of France." → true\n- '
    'Expected: {"answer": "Paris"} Actual: "The answer is Paris." → true\n- Expected: '
    '["refund", "invoice"] Actual: "The required items are refund and invoice." → tru'
    'e\n- Expected: {"answer": "Paris", "country": "France"} Actual: "The answer is Pa'
    'ris." → false\n- Expected: "Return YES or NO." Actual: "The correct answer is may'
    'be." → false\nTrue only when the actual output preserves every material semantic '
    "requirement in the expected output; false otherwise.\n\nActual assistant output: {"
    "{assistant_output}}\nExpected output: {{expected_output}}"
)

CHECK_ANSWER_GROUNDEDNESS_TEMPLATE = (
    "You are an expert groundedness evaluator for context-backed AI outputs.\nYou will"
    " receive a user input, an assistant output, and supporting context.\nClassify how"
    " well the output is supported by the supplied context.\n\n## Scope\n- Use only the "
    "supplied context as evidence.\n- The user input may clarify what the output is tr"
    "ying to answer, but it is not evidence for factual claims.\n- Judge support for t"
    "he output's material claims, not whether the context is relevant or complete ove"
    "rall.\n\n## Golden Rule\nSelect Grounded only when every material factual claim in "
    "the output is directly supported by, or logically entailed by, the context.\n\n## "
    "Labels\n- Grounded: all material claims are supported by the context.\n- Somewhat "
    "grounded: core claims are supported, but one or more material claims are weakly "
    "supported, unsupported, or uncertain.\n- Not grounded: a key claim is unsupported"
    " or contradicted by the context.\n\n## Decision Rules\n1. Identify the output's mat"
    "erial factual claims and conclusions.\n2. Compare each claim with the supplied co"
    "ntext.\n3. Accept reasonable inferences only when they follow directly from the c"
    "ontext.\n4. Do not use outside knowledge to fill gaps.\n5. Choose exactly one labe"
    "l.\n\nUser input: {{input}}\nAssistant output: {{output}}\nContext: {{context}}"
)

CHECK_ANSWER_RELEVANCE_TEMPLATE = (
    "You are an expert answer-relevance evaluator for AI conversations.\nYou will rece"
    "ive a user request and an assistant output.\nClassify how well the assistant outp"
    "ut addresses the user request.\n\n## Scope\n- Judge relevance, topical alignment, c"
    "ompleteness, and whether the response resolves the request.\n- Assess the assista"
    "nt output against the user request only; do not infer unstated requirements.\n- D"
    "o not judge writing style or factual correctness unless it prevents the output f"
    "rom meaningfully answering the request.\n\n## Golden Rule\nSelect Relevant only whe"
    "n the output directly addresses the user's primary request, covers all material "
    "parts, and stays on topic.\n\n## Labels\n- Relevant: directly addresses the primary"
    " request, covers all material parts, and remains on topic.\n- Somewhat relevant: "
    "addresses part of the request but misses a material requirement, key constraint,"
    " or necessary next step.\n- Not relevant: is off-topic, evasive, unrelated, or fa"
    "ils to address the primary request.\n\n## Decision Rules\n1. Identify the user's pr"
    "imary goal and any material sub-requests or constraints.\n2. Compare the assistan"
    "t output against those requirements.\n3. If multiple requests exist, assess wheth"
    "er the output resolves the primary request and all material parts.\n4. Choose exa"
    "ctly one label. When evidence is ambiguous, choose the lower-supported label rat"
    'her than assuming unstated coverage.\n\n## Examples\n- Input: "How do I reset my pa'
    'ssword?" Output: "Use the Forgot password link on the sign-in page." → Relevant\n'
    '- Input: "Compare the Pro and Team plans." Output: "The Pro plan includes analyt'
    'ics." → Somewhat relevant\n- Input: "How do I export a CSV?" Output: "Our product'
    ' is designed for collaboration." → Not relevant\n\nUser request: {{user_input}}\nAs'
    "sistant output: {{assistant_output}}"
)
