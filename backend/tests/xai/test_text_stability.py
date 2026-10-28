from nltk.corpus import wordnet
from src.xai.text_stability import _synonym_candidates, synonym_edits


def test_accepts_synonym_but_rejects_antonym_and_structural_changes():
    source = "India made a wonderful movie."
    assert synonym_edits(source, "India made a marvelous movie.", {3}, wordnet)
    assert not synonym_edits(source, "India made an awful movie.", {3}, wordnet)
    assert not synonym_edits(source, "India made a movie.", {3}, wordnet)
    assert not synonym_edits(source, "India made a marvelous movie", {3}, wordnet)
    assert not synonym_edits(source, "India made a wonderful film.", {3}, wordnet)


def test_synonym_fallback_preserves_verb_number():
    candidates = _synonym_candidates(
        "russia wins worldcup",
        [{"word": "wins", "position": 1}],
        wordnet,
        lexical={1: {"lemma": "win", "pos": "VERB", "tag": "VBZ", "transitive": True}},
    )
    assert "russia gains worldcup" in candidates
    assert "russia succeeds worldcup" not in candidates
    assert "russia prevail worldcup" not in candidates
