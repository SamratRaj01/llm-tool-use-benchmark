import pytest
from corpus import Corpus, split_passages


def make(tmp_path, **docs):
    d = tmp_path / "mini" / "docs"
    d.mkdir(parents=True)
    for name, text in docs.items():
        (d / f"{name}.txt").write_text(text)
    return Corpus("mini", root=tmp_path)


def test_search_ranks_relevant_document_first(tmp_path):
    c = make(tmp_path, Bridge="The bridge opened in 1890.", River="The river is long and opened to boats.")
    assert c.search("When did the bridge open? opened")[0]["title"] == "Bridge"


def test_title_is_searchable_and_no_match_is_empty(tmp_path):
    c = make(tmp_path, Forth="It opened in 1890.")
    assert c.search("Forth")[0]["title"] == "Forth"
    assert c.search("zebra") == [] and c.search("") == []


def test_sets_are_swappable_and_empty_set_is_a_clear_error(tmp_path):
    make(tmp_path, A="Alpha.")
    with pytest.raises(FileNotFoundError, match="no .txt or .md"):
        Corpus("other", root=tmp_path)


def test_passages_respect_word_limit():
    parts = split_passages("One two three. " * 100, max_words=30)
    assert len(parts) == 10 and all(len(p.split()) <= 30 for p in parts)
