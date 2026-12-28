import pytest

from app.chunking import clean_text, split_text


def test_empty_text_gives_no_chunks():
    assert split_text("   \n\n ") == []


def test_short_text_is_one_chunk():
    assert split_text("Hello world.", 100, 10) == ["Hello world."]


def test_chunks_respect_size_with_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = split_text(text, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


@pytest.mark.parametrize("overlap", [1, 4, 9])
def test_full_paragraph_after_overlap(overlap):
    chunks = split_text("abcdefghij\n\n0123456789", chunk_size=10, overlap=overlap)
    assert all(len(c) <= 10 for c in chunks)
    assert all(a[-overlap:] == b[:overlap] for a, b in zip(chunks, chunks[1:]))
    assert chunks[0] + "".join(c[overlap:] for c in chunks[1:]) == "abcdefghij 0123456789"


def test_overlap_shares_text_between_neighbours():
    text = " ".join(f"Fact{i} about the scheme." for i in range(100))
    chunks = split_text(text, chunk_size=200, overlap=60)
    first_words = set(chunks[0].split()[-4:])
    assert first_words & set(chunks[1].split()[:8])


def test_hindi_sentences_split_on_danda():
    text = "यह पहला वाक्य है। " * 60
    chunks = split_text(text, chunk_size=100, overlap=0)
    assert len(chunks) > 1
    assert all(c.endswith("।") for c in chunks)


def test_very_long_token_is_cut():
    chunks = split_text("x" * 1000, chunk_size=300, overlap=0)
    assert all(len(c) <= 300 for c in chunks)
    assert split_text("abcdefghij", 6, 2) == ["abcdef", "efghij"]


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=10, overlap=10)


def test_clean_text_normalises_whitespace():
    assert clean_text("a  \t b\r\n\r\n\r\n\r\nc") == "a b\n\nc"
