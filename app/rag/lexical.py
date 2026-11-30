"""Shared lexical preprocessing for BM25 indexing and querying."""

import jieba


_tokenizer = jieba.Tokenizer()


def tokenize_text(text: str) -> str:
    """Separate Chinese words, discard punctuation, and lowercase Latin text."""
    tokens = _tokenizer.lcut(text, cut_all=False)
    return " ".join(
        token.strip().lower()
        for token in tokens
        if any(character.isalnum() for character in token)
    )
