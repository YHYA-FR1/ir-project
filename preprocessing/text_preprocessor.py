"""Text preprocessing implementation."""

from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

from utils.schemas import Tokens


@runtime_checkable
class Preprocessor(Protocol):
    def preprocess(self, text: str) -> Tokens:
        ...


class TextPreprocessor:
    """NLTK-based text preprocessor."""

    def __init__(self) -> None:
        self.stop_words = set(stopwords.words("english"))
        self.stemmer = PorterStemmer()

    def preprocess(self, text: str) -> Tokens:
        # lowercase
        text = text.lower()

        # remove punctuation and special chars
        text = re.sub(r"[^a-z0-9\s]", " ", text)

        # tokenize
        tokens = word_tokenize(text)

        # remove stopwords
        tokens = [t for t in tokens if t not in self.stop_words]

        # stemming
        tokens = [self.stemmer.stem(t) for t in tokens]

        return tokens


class PlaceholderTextPreprocessor:
    def preprocess(self, text: str) -> Tokens:
        return text.lower().split()