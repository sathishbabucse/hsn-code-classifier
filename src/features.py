"""
Text -> numbers.

Only bag-of-words style features taught in class are used:
  * word TF-IDF  (unigrams + bigrams)          e.g. "ball bearing", "solar cell"
  * character TF-IDF (3 to 5 letter pieces)    makes the model tolerant to typos,
                                               plurals and abbreviations ("bearng", "bearings")
No word embeddings, BERT or deep learning.
"""

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

# Words that appear on invoices but say nothing about WHAT the product is
INVOICE_NOISE = r"\b(qty|nos|pcs|units?|sets?|sr|no|part|model|make|type|rev|po|as per)\b"


def clean_text(text: str) -> str:
    """Lower-case, remove model / part numbers and invoice noise words."""
    text = str(text).lower()
    text = re.sub(r"\b[a-z]{0,3}-?\d[\w-]*\b", " ", text)   # model numbers like XE-8100, 6, 2u
    text = re.sub(INVOICE_NOISE, " ", text)
    text = re.sub(r"[^a-z&\- ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def make_vectorizer(max_word_features=None, max_char_features=None) -> FeatureUnion:
    word = TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2),
                           sublinear_tf=True, max_features=max_word_features)
    char = TfidfVectorizer(preprocessor=clean_text, analyzer="char_wb", ngram_range=(3, 5),
                           sublinear_tf=True, min_df=2, max_features=max_char_features)
    return FeatureUnion([("word_tfidf", word), ("char_tfidf", char)])
