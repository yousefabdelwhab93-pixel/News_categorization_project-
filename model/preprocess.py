"""
model/preprocess.py

Text preprocessing utilities used at inference time.
This MUST mirror exactly the cleaning steps used during training in the
Jupyter notebook (Section 4: Preprocessing), otherwise predictions will be
inconsistent with what the model learned on.
"""

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure required NLTK resources are available (no-op if already downloaded)
for resource in ["stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

_STOP_WORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """
    Clean a raw news article / text snippet for TF-IDF inference.

    Steps (identical to training pipeline):
      1. Lowercase
      2. Remove punctuation/digits/special characters
      3. Collapse whitespace
      4. Remove stopwords + short tokens
      5. Lemmatize remaining tokens

    Args:
        text: Raw input string (article text, headline, or pasted content).

    Returns:
        Cleaned, lemmatized, space-joined string ready for TF-IDF vectorization.
    """
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()
    tokens = [
        _LEMMATIZER.lemmatize(t)
        for t in tokens
        if t not in _STOP_WORDS and len(t) > 2
    ]
    return " ".join(tokens)


def extract_text_from_url(url: str) -> str:
    """
    Best-effort extraction of main article text from a URL, for the
    Streamlit app's optional "paste a URL" input mode.

    Uses a simple requests + regex-stripped-HTML approach to avoid heavy
    dependencies. For production use, a dedicated library (e.g. newspaper3k,
    trafilatura) would give cleaner extraction.

    Args:
        url: A web URL pointing to a news article.

    Returns:
        Extracted visible text (best-effort, may include some boilerplate).
    """
    import requests
    from html.parser import HTMLParser

    class _TextExtractor(HTMLParser):
        def __init__(self):
            super().__init__()
            self._skip = False
            self.text_parts = []

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style", "noscript"):
                self._skip = True

        def handle_endtag(self, tag):
            if tag in ("script", "style", "noscript"):
                self._skip = False

        def handle_data(self, data):
            if not self._skip:
                stripped = data.strip()
                if stripped:
                    self.text_parts.append(stripped)

    response = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
    response.raise_for_status()

    parser = _TextExtractor()
    parser.feed(response.text)
    return " ".join(parser.text_parts)
