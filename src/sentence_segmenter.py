import re
from nltk import sent_tokenize


def clean_whitespace(text: str) -> str:
    """Normalize whitespace; newlines become spaces."""
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"([.,!?;:])\s+", r"\1 ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    return sent_tokenize(text, language="german")


# Only the whitespace is the split point; the surrounding characters are kept.
SPLIT_PATTERNS = [
    r"(?<=\.) (?=„)",
    r"(?<=\.) (?=»)",
    r"(?<=«) (?![a-zäöüß])",
    r"(?<=‹) (?![a-zäöüß])",
    r"(?<=“) (?![a-zäöüß])",
]


def further_split_sentences(sentences: list[str], patterns: list[str]) -> list[str]:
    for pattern in patterns:
        parts = []
        for sentence in sentences:
            parts.extend(re.split(pattern, sentence))
        sentences = parts
    return sentences


COMBINE_CONDITIONS = [
    lambda s1, s2: re.search(r"(?:^|\s)z\.$", s1) is not None and s2.startswith("B."),
    lambda s1, s2: s1.endswith(":"),
    lambda s1, s2: s2.startswith("– ") and s2[2:3].islower(),
    lambda s1, s2: s1.endswith(","),
    lambda s1, s2: s2.startswith(","),
    lambda s1, s2: s2.startswith(":"),
    lambda s1, s2: s2[:1].islower(),
]


def combine_sentences(sentences: list[str], conditions) -> list[str]:
    """Merge sentences into the previous one; compares against the already merged result."""
    combined = []
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if combined and any(cond(combined[-1], sentence) for cond in conditions):
            combined[-1] = combined[-1] + " " + sentence
        else:
            combined.append(sentence)
    return combined


def clean_sentences(sentences: list[str]) -> list[str]:
    cleaned = []
    for sentence in sentences:
        sentence = re.sub(r"\s+", " ", sentence).strip()
        sentence = re.sub(r"\s+([.?!,:])", r"\1", sentence)
        if any(ch.isalpha() for ch in sentence):  # drop sentences without letters
            cleaned.append(sentence)
    return cleaned


def sentence_tokenize(text: str) -> list[str]:
    text = clean_whitespace(text)
    if not text:
        return []
    sentences = split_sentences(text)
    sentences = further_split_sentences(sentences, SPLIT_PATTERNS)
    sentences = combine_sentences(sentences, COMBINE_CONDITIONS)
    return clean_sentences(sentences)