"""Deterministic typography and rhythm for individual English and Chinese passages."""

import re
from statistics import mean, pstdev
from unicodedata import name

EN_PUNCTUATION = (",", ";", ":", ".", "?", "!", "—", "-", "(", ")", "'", "’", '"')
ZH_PUNCTUATION = ("，", "。", "；", "：", "、", "！", "？", "——", "（", "）", "“", "”")
WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
SENTENCE_END = re.compile(r"(?<!\d)\.|\.(?!\d)|[?!。？！]+")
HAN_PREFIXES = ("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")


def is_han(char):
    return char == "〇" or name(char, "").startswith(HAN_PREFIXES)


def _units(text):
    han = [char for char in text if is_han(char)]
    words = WORD.findall("".join(" " if is_han(char) else char for char in text))
    return words, han


def extract_typography(text, lang):
    """Count EN words and Han characters. Use words or Han as the language's unit."""
    if lang not in ("en", "zh"):
        raise ValueError("Language must be en or zh")
    words, han = _units(text)
    index = 0 if lang == "en" else 1
    units = (words, han)[index]
    lengths = [len(_units(part)[index]) for part in SENTENCE_END.split(text)]
    lengths = [length for length in lengths if length]
    marks = EN_PUNCTUATION if lang == "en" else ZH_PUNCTUATION
    return {
        "word_count": len(words),
        "han_char_count": len(han),
        "sentence_count": len(lengths),
        "sentence_length_mean": mean(lengths) if lengths else 0.0,
        "sentence_length_std": pstdev(lengths) if lengths else 0.0,
        "lexical_diversity": len({unit.casefold() for unit in units}) / len(units) if units else 0.0,
        "punctuation_per_1000": {
            mark: 1000 * text.count(mark) / len(units) if units else 0.0 for mark in marks
        },
    }
