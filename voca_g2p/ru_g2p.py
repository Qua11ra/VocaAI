# -*- coding: utf-8 -*-
"""
Russian G2P (Grapheme-to-Phoneme) for Singing Voice Processing.
Supports dual-mode phonemization:
  1. 'sofa_ru' (GTSinger Russian singing acoustic phones with 806-word dictionary + rule fallback)
     Used by the fine-tuned SOFA Russian aligner (v1.0.0_russian_singing.ckpt).
  2. 'stars' / 'opencpop' (Opencpop Chinese STARS-compatible phones)
     Used by STARS or fallback aligners.
"""

import os
import re
from typing import List, Tuple, Dict, Optional

# Path to Russian singing dictionary
_DEFAULT_DICT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "SOFA", "dictionary", "russian_singing.txt"
)

# -----------------------------------------------------------------------------
# Mapping from Russian singing IPA (GTSinger) to STARS Chinese Pinyin Phone Set
# -----------------------------------------------------------------------------
RU_TO_STARS: Dict[str, str] = {
    "SP": "<SP>", "<SP>": "<SP>", "AP": "<AP>", "<AP>": "<AP>",
    "a_ru": "a", "b_ru": "b", "bʲ_ru": "b", "c_ru": "c", "dʲ_ru": "d", "d̪_ru": "d",
    "e_ru": "e", "f_ru": "f", "i_ru": "i", "j_ru": "j", "k_ru": "k", "m_ru": "m",
    "mʲ_ru": "m", "n̪_ru": "n", "n̪ː_ru": "n", "o_ru": "o", "p_ru": "p", "pʲ_ru": "p",
    "r_ru": "r", "rʲ_ru": "r", "rː_ru": "r", "sʲ_ru": "s", "s̪_ru": "s", "s̪ː_ru": "s",
    "tɕ_ru": "ch", "t̪_ru": "t", "t̪s̪_ru": "c", "t̪s̪ː_ru": "c", "t̪ː_ru": "t",
    "u_ru": "u", "v_ru": "v", "vʲ_ru": "v", "x_ru": "h", "zʲ_ru": "z", "z̪_ru": "z",
    "æ_ru": "a", "ɐ_ru": "a", "ɕː_ru": "x", "ə_ru": "e", "ɛ_ru": "e", "ɟ_ru": "d",
    "ɡ_ru": "g", "ɨ_ru": "i", "ɪ_ru": "i", "ɫ_ru": "l", "ɲ_ru": "n", "ɵ_ru": "o",
    "ʂ_ru": "sh", "ʉ_ru": "u", "ʊ_ru": "u", "ʎ_ru": "l", "ʐ_ru": "r"
}


def ru_phone_to_stars(phone: str) -> str:
    """
    Translates a Russian singing phoneme token to STARS-compatible phoneme token.
    Preserves timing while guaranteeing compatibility with chinese_phone_set.
    """
    if phone in RU_TO_STARS:
        return RU_TO_STARS[phone]
    clean = phone.replace("_ru", "").replace("<", "").replace(">", "").strip()
    if clean.upper() in ("SP", ""):
        return "<SP>"
    if clean.upper() == "AP":
        return "<AP>"
    if clean in RU_TO_STARS:
        return RU_TO_STARS[clean]
    return clean.lower()


# -----------------------------------------------------------------------------
# Phonetic Rules for Opencpop / STARS Mode (Stage 1 compatibility)
# -----------------------------------------------------------------------------
VOWELS_BASIC = {
    'а': 'a',
    'о': 'o',
    'у': 'u',
    'э': 'e',
    'ы': 'i0',
    'и': 'i',
}

VOWELS_IOTATED = {
    'я': ('y', 'a'),
    'е': ('y', 'e'),
    'ё': ('y', 'o'),
    'ю': ('y', 'u'),
}

CONSONANTS = {
    'б': 'b', 'п': 'p',
    'в': 'w', 'ф': 'f',
    'г': 'g', 'к': 'k',
    'д': 'd', 'т': 't',
    'ж': 'r',
    'ш': 'sh',
    'щ': 'x',
    'з': 'z', 'с': 's',
    'й': 'y',
    'л': 'l', 'м': 'm', 'н': 'n', 'р': 'r',
    'х': 'h',
    'ц': 'c',
    'ч': 'ch',
    # Latin fallbacks
    'b': 'b', 'p': 'p', 'v': 'w', 'f': 'f', 'g': 'g', 'k': 'k',
    'd': 'd', 't': 't', 'z': 'z', 's': 's', 'l': 'l', 'm': 'm',
    'n': 'n', 'r': 'r', 'h': 'h', 'c': 'c', 'j': 'y', 'w': 'w'
}

DEVOICING = {
    'б': 'п',
    'в': 'ф',
    'г': 'к',
    'д': 'т',
    'ж': 'ш',
    'з': 'с',
}

VOICELESS_TRIGGERS = {'п', 'ф', 'к', 'т', 'ш', 'с', 'х', 'ц', 'ч', 'щ', 'p', 'f', 'k', 't', 's'}


# -----------------------------------------------------------------------------
# Rules for SOFA Russian Acoustic Phones (Stage 2 Russian model)
# -----------------------------------------------------------------------------
RU_SOFT_VOWELS = {"и", "е", "ё", "ю", "я", "ь"}

RU_CONS_MAP = {
    "б": ("b_ru", "bʲ_ru"),
    "п": ("p_ru", "pʲ_ru"),
    "в": ("v_ru", "vʲ_ru"),
    "ф": ("f_ru", "fʲ_ru"),
    "г": ("ɡ_ru", "ɡ_ru"),
    "к": ("k_ru", "k_ru"),
    "д": ("d̪_ru", "dʲ_ru"),
    "т": ("t̪_ru", "t̪_ru"),
    "ж": ("ʐ_ru", "ʐ_ru"),
    "ш": ("ʂ_ru", "ʂ_ru"),
    "щ": ("ɕː_ru", "ɕː_ru"),
    "з": ("z̪_ru", "zʲ_ru"),
    "с": ("s̪_ru", "sʲ_ru"),
    "й": ("j_ru", "j_ru"),
    "л": ("ɫ_ru", "ʎ_ru"),
    "м": ("m_ru", "mʲ_ru"),
    "н": ("n̪_ru", "ɲ_ru"),
    "р": ("r_ru", "rʲ_ru"),
    "х": ("x_ru", "x_ru"),
    "ц": ("t̪s̪_ru", "t̪s̪_ru"),
    "ч": ("tɕ_ru", "tɕ_ru"),
}

RU_VOWEL_MAP = {
    "а": "a_ru", "о": "o_ru", "у": "u_ru", "э": "e_ru", "ы": "ɨ_ru", "и": "i_ru",
}

RU_IOTATED_MAP = {
    "я": ("j_ru", "a_ru"), "е": ("j_ru", "e_ru"), "ё": ("j_ru", "o_ru"), "ю": ("j_ru", "u_ru"),
}


class RussianG2P:
    """
    Russian G2P converter supporting both Russian SOFA acoustic aligner
    and Opencpop / STARS transcription frameworks.
    """
    _ru_dict: Optional[Dict[str, List[str]]] = None

    @classmethod
    def load_dictionary(cls, dict_path: Optional[str] = None) -> Dict[str, List[str]]:
        if cls._ru_dict is not None and dict_path is None:
            return cls._ru_dict

        path = dict_path or _DEFAULT_DICT_PATH
        cls._ru_dict = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) >= 2:
                        cls._ru_dict[parts[0].lower()] = parts[1].split()
        return cls._ru_dict

    @classmethod
    def word_to_sofa_ru(cls, word: str) -> List[str]:
        """
        Converts Russian word to GTSinger Russian singing phonemes (for SOFA Russian aligner).
        Checks dictionary first, falls back to rule-based converter.
        """
        w = word.lower().strip()
        if not w:
            return []
        if w in ('<ap>', 'ap'):
            return ['AP']
        if w in ('<sp>', 'sp'):
            return ['SP']

        r_dict = cls.load_dictionary()
        if w in r_dict:
            return list(r_dict[w])

        # Rule-based fallback
        chars = list(w)
        n = len(chars)
        phs = []
        for i, c in enumerate(chars):
            if c in RU_VOWEL_MAP:
                phs.append(RU_VOWEL_MAP[c])
            elif c in RU_IOTATED_MAP:
                glide, vow = RU_IOTATED_MAP[c]
                is_after_cons = (i > 0 and chars[i - 1] in RU_CONS_MAP and chars[i - 1] not in ('ь', 'ъ'))
                if is_after_cons:
                    phs.append(vow)
                else:
                    phs.extend([glide, vow])
            elif c in RU_CONS_MAP:
                is_soft = (i + 1 < n and chars[i + 1] in RU_SOFT_VOWELS)
                hard_p, soft_p = RU_CONS_MAP[c]
                phs.append(soft_p if is_soft else hard_p)
            elif c in ('ь', 'ъ'):
                continue
        return phs

    @classmethod
    def word_to_opencpop(cls, word: str) -> List[str]:
        """
        Converts Russian word to Opencpop phonemes (for Chinese aligner or STARS).
        """
        w = word.lower().strip()
        if not w:
            return []
        if w in ('<ap>', 'ap'):
            return ['AP']
        if w in ('<sp>', 'sp'):
            return ['SP']

        chars = list(w)
        n = len(chars)
        phonemes = []

        for i, c in enumerate(chars):
            if c not in CONSONANTS and c not in VOWELS_BASIC and c not in VOWELS_IOTATED and c not in ('ь', 'ъ'):
                continue

            if c in VOWELS_BASIC:
                if c == 'и' and i > 0 and chars[i - 1] in ('ж', 'ш', 'ц'):
                    phonemes.append('i0')
                else:
                    phonemes.append(VOWELS_BASIC[c])
                continue

            if c in VOWELS_IOTATED:
                glide, vowel = VOWELS_IOTATED[c]
                is_after_cons = (i > 0 and chars[i - 1] in CONSONANTS and chars[i - 1] not in ('ь', 'ъ'))
                if is_after_cons:
                    phonemes.append(vowel)
                else:
                    phonemes.append(glide)
                    phonemes.append(vowel)
                continue

            if c in ('ь', 'ъ'):
                continue

            if c in CONSONANTS:
                is_word_end = (i == n - 1) or (i == n - 2 and chars[i + 1] in ('ь', 'ъ'))
                next_voiceless = (i + 1 < n and chars[i + 1] in VOICELESS_TRIGGERS)
                base_char = c
                if (is_word_end or next_voiceless) and base_char in DEVOICING:
                    base_char = DEVOICING[base_char]
                phonemes.append(CONSONANTS[base_char])
                continue

        return phonemes

    @classmethod
    def word_to_phonemes(cls, word: str, mode: str = "sofa_ru") -> List[str]:
        if mode == "sofa_ru":
            return cls.word_to_sofa_ru(word)
        return cls.word_to_opencpop(word)

    @classmethod
    def text_to_phonemes(cls, text: str, mode: str = "sofa_ru") -> Tuple[List[str], List[str], List[int]]:
        """
        Parses lyrics text into:
          - phonemes: list of phoneme tokens including AP/SP
          - words: list of corresponding word strings
          - ph2words: list of word indices for each phoneme
        """
        lines = text.strip().splitlines()
        all_phonemes = []
        all_words = []
        ph2words = []

        for line_idx, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue

            tokens = re.findall(r'<[A-Za-z]+>|[а-яА-ЯёЁ]+|[A-Za-z]+', line)
            line_has_tokens = False

            for tok in tokens:
                phs = cls.word_to_phonemes(tok, mode=mode)
                if phs:
                    all_phonemes.extend(phs)
                    all_words.append(tok)
                    curr_w_idx = len(all_words) - 1
                    ph2words.extend([curr_w_idx] * len(phs))
                    line_has_tokens = True

            # Insert an Aspirated Pause between lines
            if line_has_tokens and line_idx < len(lines) - 1:
                if not all_phonemes or all_phonemes[-1] not in ('AP', 'SP'):
                    all_phonemes.append('AP')
                    all_words.append('<AP>')
                    ph2words.append(len(all_words) - 1)

        # Trailing silence
        if all_phonemes and all_phonemes[-1] not in ('AP', 'SP'):
            all_phonemes.append('SP')
            all_words.append('<SP>')
            ph2words.append(len(all_words) - 1)

        return all_phonemes, all_words, ph2words
