# -*- coding: utf-8 -*-
"""
Japanese G2P (Grapheme-to-Phoneme) for Singing Voice Processing.
Supports:
  1. 'sofa_ja' (GTSinger Japanese singing acoustic phones via dictionary + Kana mora engine)
  2. Direct mapping for native stars_japanese model (shares phone_set.json)
  3. 'stars_chinese' fallback mapping (translates _ja IPA to Chinese pinyin phone set)
"""

import os
import re
from typing import List, Tuple, Dict, Optional

try:
    import pykakasi
    _KAKASI = pykakasi.kakasi()
except Exception:
    _KAKASI = None

# Path to Japanese singing dictionary
_DEFAULT_DICT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "SOFA", "dictionary", "japanese_singing.txt"
)

# -----------------------------------------------------------------------------
# Mapping from GTSinger Japanese singing IPA to STARS Chinese Pinyin Phone Set (Fallback)
# -----------------------------------------------------------------------------
JA_TO_STARS_CHINESE: Dict[str, str] = {
    "SP": "<SP>", "<SP>": "<SP>", "AP": "<AP>", "<AP>": "<AP>",
    "a_ja": "a", "aː_ja": "a",
    "i_ja": "i", "iː_ja": "i", "i̥_ja": "i",
    "ɯ_ja": "u", "ɯ̥_ja": "u",
    "e_ja": "e", "eː_ja": "e",
    "o_ja": "o", "oː_ja": "o",
    "ɨ_ja": "i", "ɨː_ja": "i", "ɨ̥_ja": "i",
    "k_ja": "k", "t_ja": "t", "tː_ja": "t", "c_ja": "k",
    "p_ja": "p", "pː_ja": "p", "b_ja": "b", "bʲ_ja": "b",
    "d_ja": "d", "ɡ_ja": "g", "ɟ_ja": "j",
    "ts_ja": "c", "tɕ_ja": "q", "dz_ja": "z", "dʑ_ja": "j",
    "s_ja": "s", "ɕ_ja": "x", "z_ja": "z", "ʑ_ja": "r",
    "h_ja": "h", "ç_ja": "x", "ɸ_ja": "f",
    "m_ja": "m", "mʲ_ja": "m", "n_ja": "n", "nː_ja": "n", "ɲ_ja": "n",
    "ɴ_ja": "en", "ɴː_ja": "en",
    "ɾ_ja": "l", "ɾʲ_ja": "l", "j_ja": "y", "w_ja": "w",
    "ɰ̃_ja": "w", "ʔ_ja": "k"
}

# -----------------------------------------------------------------------------
# Complete Kana to Japanese Singing Phonemes
# -----------------------------------------------------------------------------
KANA_MAPPING: Dict[str, List[str]] = {
    # Vowels
    'あ': ['a_ja'], 'ア': ['a_ja'],
    'い': ['i_ja'], 'イ': ['i_ja'],
    'う': ['ɯ_ja'], 'ウ': ['ɯ_ja'],
    'え': ['e_ja'], 'エ': ['e_ja'],
    'お': ['o_ja'], 'オ': ['o_ja'],

    # K-row
    'か': ['k_ja', 'a_ja'], 'カ': ['k_ja', 'a_ja'],
    'き': ['k_ja', 'i_ja'], 'キ': ['k_ja', 'i_ja'],
    'く': ['k_ja', 'ɯ_ja'], 'ク': ['k_ja', 'ɯ_ja'],
    'け': ['k_ja', 'e_ja'], 'ケ': ['k_ja', 'e_ja'],
    'こ': ['k_ja', 'o_ja'], 'コ': ['k_ja', 'o_ja'],

    # S-row
    'さ': ['s_ja', 'a_ja'], 'サ': ['s_ja', 'a_ja'],
    'し': ['ɕ_ja', 'i_ja'], 'シ': ['ɕ_ja', 'i_ja'],
    'す': ['s_ja', 'ɯ_ja'], 'ス': ['s_ja', 'ɯ_ja'],
    'せ': ['s_ja', 'e_ja'], 'セ': ['s_ja', 'e_ja'],
    'そ': ['s_ja', 'o_ja'], 'ソ': ['s_ja', 'o_ja'],

    # T-row
    'た': ['t_ja', 'a_ja'], 'タ': ['t_ja', 'a_ja'],
    'ち': ['tɕ_ja', 'i_ja'], 'チ': ['tɕ_ja', 'i_ja'],
    'つ': ['ts_ja', 'ɯ_ja'], 'ツ': ['ts_ja', 'ɯ_ja'],
    'て': ['t_ja', 'e_ja'], 'テ': ['t_ja', 'e_ja'],
    'と': ['t_ja', 'o_ja'], 'ト': ['t_ja', 'o_ja'],

    # N-row
    'な': ['n_ja', 'a_ja'], 'ナ': ['n_ja', 'a_ja'],
    'に': ['ɲ_ja', 'i_ja'], 'ニ': ['ɲ_ja', 'i_ja'],
    'ぬ': ['n_ja', 'ɯ_ja'], 'ヌ': ['n_ja', 'ɯ_ja'],
    'ね': ['n_ja', 'e_ja'], 'ネ': ['n_ja', 'e_ja'],
    'の': ['n_ja', 'o_ja'], 'ノ': ['n_ja', 'o_ja'],

    # H-row
    'は': ['h_ja', 'a_ja'], 'ハ': ['h_ja', 'a_ja'],
    'ひ': ['ç_ja', 'i_ja'], 'ヒ': ['ç_ja', 'i_ja'],
    'ふ': ['ɸ_ja', 'ɯ_ja'], 'フ': ['ɸ_ja', 'ɯ_ja'],
    'へ': ['h_ja', 'e_ja'], 'ヘ': ['h_ja', 'e_ja'],
    'ほ': ['h_ja', 'o_ja'], 'ホ': ['h_ja', 'o_ja'],

    # M-row
    'ま': ['m_ja', 'a_ja'], 'マ': ['m_ja', 'a_ja'],
    'み': ['mʲ_ja', 'i_ja'], 'ミ': ['mʲ_ja', 'i_ja'],
    'む': ['m_ja', 'ɯ_ja'], 'ム': ['m_ja', 'ɯ_ja'],
    'め': ['m_ja', 'e_ja'], 'メ': ['m_ja', 'e_ja'],
    'も': ['m_ja', 'o_ja'], 'モ': ['m_ja', 'o_ja'],

    # Y-row
    'や': ['j_ja', 'a_ja'], 'ヤ': ['j_ja', 'a_ja'],
    'ゆ': ['j_ja', 'ɯ_ja'], 'ユ': ['j_ja', 'ɯ_ja'],
    'よ': ['j_ja', 'o_ja'], 'ヨ': ['j_ja', 'o_ja'],

    # R-row
    'ら': ['ɾ_ja', 'a_ja'], 'ラ': ['ɾ_ja', 'a_ja'],
    'り': ['ɾʲ_ja', 'i_ja'], 'リ': ['ɾʲ_ja', 'i_ja'],
    'る': ['ɾ_ja', 'ɯ_ja'], 'ル': ['ɾ_ja', 'ɯ_ja'],
    'れ': ['ɾ_ja', 'e_ja'], 'レ': ['ɾ_ja', 'e_ja'],
    'ろ': ['ɾ_ja', 'o_ja'], 'ロ': ['ɾ_ja', 'o_ja'],

    # W-row
    'わ': ['w_ja', 'a_ja'], 'ワ': ['w_ja', 'a_ja'],
    'を': ['o_ja'], 'ヲ': ['o_ja'],
    'ん': ['ɴ_ja'], 'ン': ['ɴ_ja'],

    # Voiced (G, Z, D, B, P)
    'が': ['ɡ_ja', 'a_ja'], 'ガ': ['ɡ_ja', 'a_ja'],
    'ぎ': ['ɡ_ja', 'i_ja'], 'ギ': ['ɡ_ja', 'i_ja'],
    'ぐ': ['ɡ_ja', 'ɯ_ja'], 'グ': ['ɡ_ja', 'ɯ_ja'],
    'げ': ['ɡ_ja', 'e_ja'], 'ゲ': ['ɡ_ja', 'e_ja'],
    'ご': ['ɡ_ja', 'o_ja'], 'ゴ': ['ɡ_ja', 'o_ja'],

    'ざ': ['z_ja', 'a_ja'], 'ザ': ['z_ja', 'a_ja'],
    'じ': ['dʑ_ja', 'i_ja'], 'ジ': ['dʑ_ja', 'i_ja'],
    'ず': ['z_ja', 'ɯ_ja'], 'ズ': ['z_ja', 'ɯ_ja'],
    'ぜ': ['z_ja', 'e_ja'], 'ゼ': ['z_ja', 'e_ja'],
    'ぞ': ['z_ja', 'o_ja'], 'ゾ': ['z_ja', 'o_ja'],

    'だ': ['d_ja', 'a_ja'], 'ダ': ['d_ja', 'a_ja'],
    'ぢ': ['dʑ_ja', 'i_ja'], 'ヂ': ['dʑ_ja', 'i_ja'],
    'づ': ['dz_ja', 'ɯ_ja'], 'ヅ': ['dz_ja', 'ɯ_ja'],
    'で': ['d_ja', 'e_ja'], 'デ': ['d_ja', 'e_ja'],
    'ど': ['d_ja', 'o_ja'], 'ド': ['d_ja', 'o_ja'],

    'ば': ['b_ja', 'a_ja'], 'バ': ['b_ja', 'a_ja'],
    'び': ['bʲ_ja', 'i_ja'], 'ビ': ['bʲ_ja', 'i_ja'],
    'ぶ': ['b_ja', 'ɯ_ja'], 'ブ': ['b_ja', 'ɯ_ja'],
    'べ': ['b_ja', 'e_ja'], 'ベ': ['b_ja', 'e_ja'],
    'ぼ': ['b_ja', 'o_ja'], 'ボ': ['b_ja', 'o_ja'],

    'ぱ': ['p_ja', 'a_ja'], 'パ': ['p_ja', 'a_ja'],
    'ぴ': ['p_ja', 'i_ja'], 'ピ': ['p_ja', 'i_ja'],
    'ぷ': ['p_ja', 'ɯ_ja'], 'プ': ['p_ja', 'ɯ_ja'],
    'ぺ': ['p_ja', 'e_ja'], 'ペ': ['p_ja', 'e_ja'],
    'ぽ': ['p_ja', 'o_ja'], 'ポ': ['p_ja', 'o_ja'],

    # Compound (Youon)
    'きゃ': ['k_ja', 'a_ja'], 'きゅ': ['k_ja', 'ɯ_ja'], 'きょ': ['k_ja', 'o_ja'],
    'しゃ': ['ɕ_ja', 'a_ja'], 'しゅ': ['ɕ_ja', 'ɯ_ja'], 'しょ': ['ɕ_ja', 'o_ja'],
    'ちゃ': ['tɕ_ja', 'a_ja'], 'ちゅ': ['tɕ_ja', 'ɯ_ja'], 'ちょ': ['tɕ_ja', 'o_ja'],
    'にゃ': ['ɲ_ja', 'a_ja'], 'にゅ': ['ɲ_ja', 'ɯ_ja'], 'にょ': ['ɲ_ja', 'o_ja'],
    'ひゃ': ['ç_ja', 'a_ja'], 'ひゅ': ['ç_ja', 'ɯ_ja'], 'ひょ': ['ç_ja', 'o_ja'],
    'みゃ': ['mʲ_ja', 'a_ja'], 'みゅ': ['mʲ_ja', 'ɯ_ja'], 'みょ': ['mʲ_ja', 'o_ja'],
    'りゃ': ['ɾʲ_ja', 'a_ja'], 'りゅ': ['ɾʲ_ja', 'ɯ_ja'], 'りょ': ['ɾʲ_ja', 'o_ja'],
    'ぎゃ': ['ɡ_ja', 'a_ja'], 'ぎゅ': ['ɡ_ja', 'ɯ_ja'], 'ぎょ': ['ɡ_ja', 'o_ja'],
    'じゃ': ['dʑ_ja', 'a_ja'], 'じゅ': ['dʑ_ja', 'ɯ_ja'], 'じょ': ['dʑ_ja', 'o_ja'],
    'びゃ': ['bʲ_ja', 'a_ja'], 'びゅ': ['bʲ_ja', 'ɯ_ja'], 'びょ': ['bʲ_ja', 'o_ja'],
    'ぴゃ': ['p_ja', 'a_ja'], 'ぴゅ': ['p_ja', 'ɯ_ja'], 'ぴょ': ['p_ja', 'o_ja'],

    # Sokuon and Choonpu
    'っ': ['tː_ja'], 'ッ': ['tː_ja'],
    'ー': ['aː_ja'],
}


class JapaneseG2P:
    _dict: Optional[Dict[str, List[str]]] = None

    @classmethod
    def load_dictionary(cls, dict_path: str = _DEFAULT_DICT_PATH) -> Dict[str, List[str]]:
        if cls._dict is not None:
            return cls._dict

        d = {}
        if os.path.exists(dict_path):
            with open(dict_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split("\t")
                    if len(parts) >= 2:
                        d[parts[0]] = parts[1].split()
        cls._dict = d
        return cls._dict

    @classmethod
    def kana_to_phonemes(cls, text: str) -> List[str]:
        """Converts raw Kana string to GTSinger Japanese phoneme sequence."""
        phones = []
        i = 0
        n = len(text)
        while i < n:
            # Check 2-character compound (youon, e.g., きゃ)
            if i + 1 < n and text[i:i+2] in KANA_MAPPING:
                phones.extend(KANA_MAPPING[text[i:i+2]])
                i += 2
            elif text[i] in KANA_MAPPING:
                phones.extend(KANA_MAPPING[text[i]])
                i += 1
            else:
                # whitespace or punctuation
                if text[i].isspace():
                    if not phones or phones[-1] != "<SP>":
                        phones.append("<SP>")
                i += 1
        return phones

    @classmethod
    def text_to_phonemes(cls, text: str, mode: str = "sofa_ja") -> Tuple[List[str], List[str], List[int]]:
        """
        Main entry point for Japanese lyrics phonemization.
        Returns:
            phonemes: list of phoneme tokens (e.g. ['k_ja', 'a_ja', ...])
            words: list of word tokens
            ph2words: mapping from each phoneme index to its word index
        """
        dictionary = cls.load_dictionary()

        # Tokenize by whitespace, punctuation or CJK tokens
        tokens = text.strip().split()
        if not tokens:
            return [], [], []

        phonemes = []
        words = []
        ph2words = []

        for token in tokens:
            token = token.strip()
            if not token:
                continue

            # Special pauses and UTAU markers
            if token in ("<SP>", "SP", "|", "_"):
                phonemes.append("<SP>")
                words.append("<SP>")
                ph2words.append(len(words) - 1)
                continue
            if token in ("<AP>", "AP", "[息]", "(息)", "B"):
                phonemes.append("<AP>")
                words.append("<AP>")
                ph2words.append(len(words) - 1)
                continue
            if token in ("[巻]", "(巻)", "R"):
                phonemes.append("ɾ_ja")
                words.append(token)
                ph2words.append(len(words) - 1)
                continue

            curr_w_idx = len(words)
            words.append(token)

            # 1. Direct dictionary match
            if token in dictionary:
                ph_seq = dictionary[token]
            else:
                # If token contains Kanji and pykakasi is available, convert to hiragana
                conv_text = token
                if _KAKASI is not None and re.search(r'[\u4e00-\u9fff]', token):
                    conv_items = _KAKASI.convert(token)
                    conv_text = "".join(item.get('hira', item.get('orig', '')) for item in conv_items)

                # Check dictionary again for converted kana
                if conv_text in dictionary:
                    ph_seq = dictionary[conv_text]
                else:
                    # 2. Kana-based transcription
                    ph_seq = cls.kana_to_phonemes(conv_text)
                    if not ph_seq:
                        # Character by character fallback
                        for char in conv_text:
                            if char in dictionary:
                                ph_seq.extend(dictionary[char])
                            elif char in KANA_MAPPING:
                                ph_seq.extend(KANA_MAPPING[char])
                            else:
                                # Latin or fallback phonetic
                                ph_seq.append(f"{char.lower()}_ja")

            if mode == "stars_chinese":
                ph_seq = [JA_TO_STARS_CHINESE.get(p, p.replace("_ja", "")) for p in ph_seq]

            for p in ph_seq:
                phonemes.append(p)
                ph2words.append(curr_w_idx)

        return phonemes, words, ph2words


def ja_phone_to_stars(phone: str) -> str:
    """Translates a Japanese singing phoneme token to STARS Chinese Pinyin Phone Set."""
    return JA_TO_STARS_CHINESE.get(phone, phone.replace("_ja", ""))
