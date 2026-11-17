# -*- coding: utf-8 -*-
"""
VocaAI G2P (Grapheme-to-Phoneme) Dispatcher.
Automatically detects lyric language or accepts explicit language codes (ru, zh, en).
"""

import re
from typing import List, Tuple
from .ru_g2p import RussianG2P, RU_TO_STARS, ru_phone_to_stars
from .ja_g2p import JapaneseG2P, JA_TO_STARS_CHINESE, ja_phone_to_stars


def detect_language(text: str) -> str:
    """
    Detects language based on character distribution.
    Returns: 'ja', 'zh', 'ru', or 'en'.
    """
    kana_count = len(re.findall(r'[\u3040-\u309f\u30a0-\u30ff]', text))
    if kana_count > 0:
        return 'ja'

    cjk_count = len(re.findall(r'[\u4e00-\u9fff]', text))
    cyrillic_count = len(re.findall(r'[а-яА-ЯёЁ]', text))
    latin_count = len(re.findall(r'[a-zA-Z]', text))

    if cyrillic_count > cjk_count and cyrillic_count > latin_count:
        return 'ru'
    elif cjk_count >= cyrillic_count and cjk_count > 0:
        return 'zh'
    return 'en'


def parse_chinese_lyrics(text: str, dictionary_path: str = None) -> Tuple[List[str], List[str], List[int]]:
    """
    Parses Chinese text into standard Opencpop phoneme sequence using pypinyin and dictionary.
    """
    dict_map = {}
    if dictionary_path:
        with open(dictionary_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) >= 2:
                    dict_map[parts[0].lower()] = parts[1].split()

    tokens = text.strip().split()
    is_direct_ph = all(t in ["SP", "AP"] or any(t in v for v in dict_map.values()) for t in tokens)
    if len(tokens) > 1 and is_direct_ph:
        return tokens, list(tokens), list(range(len(tokens)))

    has_cjk = any('\u4e00' <= c <= '\u9fff' for c in text)
    if has_cjk:
        cleaned_chars = [c for c in text if '\u4e00' <= c <= '\u9fff']
        try:
            import pypinyin
            pinyin_list = [p[0] for p in pypinyin.pinyin("".join(cleaned_chars), style=pypinyin.Style.NORMAL)]
        except ImportError:
            pinyin_list = tokens
    else:
        cleaned_chars = tokens
        pinyin_list = tokens

    phonemes = []
    characters = []
    ph2words = []

    for i, py in enumerate(pinyin_list):
        char = cleaned_chars[i] if i < len(cleaned_chars) else py
        py_clean = py.lower().strip()
        curr_char_idx = len(characters)
        characters.append(char)
        if py_clean in dict_map:
            ph_seq = dict_map[py_clean]
            phonemes.extend(ph_seq)
            ph2words.extend([curr_char_idx] * len(ph_seq))
        else:
            phonemes.append(py_clean)
            ph2words.append(curr_char_idx)

    return phonemes, characters, ph2words


def parse_lyrics(text: str,
                 lang: str = "auto",
                 dictionary_path: str = None,
                 g2p_mode: str = "sofa_ru") -> Tuple[List[str], List[str], List[int], str]:
    """
    Unified entry point for lyric phonemization.
    Args:
        text: Song lyrics text.
        lang: 'auto', 'ru', 'zh', 'en'.
        dictionary_path: Path to dictionary (used by Chinese G2P or SOFA).
        g2p_mode: 'sofa_ru' (GTSinger Russian singing acoustic phones) or 'opencpop' (Chinese phonemes).
    Returns:
        (phonemes_list, words_list, ph2words_list, detected_or_chosen_lang)
    """
    if lang == "auto" or not lang:
        target_lang = detect_language(text)
    else:
        target_lang = lang.lower().strip()

    if target_lang in ("ja", "jp"):
        mode = "sofa_ja" if "sofa" in g2p_mode else ("stars_chinese" if g2p_mode == "opencpop" else "sofa_ja")
        phonemes, words, ph2words = JapaneseG2P.text_to_phonemes(text, mode=mode)
        return phonemes, words, ph2words, "ja"
    elif target_lang == "ru":
        phonemes, words, ph2words = RussianG2P.text_to_phonemes(text, mode=g2p_mode)
        return phonemes, words, ph2words, "ru"
    elif target_lang == "zh":
        phonemes, words, ph2words = parse_chinese_lyrics(text, dictionary_path)
        return phonemes, words, ph2words, "zh"
    else:
        # Fallback based on alphabet
        if re.search(r'[\u3040-\u309f\u30a0-\u30ff]', text):
            phonemes, words, ph2words = JapaneseG2P.text_to_phonemes(text)
            return phonemes, words, ph2words, "ja"
        elif any(c in 'абвгдеёжзийклмнопрстуфхцчшщъыьэюя' for c in text.lower()):
            phonemes, words, ph2words = RussianG2P.text_to_phonemes(text, mode=g2p_mode)
            return phonemes, words, ph2words, "ru"
        phonemes, words, ph2words = parse_chinese_lyrics(text, dictionary_path)
        return phonemes, words, ph2words, "zh"
