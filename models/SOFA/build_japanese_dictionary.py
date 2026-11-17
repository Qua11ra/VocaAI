# -*- coding: utf-8 -*-
"""
Builds comprehensive Japanese singing phonetic dictionary (models/SOFA/dictionary/japanese_singing.txt).
Combines:
1. Corpus-derived word pronunciations from GTSinger Japanese metadata.
2. Complete Hiragana / Katakana mora table mapped to GTSinger IPA phonemes.
"""

import os
import json
from collections import defaultdict, Counter

DATASET_DIR = "/home/qua11ra/Code/VocaBase/VocaAI/models/datasets/gtsinger_japanese"
META_PATH = os.path.join(DATASET_DIR, "processed", "Japanese", "metadata.json")
DICT_PATH = "/home/qua11ra/Code/VocaBase/VocaAI/models/SOFA/dictionary/japanese_singing.txt"

# Base Hiragana & Katakana mora mapping to GTSinger Japanese phoneme inventory
KANA_TO_PHONEMES = {
    # Vowels
    'あ': 'a_ja', 'ア': 'a_ja',
    'い': 'i_ja', 'イ': 'i_ja',
    'う': 'ɯ_ja', 'ウ': 'ɯ_ja',
    'え': 'e_ja', 'エ': 'e_ja',
    'お': 'o_ja', 'オ': 'o_ja',
    
    # K-row
    'か': 'k_ja a_ja', 'カ': 'k_ja a_ja',
    'き': 'k_ja i_ja', 'キ': 'k_ja i_ja',
    'く': 'k_ja ɯ_ja', 'ク': 'k_ja ɯ_ja',
    'け': 'k_ja e_ja', 'ケ': 'k_ja e_ja',
    'こ': 'k_ja o_ja', 'コ': 'k_ja o_ja',
    
    # S-row
    'さ': 's_ja a_ja', 'サ': 's_ja a_ja',
    'し': 'ɕ_ja i_ja', 'シ': 'ɕ_ja i_ja',
    'す': 's_ja ɯ_ja', 'ス': 's_ja ɯ_ja',
    'せ': 's_ja e_ja', 'セ': 's_ja e_ja',
    'そ': 's_ja o_ja', 'ソ': 's_ja o_ja',
    
    # T-row
    'た': 't_ja a_ja', 'タ': 't_ja a_ja',
    'ち': 'tɕ_ja i_ja', 'チ': 'tɕ_ja i_ja',
    'つ': 'ts_ja ɯ_ja', 'ツ': 'ts_ja ɯ_ja',
    'て': 't_ja e_ja', 'テ': 't_ja e_ja',
    'と': 't_ja o_ja', 'ト': 't_ja o_ja',
    
    # N-row
    'な': 'n_ja a_ja', 'ナ': 'n_ja a_ja',
    'に': 'ɲ_ja i_ja', 'ニ': 'ɲ_ja i_ja',
    'ぬ': 'n_ja ɯ_ja', 'ヌ': 'n_ja ɯ_ja',
    'ね': 'n_ja e_ja', 'ネ': 'n_ja e_ja',
    'の': 'n_ja o_ja', 'ノ': 'n_ja o_ja',
    
    # H-row
    'は': 'h_ja a_ja', 'ハ': 'h_ja a_ja',
    'ひ': 'ç_ja i_ja', 'ヒ': 'ç_ja i_ja',
    'ふ': 'ɸ_ja ɯ_ja', 'フ': 'ɸ_ja ɯ_ja',
    'へ': 'h_ja e_ja', 'ヘ': 'h_ja e_ja',
    'ほ': 'h_ja o_ja', 'ホ': 'h_ja o_ja',
    
    # M-row
    'ま': 'm_ja a_ja', 'マ': 'm_ja a_ja',
    'み': 'mʲ_ja i_ja', 'ミ': 'mʲ_ja i_ja',
    'む': 'm_ja ɯ_ja', 'ム': 'm_ja ɯ_ja',
    'め': 'm_ja e_ja', 'メ': 'm_ja e_ja',
    'も': 'm_ja o_ja', 'モ': 'm_ja o_ja',
    
    # Y-row
    'や': 'j_ja a_ja', 'ヤ': 'j_ja a_ja',
    'ゆ': 'j_ja ɯ_ja', 'ユ': 'j_ja ɯ_ja',
    'よ': 'j_ja o_ja', 'ヨ': 'j_ja o_ja',
    
    # R-row
    'ら': 'ɾ_ja a_ja', 'ラ': 'ɾ_ja a_ja',
    'り': 'ɾʲ_ja i_ja', 'リ': 'ɾʲ_ja i_ja',
    'る': 'ɾ_ja ɯ_ja', 'ル': 'ɾ_ja ɯ_ja',
    'れ': 'ɾ_ja e_ja', 'レ': 'ɾ_ja e_ja',
    'ろ': 'ɾ_ja o_ja', 'ロ': 'ɾ_ja o_ja',
    
    # W-row
    'わ': 'w_ja a_ja', 'ワ': 'w_ja a_ja',
    'を': 'o_ja', 'ヲ': 'o_ja',
    'ん': 'ɴ_ja', 'ン': 'ɴ_ja',
    
    # G-row (Voiced)
    'が': 'ɡ_ja a_ja', 'ガ': 'ɡ_ja a_ja',
    'ぎ': 'ɡ_ja i_ja', 'ギ': 'ɡ_ja i_ja',
    'ぐ': 'ɡ_ja ɯ_ja', 'グ': 'ɡ_ja ɯ_ja',
    'げ': 'ɡ_ja e_ja', 'ゲ': 'ɡ_ja e_ja',
    'ご': 'ɡ_ja o_ja', 'ゴ': 'ɡ_ja o_ja',
    
    # Z-row
    'ざ': 'z_ja a_ja', 'ザ': 'z_ja a_ja',
    'じ': 'dʑ_ja i_ja', 'ジ': 'dʑ_ja i_ja',
    'ず': 'z_ja ɯ_ja', 'ズ': 'z_ja ɯ_ja',
    'ぜ': 'z_ja e_ja', 'ゼ': 'z_ja e_ja',
    'ぞ': 'z_ja o_ja', 'ゾ': 'z_ja o_ja',
    
    # D-row
    'だ': 'd_ja a_ja', 'ダ': 'd_ja a_ja',
    'ぢ': 'dʑ_ja i_ja', 'ヂ': 'dʑ_ja i_ja',
    'づ': 'dz_ja ɯ_ja', 'ヅ': 'dz_ja ɯ_ja',
    'で': 'd_ja e_ja', 'デ': 'd_ja e_ja',
    'ど': 'd_ja o_ja', 'ド': 'd_ja o_ja',
    
    # B-row
    'ば': 'b_ja a_ja', 'バ': 'b_ja a_ja',
    'び': 'bʲ_ja i_ja', 'ビ': 'bʲ_ja i_ja',
    'ぶ': 'b_ja ɯ_ja', 'ブ': 'b_ja ɯ_ja',
    'べ': 'b_ja e_ja', 'ベ': 'b_ja e_ja',
    'ぼ': 'b_ja o_ja', 'ボ': 'b_ja o_ja',
    
    # P-row
    'ぱ': 'p_ja a_ja', 'パ': 'p_ja a_ja',
    'ぴ': 'p_ja i_ja', 'ピ': 'p_ja i_ja',
    'ぷ': 'p_ja ɯ_ja', 'プ': 'p_ja ɯ_ja',
    'ぺ': 'p_ja e_ja', 'ペ': 'p_ja e_ja',
    'ぽ': 'p_ja o_ja', 'ポ': 'p_ja o_ja',
    
    # Youon (compound mora)
    'きゃ': 'k_ja a_ja', 'きゅ': 'k_ja ɯ_ja', 'きょ': 'k_ja o_ja',
    'しゃ': 'ɕ_ja a_ja', 'しゅ': 'ɕ_ja ɯ_ja', 'しょ': 'ɕ_ja o_ja',
    'ちゃ': 'tɕ_ja a_ja', 'ちゅ': 'tɕ_ja ɯ_ja', 'ちょ': 'tɕ_ja o_ja',
    'にゃ': 'ɲ_ja a_ja', 'にゅ': 'ɲ_ja ɯ_ja', 'にょ': 'ɲ_ja o_ja',
    'ひゃ': 'ç_ja a_ja', 'ひゅ': 'ç_ja ɯ_ja', 'ひょ': 'ç_ja o_ja',
    'みゃ': 'mʲ_ja a_ja', 'みゅ': 'mʲ_ja ɯ_ja', 'みょ': 'mʲ_ja o_ja',
    'りゃ': 'ɾʲ_ja a_ja', 'りゅ': 'ɾʲ_ja ɯ_ja', 'りょ': 'ɾʲ_ja o_ja',
    'ぎゃ': 'ɡ_ja a_ja', 'ぎゅ': 'ɡ_ja ɯ_ja', 'ぎょ': 'ɡ_ja o_ja',
    'じゃ': 'dʑ_ja a_ja', 'じゅ': 'dʑ_ja ɯ_ja', 'じょ': 'dʑ_ja o_ja',
    'びゃ': 'bʲ_ja a_ja', 'びゅ': 'bʲ_ja ɯ_ja', 'びょ': 'bʲ_ja o_ja',
    'ぴゃ': 'p_ja a_ja', 'ぴゅ': 'p_ja ɯ_ja', 'ぴょ': 'p_ja o_ja',
    
    # Small tsu (sokuon)
    'っ': 'tː_ja', 'ッ': 'tː_ja',
    # Choonpu (long vowel)
    'ー': 'aː_ja',
}


def build_dictionary():
    print(f"Loading metadata from {META_PATH}...")
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    word_to_ph = defaultdict(Counter)

    for item in metadata:
        txt = item.get("txt", [])
        ph = item.get("ph", [])
        ph2words = item.get("ph2words", [])

        word_phs = defaultdict(list)
        for p, w_idx in zip(ph, ph2words):
            word_phs[w_idx].append(p)

        for w_idx, p_list in word_phs.items():
            if w_idx < len(txt):
                w = txt[w_idx].strip()
                if w and w not in ("<SP>", "<AP>", "AP", "SP"):
                    clean_p = []
                    for p in p_list:
                        if p in ("<SP>", "<AP>", "AP", "SP", ""):
                            continue
                        if clean_p and clean_p[-1] == p and p.startswith(("a_", "i_", "ɯ_", "e_", "o_")):
                            continue
                        clean_p.append(p)
                    if clean_p:
                        word_to_ph[w][" ".join(clean_p)] += 1

    # Merge corpus words with Kana table
    final_dict = {}
    for kana, ph_seq in KANA_TO_PHONEMES.items():
        final_dict[kana] = ph_seq

    for word, counter in word_to_ph.items():
        canonical_ph = counter.most_common(1)[0][0]
        final_dict[word] = canonical_ph

    os.makedirs(os.path.dirname(DICT_PATH), exist_ok=True)
    with open(DICT_PATH, "w", encoding="utf-8") as f:
        for word in sorted(final_dict.keys()):
            f.write(f"{word}\t{final_dict[word]}\n")

    print(f"[Success] Saved {len(final_dict)} entries to {DICT_PATH}")


if __name__ == "__main__":
    build_dictionary()
