#!/usr/bin/env python3
"""scoring.py — CER/WER scoring, battery §E convention (vendored).

Vendored from Kore_code/test_battery/battery.py + own_stt/eval_cer.py so
the shipped app has no Plan_B dependency. Convention (locked):
  - hi rows: phoneme CER — ref and hyp both romanized via
    deva_to_roman, then g2p_en folded phones; word WER on the romanized
    text.
  - en/hng rows: char CER + word WER on normalized Roman; any Devanagari
    in the hyp is romanized first (the STT code-switches Devanagari into
    Hinglish hyps).
An empty hyp scores CER/WER 100.
"""
import re
import string
import unicodedata

import numpy as np

# --- normalization ---
_STRIP_EN = str.maketrans({c: None for c in string.punctuation})
_STRIP_DEVA = str.maketrans({c: None for c in "।,.?!-—:;\"'()" + "ऀँंः़"})
_DEVA = re.compile(r"[ऀ-ॿ]")
_DIGIT_WORD = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "०": "zero", "१": "one", "२": "two", "३": "three", "४": "four",
    "५": "five", "६": "six", "७": "seven", "८": "eight", "९": "nine",
}
# Hindi tokens that mark a Roman-script line as Hinglish. Deliberately
# Hindi-only (no "please"/"call"/"wait" — pure-English lines must stay en).
HINGLISH_WORDS = frozenset("""
aap aapka aapki aapko kya hai hain ho karo karein karta karti karna kar
main mujhe nahi nahin theek thik thoda kripya batao bataiye bata phir
chahiye hoon hoga dijiye kaise kitna jaldi dobara shukriya dhanyavaad
dhanyawad accha wahan yahan aage lijiye dekh bhej lena dena bhi toh hum
tum wala wali bahut abhi kal aaj yeh woh usko isko rakh paas baat sun
samajh ka ki ke ko mein sab acha fir milenge karte raha rahi rahe hu
karu karun karoon karunga karungi sakta sakti sakte madad sahayata
chahie jaisa aisa andar bahar upar neeche kahan kyun kaun kab kitne
thodi der zara ab
le lo de jao jaa jaye jayega jayegi jaana jaane wapas seedha seedhi
bhejo karlo karke karne lagta lagti laga lagega lagegi rahega rahegi se
bana banao bolo poochho poocho pucho sunao batana bataye lekin warna
chalo ruko rukna baad pehle hamesha hota hoti hote hua hui gaya
""".split())

# --- Devanagari -> Roman transliteration (unambiguous direction) ---
_DEVA_TO_ROMAN = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o",
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "f", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh",
    "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "d",
    "ढ़": "rh", "फ़": "f", "य़": "y", "ऩ": "n", "ऱ": "r",
    "क़": "q", "ख़": "kh", "ग़": "g", "ज़": "z", "ड़": "d", "ढ़": "rh", "फ़": "f",
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}

_CONSONANTS = set("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह"
                  "क़ख़ग़ज़ड़ढ़फ़")   # single-codepoint chars only (nukta forms
                                  # must NOT split ़ into this set)
_MATRAS = set("ािीुूृेैोौॉॅ")
_VOWELS = set("अआइईउऊऋएऐओऔऑ") | _MATRAS


def _syncope(s: str, i: int) -> bool:
    """True if the inherent schwa after consonant s[i] is deleted in speech
    (Hindi schwa syncope): the schwa of a word's SECOND syllable deletes
    when a consonant+vowel follows; kept before consonant clusters, after
    conjunct onsets, and in every other position. Matches the corpus
    spelling convention ("milne" not "milane", "karna" not "karana")."""
    if i > 0 and s[i - 1] == "्":
        return False                          # conjunct onset
    if i + 2 < len(s) and s[i + 2] in "़्":
        return False                          # consonant cluster follows
    if i + 2 >= len(s) or s[i + 2] not in _VOWELS:
        return False                          # no consonant+vowel follows
    w = s.rfind(" ", 0, i) + 1
    vowels = 0                                # syllable count up to this schwa
    for k in range(w, i):
        ch = s[k]
        if ch in _VOWELS:
            vowels += 1
        elif ch in _CONSONANTS:
            nxt = s[k + 1] if k + 1 < len(s) else ""
            if nxt and nxt not in _MATRAS and nxt not in "़्":
                vowels += 1                   # inherent schwa
    return vowels == 1                        # second syllable -> delete


def deva_to_roman(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    out = []
    for i, ch in enumerate(s):
        if ch in "़्":                 # halant / nukta — skip
            continue
        if (ch == "च" and i + 2 < len(s) and s[i + 1] == "्"
                and s[i + 2] == "छ"):
            continue                    # च्छ -> "chh" (corpus "achha")
        if ch == "ं":                       # anusvara: m before p/b family
            nxt = s[i + 1] if i + 1 < len(s) else ""
            out.append("m" if nxt and nxt in "पबफभ" else "n")
            continue
        out.append(_DEVA_TO_ROMAN.get(ch, ch))
        if ch in _CONSONANTS:
            nxt = s[i + 1] if i + 1 < len(s) else ""
            if nxt == "ं":
                out.append("a")              # schwa before anusvara is spoken
            elif nxt and nxt in "अआइईउऊऋएऐओऔऑ":
                out.append("a")              # before an independent vowel
            elif nxt in _CONSONANTS and not _syncope(s, i):
                # inherent schwa; word-final consonants take none (Hindi
                # final-schwa deletion: "swagat" not "swagata")
                out.append("a")
    return "".join(out)


def _expand_digits(s: str) -> str:
    return re.sub(r"[0-9०-९]", lambda m: _DIGIT_WORD[m.group(0)] + " ", s)


def normalize(text: str, deva: bool) -> tuple[list[str], str]:
    s = text.translate(_STRIP_DEVA if deva else _STRIP_EN)
    if not deva:
        s = s.lower()
    s = _expand_digits(s)
    s = re.sub(r"\s+", " ", s).strip()
    words = s.split()
    return words, "".join(words)


def _ed(a: list, b: list) -> int:
    d = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
    for i in range(len(a) + 1):
        d[i, 0] = i
    for j in range(len(b) + 1):
        d[0, j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1,
                          d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
    return int(d[len(a), len(b)])


_G2P = None


def _g2p():
    global _G2P
    if _G2P is None:
        from g2p_en import G2p
        _G2P = G2p()
    return _G2P


_PHONE_FOLD = {"AH": "A", "AE": "A", "AA": "A", "AO": "A", "AW": "A",
               "AX": "A", "IY": "I", "IH": "I", "EH": "E", "EY": "E",
               "UH": "U", "UW": "U", "ER": "R", "OW": "O", "W": "V"}


def phoneme_string(text: str) -> list[str]:
    """Roman text -> folded g2p_en phone list (digits expanded to words)."""
    if not text.strip():
        return []
    s = _expand_digits(text)
    s = re.sub(r"[^a-z\s]", "", s.lower())
    phones = []
    for p in _g2p()(s):
        p = re.sub(r"\d", "", p)
        phones.append(_PHONE_FOLD.get(p, p))
    return phones


def lang_of(text: str) -> str:
    if _DEVA.search(text):
        return "hi"
    if set(re.findall(r"[a-z]+", text.lower())) & HINGLISH_WORDS:
        return "hng"
    return "en"


def score_row(ref: str, hyp: str) -> dict:
    """battery-convention per-row score; returns a dict."""
    lang = lang_of(ref)
    ref_r = deva_to_roman(ref)
    hyp_r = deva_to_roman(hyp)
    words_ref, chars_ref = normalize(ref_r, deva=False)
    words_hyp, chars_hyp = normalize(hyp_r, deva=False)
    wer_ed = _ed(words_ref, words_hyp)
    wer_n = len(words_ref)
    if lang == "hi":
        ph_ref = phoneme_string(ref_r)
        ph_hyp = phoneme_string(hyp_r)
        cer_ed, cer_n = _ed(ph_ref, ph_hyp), len(ph_ref)
    else:
        cer_ed = _ed(list(chars_ref), list(chars_hyp))
        cer_n = len(chars_ref)
    wer = 100.0 if wer_n == 0 else 100.0 * wer_ed / wer_n
    cer = 100.0 if cer_n == 0 else 100.0 * cer_ed / cer_n
    return {"lang": lang, "wer_ed": wer_ed, "wer_n": wer_n, "wer": wer,
            "cer_ed": cer_ed, "cer_n": cer_n, "cer": cer}
