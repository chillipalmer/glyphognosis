"""Importers for transcribed real corpora.

Each importer returns ``(corpus, key)``: a corpus with neutral sign IDs
(``S0001`` ...) and a key mapping each neutral ID to the conventional reading
it came from. The key is ground truth: it belongs on the evaluator side only
and must never be passed to a solver.

Real corpora are third-party data. Keep them, and anything derived from them,
in the git-ignored ``data/`` folder, and report them under neutral labels.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Iterable

from .schema import Corpus, Inscription, Segment, SignToken, TokenStatus

# --- transliterated syllabic texts (word = signs joined by "-") ---------------

_LOST = {"[", "]", "⟦", "⟧"}
_UNDERDOT = "̣"


def _neutralise(raw: list[list[list[tuple[str | None, TokenStatus]]]]
                ) -> tuple[list[list[list[tuple[str | None, TokenStatus]]]], dict[str, str]]:
    """Replace readings by neutral IDs, most frequent first (deterministic)."""
    freq = Counter(r for ins in raw for w in ins for r, _ in w if r is not None)
    order = sorted(freq, key=lambda r: (-freq[r], r))
    width = max(4, len(str(len(order))))
    ids = {r: f"S{i + 1:0{width}d}" for i, r in enumerate(order)}
    out = [[[(ids[r] if r is not None else None, st) for r, st in w] for w in ins] for ins in raw]
    return out, {v: k for k, v in ids.items()}


def _build(corpus_id: str, items: list[tuple[str, list[list[tuple[str | None, TokenStatus]]], str]],
           dividers: bool, source: str | None, license: str | None) -> tuple[Corpus, dict[str, str]]:
    neutral, key = _neutralise([ws for _, ws, _ in items])
    ins = []
    for (iid, _, original), words in zip(items, neutral):
        segs = [Segment(kind="word" if dividers else "line",
                        tokens=[SignToken(s, st) for s, st in w], divider_after=dividers and i < len(words) - 1)
                for i, w in enumerate(words) if w]
        if segs:
            ins.append(Inscription(iid, corpus_id, segs, original_transcription=original, source=source,
                                   license=license))
    return Corpus(corpus_id, ins, provenance={"source": source, "license": license}), key


def numeral_signs(n: int, bases: tuple[int, ...] = (10000, 1000, 100, 10, 1)) -> list[str]:
    """A number written additively: one sign per unit of each power of ten (as many scripts do)."""
    out = []
    for b in bases:
        out += [f"#{b}"] * (n // b)
        n %= b
    return out


def parse_syllabic_word(word: str, numerals: bool = True) -> list[tuple[str | None, TokenStatus]]:
    """One transliterated word, e.g. ``ko-no-so``, ``[•]-ro``, ``pa-i-to?``, ``VIR``, ``12``.

    Signs are separated by hyphens. Lost signs (``[•]``, ``•``) become
    missing tokens; signs with an underdot or a ``?`` become uncertain; square
    brackets around a sign mark it as restored, which is treated as missing
    (editorial restorations are not evidence). Uppercase tokens are kept as
    single signs (word signs). Numbers become additive numeral signs.
    """
    w = unicodedata.normalize("NFD", word.strip())
    if not w:
        return []
    if numerals and re.fullmatch(r"\d+", w):
        return [(s, TokenStatus.CERTAIN) for s in numeral_signs(int(w))]
    out: list[tuple[str | None, TokenStatus]] = []
    depth = 0  # inside square brackets = editorial restoration
    for part in w.split("-"):
        kept, restored = [], False
        for ch in part:
            if ch in "[⟦":
                depth += 1
            elif ch in "]⟧":
                depth = max(0, depth - 1)
            elif depth > 0:
                restored = True
            else:
                kept.append(ch)
        core = "".join(kept)
        uncertain = _UNDERDOT in core or core.endswith("?")
        core = unicodedata.normalize("NFC", core.replace(_UNDERDOT, "").rstrip("?"))
        if restored or not core or set(core) <= {"•", ".", "…", "x", "X"}:
            out.append((None, TokenStatus.MISSING))
        else:
            out.append((core, TokenStatus.UNCERTAIN if uncertain else TokenStatus.CERTAIN))
    return out


def from_transliteration(texts: Iterable[tuple[str, str]], corpus_id: str, numerals: bool = True,
                         source: str | None = None, license: str | None = None) -> tuple[Corpus, dict[str, str]]:
    """Texts as ``(id, transliteration)``; words separated by whitespace, ``,`` or ``|``.

    Word dividers are taken as attested (as in scripts that write them). Lines
    of one text are joined; a text becomes one inscription.
    """
    items = []
    for iid, text in texts:
        words = [parse_syllabic_word(w, numerals) for w in re.split(r"[\s,|]+", text) if w.strip()]
        words = [w for w in words if w]
        if words:
            items.append((iid, words, text))
    return _build(corpus_id, items, True, source, license)


# --- running text in an existing script (letters or characters as signs) ------

def strip_marks(text: str) -> str:
    """Remove combining marks (vowel points, accents, cantillation), keeping base letters."""
    return unicodedata.normalize("NFC", "".join(ch for ch in unicodedata.normalize("NFD", text)
                                                 if not unicodedata.combining(ch)))


def from_plain_text(text: str, corpus_id: str, words_per_inscription: int = 12, dividers: bool = True,
                    keep: str = "L", lowercase: bool = True, remove_marks: bool = False,
                    chars_per_inscription: int = 60, source: str | None = None,
                    license: str | None = None) -> tuple[Corpus, dict[str, str]]:
    """Each character is a sign. Characters outside the Unicode categories in
    ``keep`` (default letters) are dropped. With ``dividers``, whitespace
    separates words and every ``words_per_inscription`` words make one
    inscription; without, the text is cut into inscriptions of
    ``chars_per_inscription`` signs and no dividers are recorded (for scripts
    written without spaces).
    """
    if remove_marks:
        text = strip_marks(text)
    if lowercase:
        text = text.lower()
    ok = lambda ch: unicodedata.category(ch)[0] in keep or unicodedata.category(ch) in keep.split(",")
    items = []
    if dividers:
        words = [[(ch, TokenStatus.CERTAIN) for ch in w if ok(ch)] for w in text.split()]
        words = [w for w in words if w]
        for i in range(0, len(words), words_per_inscription):
            chunk = words[i:i + words_per_inscription]
            items.append((f"T{i // words_per_inscription + 1:06d}", chunk, ""))
    else:
        signs = [(ch, TokenStatus.CERTAIN) for ch in text if ok(ch)]
        for i in range(0, len(signs), chars_per_inscription):
            items.append((f"T{i // chars_per_inscription + 1:06d}", [signs[i:i + chars_per_inscription]], ""))
    return _build(corpus_id, items, dividers, source, license)


# --- reference text for a candidate language ----------------------------------

def words_as_units(text: str, keep: str = "L", lowercase: bool = True, remove_marks: bool = True,
                   words_per_text: int = 12) -> list[list[list[str]]]:
    """Reference text in the reference_text.json shape: texts of words of letter units."""
    if remove_marks:
        text = strip_marks(text)
    if lowercase:
        text = text.lower()
    words = [[ch for ch in w if unicodedata.category(ch)[0] in keep] for w in text.split()]
    words = [w for w in words if w]
    return [words[i:i + words_per_text] for i in range(0, len(words), words_per_text)]


# Greek letters to phonemes: one symbol per phoneme; aspirates and double consonants
# are single phonemes (as most syllabic and alphabetic spellings treat them).
_GREEK = {
    "α": "a", "β": "b", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "e", "θ": "T", "ι": "i", "κ": "k",
    "λ": "l", "μ": "m", "ν": "n", "ξ": "X", "ο": "o", "π": "p", "ρ": "r", "σ": "s", "ς": "s", "τ": "t",
    "υ": "u", "φ": "F", "χ": "K", "ψ": "P", "ω": "o",
}
GREEK_VOWELS = ["a", "e", "i", "o", "u"]


def greek_phonemes(text: str, words_per_text: int = 12, merge: dict[str, str] | None = None,
                   long_digraphs: bool = False, split_doubles: bool = False) -> list[list[list[str]]]:
    """Polytonic or monotonic Greek text to phoneme words (accents and breathings dropped,
    long and short vowels merged, ``γ`` before velars read as a nasal).

    Options for reading an older stage of the language or a spelling that marks fewer
    distinctions:

    * ``long_digraphs``: ``ει`` and ``ου`` are single vowels (``e``, ``o``), as in classical
      spelling, where they mostly write long monophthongs;
    * ``split_doubles``: ``ξ`` and ``ψ`` become two phonemes (``k s``, ``p s``);
    * ``merge``: phoneme -> phoneme, applied last (e.g. ``{"l": "r", "F": "p"}``), for
      distinctions the target spelling does not make.
    """
    merge = merge or {}
    out = []
    for w in strip_marks(text).lower().split():
        if long_digraphs:
            w = w.replace("ει", "ε").replace("ου", "ο")
        ph = [_GREEK[ch] for ch in w if ch in _GREEK]
        ph = ["n" if p == "g" and i + 1 < len(ph) and ph[i + 1] in {"g", "k", "K", "X"} else p
              for i, p in enumerate(ph)]
        if split_doubles:
            ph = [q for p in ph for q in {"X": ["k", "s"], "P": ["p", "s"]}.get(p, [p])]
        ph = [merge.get(p, p) for p in ph]
        if ph:
            out.append(ph)
    return [out[i:i + words_per_text] for i in range(0, len(out), words_per_text)]
