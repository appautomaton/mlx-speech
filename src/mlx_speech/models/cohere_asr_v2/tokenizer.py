"""Tokenizer wrapper for Cohere Transcribe 2 (main + alignment tokenizers)."""

from __future__ import annotations

import unicodedata
from pathlib import Path

from tokenizers import Tokenizer, pre_tokenizers

LANGUAGES: frozenset[str] = frozenset(
    {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}
)
TRANSCRIPT_MODES: frozenset[str] = frozenset({"verbatim", "clean"})
NO_SPACE_LANGS: frozenset[str] = frozenset({"ja", "zh"})
WORD_START_TOKEN = "▁"


def is_chinese_or_japanese_char(char: str) -> bool:
    codepoint = ord(char)
    cat = unicodedata.category(char)
    # Exclude punctuation, symbols, and combining marks inside CJK/kana blocks
    # (e.g. U+30FB katakana middle dot, U+30A0, U+3099/U+309A combining dakuten).
    if cat[0] in ("P", "S", "M"):
        return False
    return (
        codepoint in (0x3005, 0x3007)  # 々, 〇
        or (0x4E00 <= codepoint <= 0x9FFF)
        or (0x3400 <= codepoint <= 0x4DBF)
        or (0x20000 <= codepoint <= 0x2A6DF)
        or (0x2A700 <= codepoint <= 0x2B73F)
        or (0x2B740 <= codepoint <= 0x2B81F)
        or (0x2B820 <= codepoint <= 0x2EE5F)  # CJK Ext E, F, I
        or (0x30000 <= codepoint <= 0x323AF)  # CJK Ext G, H
        or (0xF900 <= codepoint <= 0xFAFF)
        or (0x2F800 <= codepoint <= 0x2FA1F)
        or (0x3040 <= codepoint <= 0x30FF)
        or (0x31F0 <= codepoint <= 0x31FF)
        or (0xFF66 <= codepoint <= 0xFF9F)
    )


def is_chinese_or_japanese_script(text: str) -> bool:
    text = unicodedata.normalize("NFC", text)
    letters = [c for c in text if unicodedata.category(c).startswith("L")]
    return bool(letters) and 2 * sum(is_chinese_or_japanese_char(c) for c in letters) > len(letters)


def _is_word_char(char: str) -> bool:
    """Non-CJK/kana letter or number character belonging to an inline word/number run."""
    if is_chinese_or_japanese_char(char):
        return False
    cat = unicodedata.category(char)
    return cat.startswith("L") or cat.startswith("N")


def split_no_space_units(text: str) -> list[str]:
    """Split CJK/Japanese text into intact single CJK/kana characters and inline Latin/number runs.

    NFC-normalizes input first so NFD Japanese dakuten (e.g. macOS `か\\u3099`) and accented
    Latin stay intact, and avoids upstream `tokenizer.tokenize()` splitting non-vocab CJK
    characters into individual UTF-8 byte tokens that decode to U+FFFD and get dropped.
    """
    text = unicodedata.normalize("NFC", text)
    units: list[str] = []
    buf: list[str] = []
    n = len(text)

    def flush() -> None:
        if buf:
            units.append("".join(buf))
            buf.clear()

    for i, ch in enumerate(text):
        if is_chinese_or_japanese_char(ch):
            flush()
            units.append(ch)
        elif unicodedata.category(ch) == "Mn":
            # Attach combining marks to a preceding non-CJK word run; ignore orphan/post-CJK Mn
            if buf:
                buf.append(ch)
        elif _is_word_char(ch):
            buf.append(ch)
        elif ch in ("'", "’", "-") and buf and i + 1 < n and _is_word_char(text[i + 1]):
            buf.append(ch)
        elif (
            ch == "."
            and buf
            and unicodedata.category(buf[-1]).startswith("N")
            and i + 1 < n
            and unicodedata.category(text[i + 1]).startswith("N")
        ):
            buf.append(ch)
        else:
            flush()
    flush()
    return units


class CohereAsrV2Tokenizer:
    """Thin wrapper over HuggingFace `tokenizers` JSON files (no transformers)."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        alignment_tokenizer: Tokenizer | None = None,
        *,
        word_start_token: str = WORD_START_TOKEN,
    ) -> None:
        self._tokenizer = tokenizer
        self._alignment_tokenizer = alignment_tokenizer
        self.word_start_token = word_start_token

        start_id = tokenizer.token_to_id(word_start_token)
        if start_id is None:
            raise ValueError(f"Word-start token {word_start_token!r} not found in tokenizer")
        self.decoder_start_token_id = int(start_id)

        eos_id = tokenizer.token_to_id("<|endoftext|>")
        if eos_id is None:
            raise ValueError("<|endoftext|> not found in tokenizer")
        self.eos_token_id = int(eos_id)

        pad_id = tokenizer.token_to_id("<pad>")
        self.pad_token_id = int(pad_id) if pad_id is not None else 2

        self.alignment_blank_id: int | None = None
        if alignment_tokenizer is not None:
            blank_id = alignment_tokenizer.token_to_id(word_start_token)
            if blank_id is None:
                raise ValueError(
                    f"Alignment blank token {word_start_token!r} not found in alignment_tokenizer"
                )
            self.alignment_blank_id = int(blank_id)

        self._metaspace_splitter = pre_tokenizers.Metaspace(
            replacement=word_start_token, prepend_scheme="never", split=True
        )

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "CohereAsrV2Tokenizer":
        model_dir = Path(model_dir)
        tok_path = model_dir / "tokenizer.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")
        tokenizer = Tokenizer.from_file(str(tok_path))

        align_tok_path = model_dir / "alignment_tokenizer" / "tokenizer.json"
        alignment_tokenizer = (
            Tokenizer.from_file(str(align_tok_path)) if align_tok_path.exists() else None
        )
        return cls(tokenizer, alignment_tokenizer)

    def _require_token_id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError(f"Special token {token!r} not found in tokenizer")
        return int(token_id)

    def get_decoder_prompt_ids(
        self,
        language: str | None = None,
        transcript_mode: str = "verbatim",
    ) -> list[int]:
        """Build the 6-token decoder prompt matching upstream CohereAsrV2Processor.

        Order: [▁, <|startofcontext|>, <|startoftranscript|>, <|pnc|>,
                <|{transcript_mode}|>, <|{language}| or <|unklang|>]
        """
        if language is not None and language not in LANGUAGES:
            raise ValueError(
                f"Unsupported language {language!r}. Expected None or one of {sorted(LANGUAGES)}."
            )
        if transcript_mode not in TRANSCRIPT_MODES:
            raise ValueError(
                f"Unsupported transcript_mode {transcript_mode!r}. "
                f"Expected one of {sorted(TRANSCRIPT_MODES)}."
            )
        lang_token = "<|unklang|>" if language is None else f"<|{language}|>"
        mode_token = f"<|{transcript_mode}|>"
        return [
            self.decoder_start_token_id,
            self._require_token_id("<|startofcontext|>"),
            self._require_token_id("<|startoftranscript|>"),
            self._require_token_id("<|pnc|>"),
            self._require_token_id(mode_token),
            self._require_token_id(lang_token),
        ]

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        return self._tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens).strip()

    def split_words(self, text: str, *, no_space: bool) -> list[str]:
        """Split text into timed units: intact chars + inline words for zh/ja, words otherwise."""
        if no_space:
            return split_no_space_units(text)
        normalizer = self._tokenizer.normalizer
        normalized = normalizer.normalize_str(text) if normalizer is not None else text
        pieces = [word for word, _ in self._metaspace_splitter.pre_tokenize_str(normalized)]
        decoder = self._tokenizer.decoder
        if decoder is not None:
            return [decoder.decode([p]) for p in pieces]
        return [p.replace(self.word_start_token, " ").strip() for p in pieces]

    def map_to_ctc_labels(
        self, text: str, *, language: str | None = None
    ) -> tuple[list[tuple[str, list[int]]], list[int], int]:
        """Map text into `(unit, ctc_label_ids)` pairs, flat label list, and repeat count."""
        if language is not None and language not in LANGUAGES:
            raise ValueError(
                f"Unsupported language {language!r}. Expected None or one of {sorted(LANGUAGES)}."
            )
        if self._alignment_tokenizer is None or self.alignment_blank_id is None:
            raise RuntimeError("alignment_tokenizer is required for word timestamp alignment")
        no_space = language in NO_SPACE_LANGS or (
            language is None and is_chinese_or_japanese_script(text)
        )
        blank_id = self.alignment_blank_id
        words: list[tuple[str, list[int]]] = []
        for word in self.split_words(text, no_space=no_space):
            norm_word = unicodedata.normalize("NFKC", word).casefold()
            ids = self._alignment_tokenizer.encode(norm_word, add_special_tokens=False).ids
            words.append((word, [int(i) for i in ids if int(i) != blank_id]))
        labels = [label for _, w_labels in words for label in w_labels]
        repeats = sum(a == b for a, b in zip(labels, labels[1:]))
        return words, labels, repeats
