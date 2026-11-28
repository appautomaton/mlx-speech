"""Tokenizer, prompt contract, task protocol, and pure-Python text frontend for Ming-3.0-tts-tiny.

Matches ``ming_tiny/prompt_contract.py``, ``ming_tiny/task_protocol.py``, and
``frontend/{text_processing,text_segment_cut,toolkit,audio_processing}.py``
without requiring ``transformers``, ``pynini``, or ``inflect``.
"""

from __future__ import annotations

import json
import re
import string
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from .config import BASE_PROTOCOL, MingTTSProtocolConfig

FORMAL_SEED = 1234
FORMAL_PODCAST_SEED = 1235
FORMAL_CFG = 2.0
FORMAL_TEMPERATURE = 0.0
FORMAL_FLOW_STEPS = 10
FORMAL_SIGMA = 0.25

OLD_SHIFT_DECODE_ALIGNMENT = "old_shift"
UNSHIFTED_DECODE_ALIGNMENT = "unshifted"

BASE_DESCRIPTION_PREFIX = (
    "<role>HUMAN</role>"
    "Please generate speech based on the following description.\n"
)
BASE_TEXT_PREFIX = "\n Text input:\n"
BASE_TEXT_PREFIX_NO_RML = " Text input:\n"
BASE_ASSISTANT_PREFIX = "<role>ASSISTANT</role>"

THINKING_SYSTEM_PREFIX = "<role>SYSTEM</role>detailed thinking off"
THINKING_DESCRIPTION_PREFIX = (
    "<role>HUMAN</role>"
    "Please generate speech based on the following description.\n"
)
THINKING_TEXT_PREFIX = "\n Text input:\n"
THINKING_TEXT_PREFIX_NO_RML = " Text input:\n"
THINKING_ASSISTANT_PREFIX = "<role>ASSISTANT</role>\n<think></think>"

CONTROL_FIELD_ORDER = (
    "序号",
    "说话人",
    "方言",
    "情感",
    "风格",
    "语速",
    "基频",
    "音量",
    "BGM",
    "IP",
)
EMOTION_CONTROL_FIELD_ORDER = (
    "序号",
    "说话人",
    "方言",
    "风格",
    "语速",
    "基频",
    "音量",
    "情感",
    "BGM",
    "IP",
)
BGM_FIELD_ORDER = ("Genre", "Mood", "Instrument", "Theme", "ENV", "SNR")

DIALECT_VALUES = frozenset({"广粤话", "川渝话"})
EMOTION_VALUES = frozenset({"中性", "悲伤", "愤怒", "高兴", "惊讶", "恐惧", "厌恶"})
SPEED_VALUES = frozenset({"慢速", "中速", "快速"})
PITCH_VALUES = frozenset({"低", "中", "高"})
VOLUME_VALUES = frozenset({"低", "中", "高"})

PARALINGUISTIC_TAGS = (
    "[Breathing]",
    "[Cough]",
    "[Sigh]",
    "[Laughter]",
    "[Surprise-ah]",
    "[Surprise-oh]",
    "[Dissatisfaction-hnn]",
    "[Uhm]",
    "[Confirmation-en]",
    "[Question-ei]",
    "[Question-ah]",
    "[Question-en]",
    "[Question-oh]",
    "[Question-huh]",
)

DIALECT_ALIASES = {
    "cantonese": "广粤话",
    "canton": "广粤话",
    "粤语": "广粤话",
    "广州话": "广粤话",
    "sichuan": "川渝话",
    "sichuanese": "川渝话",
    "chuanyu": "川渝话",
    "chuanyu dialect": "川渝话",
    "四川话": "川渝话",
    "重庆话": "川渝话",
}
EMOTION_ALIASES = {
    "happy": "高兴",
    "sad": "悲伤",
    "angry": "愤怒",
    "neutral": "中性",
    "surprised": "惊讶",
    "surprise": "惊讶",
    "fearful": "恐惧",
    "fear": "恐惧",
    "disgusted": "厌恶",
    "disgust": "厌恶",
}

TARGET_LANGUAGE_NAMES = {
    "arabic": "Arabic",
    "canton": "Canton",
    "cantonese": "Canton",
    "chinese": "Chinese",
    "czech": "Czech",
    "dutch": "Dutch",
    "english": "English",
    "finnish": "Finnish",
    "french": "French",
    "german": "German",
    "greek": "Greek",
    "hindi": "Hindi",
    "indonesian": "Indonesian",
    "italian": "Italian",
    "japanese": "Japanese",
    "korean": "Korean",
    "polish": "Polish",
    "portuguese": "Portuguese",
    "romanian": "Romanian",
    "russian": "Russian",
    "spanish": "Spanish",
    "thai": "Thai",
    "turkish": "Turkish",
    "ukrainian": "Ukrainian",
    "vietnamese": "Vietnamese",
    "ar": "Arabic",
    "cs": "Czech",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "hi": "Hindi",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "th": "Thai",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh-hk": "Canton",
}

_CHINESE_TEXT_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_TTS_INLINE_CONTROL_PATTERN = re.compile(
    r"\[[^\]\n]{1,128}\]|\([A-Za-z][A-Za-z _-]{0,127}\)"
)
_TTS_SPEAKER_LABEL_PATTERN = re.compile(r"(?im)^\s*speaker[_ ]?\d+\s*[:\uff1a]\s*")
_PODCAST_SPEAKER_RE = re.compile(r"^\s*speaker_(\d+)\s*:")
_WEAK_TAIL_PUNCT = "，,、;；"

SILENCE_FRAME_SECONDS = 0.1
SILENCE_THRESHOLD = 1e-3
SILENCE_TAIL_SECONDS = 0.3


@dataclass(frozen=True)
class TaskSpec:
    name: str
    conditioning: str
    include_target_language: bool
    instruction_kind: str
    reference_count: str
    prompt_text_mode: str
    allowed_languages: frozenset[str] | None = None


TASK_SPECS: dict[str, TaskSpec] = {
    "seed": TaskSpec(
        "seed", "prompt_latent", True, "none", "one", "one", frozenset({"Chinese", "English"})
    ),
    "multilingual": TaskSpec(
        "multilingual",
        "prompt_latent",
        True,
        "none",
        "one",
        "one",
        frozenset({"German", "Spanish", "French", "Korean", "Japanese"}),
    ),
    "podcast": TaskSpec("podcast", "multi_speaker", True, "none", "many", "many"),
    "basic": TaskSpec("basic", "speaker_only", False, "basic", "one", "none"),
    "emotion": TaskSpec("emotion", "speaker_only", False, "emotion", "one", "none"),
    "dialect": TaskSpec("dialect", "speaker_only", False, "dialect", "one", "none"),
    "voice_design": TaskSpec("voice_design", "masked_speaker", False, "style", "none", "none"),
    "ip": TaskSpec("ip", "masked_speaker", False, "ip", "none", "none"),
    "freeform": TaskSpec("freeform", "masked_speaker", False, "freeform", "optional_one", "none"),
    "paralinguistic": TaskSpec(
        "paralinguistic",
        "prompt_latent",
        True,
        "none",
        "one",
        "one",
        frozenset({"Chinese", "English"}),
    ),
}

TASK_ALIASES = {
    "tts": "seed",
    "clone": "seed",
    "zero_shot": "seed",
    "basic_attributes": "basic",
    "basic_attribute": "basic",
    "emotion_cv3": "emotion",
    "emotion_cv3n": "emotion",
    "style": "voice_design",
    "voice": "voice_design",
    "voice_actor": "ip",
    "nvbench": "paralinguistic",
}


class MingTokenizer:
    """Thin wrapper over ``tokenizers.Tokenizer`` enforcing Ming-3.0-tts-tiny token IDs."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        *,
        eos_token_id: int,
        special_tokens: frozenset[str] = frozenset(),
    ):
        self._tokenizer = tokenizer
        self.eos_token_id = int(eos_token_id)
        self.special_tokens = special_tokens

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> MingTokenizer:
        root = Path(model_dir)
        tok_path = root / "tokenizer.json"
        if not tok_path.is_file():
            raise FileNotFoundError(f"missing tokenizer.json in {root}")
        tokenizer = Tokenizer.from_file(str(tok_path))

        eos_id: int | None = None
        special: set[str] = set()
        cfg_path = root / "tokenizer_config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            eos_tok = cfg.get("eos_token")
            if isinstance(eos_tok, dict):
                eos_tok = eos_tok.get("content")
            if isinstance(eos_tok, str):
                eos_id = tokenizer.token_to_id(eos_tok)
            for entry in (cfg.get("added_tokens_decoder") or {}).values():
                if isinstance(entry, dict) and entry.get("special") and entry.get("content"):
                    special.add(str(entry["content"]))

        raw_tok = json.loads(tok_path.read_text(encoding="utf-8"))
        for entry in raw_tok.get("added_tokens") or ():
            if isinstance(entry, dict) and entry.get("special") and entry.get("content"):
                special.add(str(entry["content"]))

        if eos_id is None:
            eos_id = tokenizer.token_to_id("<|role_end|>")
        if eos_id is None:
            raise ValueError(f"could not determine eos_token_id from {root}")
        return cls(tokenizer, eos_token_id=eos_id, special_tokens=frozenset(special))

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def token_to_id(self, token: str) -> int | None:
        return self._tokenizer.token_to_id(token)

    def validate(
        self, tts_config: MingTTSProtocolConfig, llm_eos_ids: tuple[int, ...]
    ) -> dict[str, int]:
        if tts_config.tokenizer_contract == BASE_PROTOCOL:
            expected = {
                "<audioPatch>": tts_config.audio_patch_token_id,
                "<audio>": tts_config.audio_start_token_id,
                "</audio>": tts_config.audio_end_token_id,
                "<spk>": tts_config.speaker_start_token_id,
                "</spk>": tts_config.speaker_end_token_id,
            }
        else:
            expected = {
                "<|audio_pad|>": tts_config.audio_patch_token_id,
                "<|audio_start|>": tts_config.audio_start_token_id,
                "<|audio_end|>": tts_config.audio_end_token_id,
                "<spk>": tts_config.speaker_start_token_id,
                "</spk>": tts_config.speaker_end_token_id,
            }
        actual = {tok: self.token_to_id(tok) for tok in expected}
        mismatches = {
            tok: (want, actual[tok]) for tok, want in expected.items() if actual[tok] != want
        }
        if mismatches:
            raise ValueError(f"Ming tokenizer IDs disagree with config: {mismatches}")
        for tok, want in expected.items():
            encoded = self.encode(tok)
            if encoded != [want]:
                raise ValueError(f"{tok!r} encoded to {encoded}, expected [{want}]")
        if self.eos_token_id not in set(llm_eos_ids):
            raise ValueError(
                f"tokenizer eos_token_id={self.eos_token_id} not in llm eos_token_id={llm_eos_ids}"
            )
        if self.eos_token_id != tts_config.prompt_eos_token_id:
            raise ValueError(
                f"tokenizer eos_token_id={self.eos_token_id} != "
                f"prompt_eos_token_id={tts_config.prompt_eos_token_id}"
            )
        offenders = sorted(self.special_tokens.intersection(PARALINGUISTIC_TAGS))
        if offenders:
            raise ValueError(
                f"paralinguistic tags must remain ordinary tokens, found special: {offenders}"
            )
        return {k: int(v) for k, v in actual.items() if v is not None}


def normalize_target_language(target_language: str | None) -> str | None:
    if target_language is None:
        return None
    if not isinstance(target_language, str) or not target_language.strip():
        raise ValueError("target_language must be a non-empty string")
    key = target_language.strip().lower().replace("_", "-")
    language = TARGET_LANGUAGE_NAMES.get(key)
    if language is None:
        raise ValueError(f"unsupported target language: {target_language!r}")
    return language


def infer_language_from_text(text: str) -> str:
    """Any-Han rule matching ``ming_tiny/prompt_contract.py``."""
    lexical = _TTS_SPEAKER_LABEL_PATTERN.sub("", str(text))
    lexical = _TTS_INLINE_CONTROL_PATTERN.sub("", lexical)
    return "Chinese" if _CHINESE_TEXT_PATTERN.search(lexical) else "English"


def _target_language_line(
    target_text: str,
    tts_config: MingTTSProtocolConfig,
    *,
    target_language: str | None = None,
    include_target_language: bool | None = None,
) -> str:
    if include_target_language is True and not tts_config.enable_tts_target_language:
        raise ValueError(
            "include_target_language=True requires enable_tts_target_language=True in config"
        )
    if include_target_language is False or not tts_config.enable_tts_target_language:
        return ""
    explicit = normalize_target_language(target_language)
    if explicit is not None:
        return f"Target language: {explicit}.\n"
    if not tts_config.infer_tts_language_from_text:
        raise ValueError("infer_tts_language_from_text is disabled; specify target_language")
    return f"Target language: {infer_language_from_text(target_text)}.\n"


def build_tts_prompt_ids(
    tokenizer: MingTokenizer,
    target_text: str,
    tts_config: MingTTSProtocolConfig,
    *,
    instruction: str | None = None,
    prompt_text: str | None = None,
    prompt_latent_tokens: int = 0,
    speaker_slot: bool | None = None,
    assistant_instruction: bool = False,
    target_language: str | None = None,
    include_target_language: bool | None = None,
) -> tuple[list[int], int | None]:
    """Build the exact training-time single-speaker token sequence and RML slot index."""
    if instruction is not None:
        instruction = str(instruction).strip()
        if not instruction:
            raise ValueError("instruction must not be empty")
    if prompt_latent_tokens < 0:
        raise ValueError("prompt_latent_tokens must be non-negative")
    if (prompt_text is not None) != (prompt_latent_tokens > 0):
        raise ValueError("prompt_text and prompt_latent_tokens must be provided together")
    if prompt_text == "":
        raise ValueError("prompt_text must not be empty")

    rml_enabled = tts_config.with_rml if speaker_slot is None else bool(speaker_slot)
    is_base = tts_config.prompt_format == BASE_PROTOCOL

    ids: list[int] = []
    if not is_base:
        ids.extend(tokenizer.encode(THINKING_SYSTEM_PREFIX))
        ids.append(tokenizer.eos_token_id)

    desc_base = BASE_DESCRIPTION_PREFIX if is_base else THINKING_DESCRIPTION_PREFIX
    description_prefix = desc_base + _target_language_line(
        target_text,
        tts_config,
        target_language=target_language,
        include_target_language=include_target_language,
    )
    if instruction is not None and not assistant_instruction:
        user_prefix = description_prefix + instruction + "\n"
        if rml_enabled:
            user_prefix += "  speaker_1:"
    else:
        user_prefix = description_prefix + ("  speaker_1:" if rml_enabled else "")

    ids.extend(tokenizer.encode(user_prefix))
    speaker_position: int | None = None
    if rml_enabled:
        ids.append(tts_config.speaker_start_token_id)
        speaker_position = len(ids)
        ids.append(tts_config.audio_patch_token_id)
        ids.append(tts_config.speaker_end_token_id)

    text_prefix = (
        (BASE_TEXT_PREFIX if rml_enabled else BASE_TEXT_PREFIX_NO_RML)
        if is_base
        else (THINKING_TEXT_PREFIX if rml_enabled else THINKING_TEXT_PREFIX_NO_RML)
    )
    ids.extend(tokenizer.encode(text_prefix))
    if prompt_text is not None:
        ids.extend(tokenizer.encode(prompt_text))
    ids.extend(tokenizer.encode(target_text))
    if not is_base:
        ids.append(tokenizer.eos_token_id)

    ids.extend(
        tokenizer.encode(BASE_ASSISTANT_PREFIX if is_base else THINKING_ASSISTANT_PREFIX)
    )
    if instruction is not None and assistant_instruction:
        ids.extend(tokenizer.encode(instruction))
        ids.append(tokenizer.eos_token_id)
    ids.append(tts_config.audio_start_token_id)
    ids.extend([tts_config.audio_patch_token_id] * prompt_latent_tokens)
    return ids, speaker_position


def build_multispeaker_prompt_ids(
    tokenizer: MingTokenizer,
    target_text: str,
    tts_config: MingTTSProtocolConfig,
    *,
    speaker_count: int,
    prompt_text: str,
    prompt_latent_tokens: int,
    target_language: str | None = None,
    include_target_language: bool | None = None,
) -> tuple[list[int], list[int]]:
    """Build the multi-speaker Podcast continuation prompt and ordered RML slot indices."""
    if tts_config.prompt_format != BASE_PROTOCOL:
        raise ValueError(f"Podcast requires prompt_format={BASE_PROTOCOL!r}")
    if speaker_count < 2:
        raise ValueError("Podcast requires at least two speakers")
    if not target_text or not str(target_text).strip():
        raise ValueError("Podcast target_text must not be empty")
    if not prompt_text:
        raise ValueError("Podcast prompt_text must not be empty")
    if prompt_latent_tokens < 1:
        raise ValueError("Podcast prompt_latent_tokens must be positive")
    if not tts_config.with_rml:
        raise ValueError("Podcast requires a with_rml=True checkpoint")

    ids = tokenizer.encode(
        BASE_DESCRIPTION_PREFIX
        + _target_language_line(
            target_text,
            tts_config,
            target_language=target_language,
            include_target_language=include_target_language,
        )
    )
    speaker_positions: list[int] = []
    for index in range(1, speaker_count + 1):
        prefix = ("" if index == 1 else "\n") + f"  speaker_{index}:"
        ids.extend(tokenizer.encode(prefix))
        ids.append(tts_config.speaker_start_token_id)
        speaker_positions.append(len(ids))
        ids.append(tts_config.audio_patch_token_id)
        ids.append(tts_config.speaker_end_token_id)
    ids.extend(tokenizer.encode(BASE_TEXT_PREFIX))
    ids.extend(tokenizer.encode(prompt_text))
    ids.extend(tokenizer.encode(str(target_text)))
    ids.extend(tokenizer.encode(BASE_ASSISTANT_PREFIX))
    ids.append(tts_config.audio_start_token_id)
    ids.extend([tts_config.audio_patch_token_id] * prompt_latent_tokens)
    return ids, speaker_positions


def normalize_task(task: str) -> str:
    value = str(task or "").strip().lower().replace("-", "_")
    value = TASK_ALIASES.get(value, value)
    if value not in TASK_SPECS:
        raise ValueError(
            f"unsupported Ming task {task!r}; expected one of: {', '.join(sorted(TASK_SPECS))}"
        )
    return value


def resolve_generation_seed(task: str, seed: int | None = None) -> int:
    if seed is not None:
        return int(seed)
    return FORMAL_PODCAST_SEED if normalize_task(task) == "podcast" else FORMAL_SEED


def _required_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def build_control_instruction(
    *,
    dialect: str | None = None,
    emotion: str | None = None,
    style: str | None = None,
    speed: str | None = None,
    pitch: str | None = None,
    volume: str | None = None,
    ip: str | None = None,
) -> str:
    """Serialize structured-control JSON in the exact canonical field order."""
    if dialect is not None:
        dialect = DIALECT_ALIASES.get(dialect.strip().lower(), dialect.strip())
        if dialect not in DIALECT_VALUES:
            raise ValueError(f"dialect must be one of {sorted(DIALECT_VALUES)}")
    if emotion is not None:
        emotion = EMOTION_ALIASES.get(emotion.strip().lower(), emotion.strip())
        if emotion not in EMOTION_VALUES:
            raise ValueError(f"emotion must be one of {sorted(EMOTION_VALUES)}")
    if speed is not None and speed not in SPEED_VALUES:
        raise ValueError(f"speed must be one of {sorted(SPEED_VALUES)}")
    if pitch is not None and pitch not in PITCH_VALUES:
        raise ValueError(f"pitch must be one of {sorted(PITCH_VALUES)}")
    if volume is not None and volume not in VOLUME_VALUES:
        raise ValueError(f"volume must be one of {sorted(VOLUME_VALUES)}")
    if style is not None:
        style = _required_text(style, "style")
    if ip is not None:
        ip = _required_text(ip, "ip")

    item = {
        "序号": 1,
        "说话人": "speaker_1",
        "方言": dialect,
        "情感": emotion,
        "风格": style,
        "语速": speed,
        "基频": pitch,
        "音量": volume,
        "BGM": {name: None for name in BGM_FIELD_ORDER},
        "IP": ip,
    }
    assert tuple(item) == CONTROL_FIELD_ORDER
    return json.dumps({"audio_sequence": [item]}, ensure_ascii=False)


def build_podcast_prompt_transcript(prompt_texts: Sequence[str]) -> str:
    if isinstance(prompt_texts, (str, bytes)) or len(prompt_texts) < 2:
        raise ValueError("Podcast prompt_text must contain at least two transcripts")
    texts = tuple(_required_text(item, "prompt_text") for item in prompt_texts)
    return "".join(f" speaker_{index}:{text}\n" for index, text in enumerate(texts, start=1))


def canonicalize_podcast_script(text: str, speaker_count: int) -> str:
    seen: set[int] = set()
    turns: list[str] = []
    for line in _required_text(text, "text").splitlines():
        if not line.strip():
            continue
        match = _PODCAST_SPEAKER_RE.match(line)
        if match is None:
            raise ValueError("every Podcast line must start with speaker_N:")
        speaker_id = int(match.group(1))
        turn_text = line[match.end() :].strip()
        if not turn_text:
            raise ValueError("Podcast turns must not be empty")
        seen.add(speaker_id)
        turns.append(f" speaker_{speaker_id}:{turn_text}\n")
    expected = set(range(1, speaker_count + 1))
    if seen != expected:
        raise ValueError(
            f"Podcast speaker IDs must match 1..{speaker_count}; found {sorted(seen)}"
        )
    return "".join(turns)


def podcast_generation_frame_bounds(text: str) -> tuple[int, int]:
    """Derive 12.5 Hz frame bounds matching ``ming_tiny/task_protocol.py``."""
    min_frames = 0
    max_frames = 0
    for line in _required_text(text, "text").splitlines():
        if not line.strip():
            continue
        match = _PODCAST_SPEAKER_RE.match(line)
        if match is None:
            raise ValueError("every Podcast line must start with speaker_N:")
        turn_text = line[match.end() :].strip()
        if not turn_text:
            raise ValueError("Podcast turns must not be empty")
        if turn_text.isascii():
            units = len(turn_text.split())
            min_frames += units
            max_frames += units * 8
        else:
            units = len(turn_text)
            min_frames += units
            max_frames += units * 4
    max_frames = max(8, min(600, max_frames))
    min_frames = min(max_frames, max(8, min_frames))
    return min_frames, max_frames


def podcast_frame_bounds_to_decode_steps(
    minimum_frames: int, maximum_frames: int, flow_patch_size: int
) -> tuple[int, int]:
    if not 8 <= minimum_frames <= maximum_frames <= 600:
        raise ValueError("Podcast frame bounds must satisfy 8 <= min <= max <= 600")
    if flow_patch_size < 1:
        raise ValueError("flow_patch_size must be positive")
    min_steps = minimum_frames // flow_patch_size
    max_steps = maximum_frames // flow_patch_size
    if max_steps < 1 or min_steps > max_steps:
        raise ValueError("Podcast frame bounds cannot be represented by flow_patch_size")
    return min_steps, max_steps


@dataclass(frozen=True)
class ResolvedTaskRequest:
    task: str
    text: str
    instruction: str | None
    prompt_audio: Any
    prompt_text: str | None
    target_language: str | None
    include_target_language: bool
    conditioning: str
    assistant_instruction: bool = True


def resolve_task_request(
    task: str,
    *,
    text: str,
    prompt_audio: Any = None,
    prompt_text: str | Sequence[str] | None = None,
    target_language: str | None = None,
    instruction: str | None = None,
    dialect: str | None = None,
    emotion: str | None = None,
    style: str | None = None,
    speed: str | None = None,
    pitch: str | None = None,
    volume: str | None = None,
    ip: str | None = None,
) -> ResolvedTaskRequest:
    """Validate and resolve a public multi-task TTS request into engine parameters."""
    canonical_task = normalize_task(task)
    spec = TASK_SPECS[canonical_task]
    _required_text(text, "text")
    target_text = text

    controls = {
        "dialect": dialect,
        "emotion": emotion,
        "style": style,
        "speed": speed,
        "pitch": pitch,
        "volume": volume,
        "ip": ip,
    }
    resolved_instruction: str | None
    if spec.instruction_kind == "none":
        if instruction is not None or any(v is not None for v in controls.values()):
            raise ValueError(f"task {canonical_task} does not accept instructions or controls")
        resolved_instruction = None
    elif spec.instruction_kind == "freeform":
        if any(v is not None for v in controls.values()):
            raise ValueError("freeform accepts instruction, not structured controls")
        inst = _required_text(instruction, "instruction")
        resolved_instruction = (
            inst
            if inst.startswith("Speaking instruction:")
            else f"Speaking instruction: Speak in this style: {inst}"
        )
    else:
        if instruction is not None:
            raise ValueError(
                f"task {canonical_task} builds canonical structured JSON; do not pass raw instruction"
            )
        if spec.instruction_kind == "basic":
            if speed is None or pitch is None or volume is None:
                raise ValueError("basic task requires speed, pitch, and volume")
            allowed = {"speed", "pitch", "volume"}
        else:
            required = spec.instruction_kind
            if controls[required] is None:
                raise ValueError(f"task {canonical_task} requires {required}")
            allowed = {required}
        unexpected = [k for k, v in controls.items() if v is not None and k not in allowed]
        if unexpected:
            raise ValueError(f"task {canonical_task} received unrelated controls: {unexpected}")
        serialized = build_control_instruction(**controls)
        if canonical_task == "emotion":
            payload = json.loads(serialized)
            item = payload["audio_sequence"][0]
            payload["audio_sequence"][0] = {k: item[k] for k in EMOTION_CONTROL_FIELD_ORDER}
            serialized = json.dumps(payload, ensure_ascii=False)
        resolved_instruction = serialized

    conditioning = spec.conditioning
    resolved_audio: Any
    resolved_prompt_text: str | None
    if spec.reference_count == "optional_one":
        if prompt_text is not None:
            raise ValueError(f"task {canonical_task} does not use prompt_text")
        if isinstance(prompt_audio, (list, tuple)):
            raise ValueError(f"task {canonical_task} expects at most one reference audio, not a sequence")
        resolved_audio = prompt_audio
        resolved_prompt_text = None
        if resolved_audio is not None:
            conditioning = "speaker_only"
    elif spec.reference_count == "none":
        if prompt_audio is not None or prompt_text is not None:
            raise ValueError(f"task {canonical_task} does not accept reference audio")
        resolved_audio = None
        resolved_prompt_text = None
    elif spec.reference_count == "one":
        if prompt_audio is None:
            raise ValueError(f"task {canonical_task} requires reference_audio")
        if isinstance(prompt_audio, (list, tuple)):
            raise ValueError(f"task {canonical_task} expects one reference audio, not a sequence")
        resolved_audio = prompt_audio
        if spec.prompt_text_mode == "one":
            if isinstance(prompt_text, (list, tuple)):
                raise ValueError("prompt_text expects one transcript")
            resolved_prompt_text = _required_text(prompt_text, "reference_text")
        else:
            if prompt_text is not None:
                raise ValueError(f"task {canonical_task} does not use reference_text")
            resolved_prompt_text = None
    else:
        if isinstance(prompt_audio, (str, bytes, Path)) or not isinstance(prompt_audio, Sequence):
            raise ValueError("Podcast requires an ordered list of at least two reference audios")
        if len(prompt_audio) < 2:
            raise ValueError("Podcast requires at least two reference audios")
        if isinstance(prompt_text, (str, bytes)) or not isinstance(prompt_text, Sequence):
            raise ValueError("Podcast requires an ordered list of reference transcripts")
        if len(prompt_audio) != len(prompt_text):
            raise ValueError("Podcast requires one reference_text per reference_audio")
        resolved_audio = tuple(prompt_audio)
        resolved_prompt_text = build_podcast_prompt_transcript(prompt_text)
        target_text = canonicalize_podcast_script(target_text, len(resolved_audio))

    language = normalize_target_language(target_language)
    if canonical_task == "podcast" and language is not None:
        raise ValueError("Podcast infers target language from its dialogue text")
    if spec.include_target_language:
        if spec.allowed_languages is not None and language is None:
            raise ValueError(
                f"task {canonical_task} requires language / target_language "
                f"(expected one of {sorted(spec.allowed_languages)})"
            )
        if spec.allowed_languages and language not in spec.allowed_languages:
            raise ValueError(
                f"task {canonical_task} does not support target_language={language!r}; "
                f"expected one of {sorted(spec.allowed_languages)}"
            )
    elif language is not None:
        raise ValueError(f"task {canonical_task} must not add a Target language line")

    return ResolvedTaskRequest(
        task=canonical_task,
        text=target_text,
        instruction=resolved_instruction,
        prompt_audio=resolved_audio,
        prompt_text=resolved_prompt_text,
        target_language=language,
        include_target_language=spec.include_target_language,
        conditioning=conditioning,
    )


def preprosess_text(text: str) -> str:
    """Strip Markdown wrappers while preserving literal paralinguistic tags."""
    text = re.sub(r"```[^\n`]*\n(.*?)```", r"\1", text, flags=re.S)
    text = re.sub(r"``(.+?)``", r"\1", text)
    text = re.sub(r"`(.+?)`", r"\1", text).replace("`", "")
    pieces: list[str] = []
    offset = 0
    for match in re.finditer(r"!?\[([^]\n]*)\]\(", text):
        if match.start() < offset:
            continue
        depth = 1
        end = match.end()
        while end < len(text) and depth and text[end] != "\n":
            if text[end] == "\\":
                end += 2
                continue
            depth += (text[end] == "(") - (text[end] == ")")
            end += 1
        if depth:
            continue
        pieces.append(text[offset : match.start()])
        pieces.append(
            text[match.start() : end]
            if f"[{match[1]}]" in PARALINGUISTIC_TAGS
            else match[1]
        )
        offset = end
    text = "".join(pieces) + text[offset:]
    text = re.sub(r"(?m)^\s{0,3}#{1,6}[ \t]+", "", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.S)
    return text


def add_period(text: str) -> str:
    stripped = text.rstrip()
    if not stripped:
        return "."
    last_char = stripped[-1]
    if last_char in _WEAK_TAIL_PUNCT:
        has_chinese = bool(re.search(r"[\u4e00-\u9fff]", stripped))
        return stripped[:-1] + ("。" if has_chinese else ".")
    if not last_char.isalnum():
        return stripped
    is_chinese = ("\u4e00" <= last_char <= "\u9fff") or ("\u3400" <= last_char <= "\u4dbf")
    return stripped + ("。" if is_chinese else ".")


def _preserve_multilingual_text(language: str | None) -> bool:
    if language is None or not str(language).strip():
        return False
    lang = str(language).strip().lower().replace("_", "-")
    return lang not in {"zh", "zh-cn", "chinese", "en", "english"}


def prepare_text(text: str, *, task: str, language: str | None) -> str:
    """Pure-Python text preparation matching upstream (without pynini/inflect TN)."""
    cleaned = preprosess_text(text).strip()
    preserve = _preserve_multilingual_text(language) or str(task).strip().upper() == "DIALECT"
    if not preserve:
        cleaned = add_period(cleaned)
    if not any(ch.isalnum() for ch in cleaned):
        raise ValueError("text produced no synthesizable content after preparation")
    return cleaned


def get_semantic_length(text: str) -> int:
    text = unicodedata.normalize("NFC", text)
    cjk = len(
        re.findall(
            r"[\u4e00-\u9fff\u3041-\u3096\u309d-\u309f\u30a1-\u30fa\u30fc-\u30ff\uac00-\ud7a3]",
            text,
        )
    )
    latin_letters = r"A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u1e00-\u1eff"
    latin = len(re.findall(rf"[{latin_letters}]+(?:['’][{latin_letters}]+)*", text))
    return cjk + latin


def _has_valid_content(text: str) -> bool:
    ignored = string.punctuation + string.whitespace
    return any(ch not in ignored for ch in text)


_LATIN_START = re.compile(
    r"^[\"'“‘(\[]*[0-9A-Za-zÀ-ÖØ-öø-ɏḀ-ỿ]"
)


def _join(left: str, right: str) -> str:
    """Join two pieces of text, keeping the space Latin words need after punctuation.

    A word, a quote, or an inline tag such as ``[Sigh]`` after Latin text takes a space;
    text after CJK punctuation or characters never does.
    """
    latin_left = bool(left) and not left[-1].isspace() and ord(left[-1]) < 0x2E80
    sep = " " if latin_left and _LATIN_START.match(right) else ""
    return left + sep + right


def _absorb_short_fragments(fragments: list[str], min_length: int) -> list[str]:
    """Merge every fragment shorter than ``min_length`` units into a neighbor.

    A short piece joins the next one when it leads into it ("Cornered," + clause), or the
    previous one when it closes a sentence or ends the text. Each piece decodes for at
    least 13 frames (1.04 s), so a one- or two-word piece would be stretched.
    """
    out = list(fragments)
    idx = 0
    while len(out) > 1 and idx < len(out):
        if get_semantic_length(out[idx]) >= min_length:
            idx += 1
            continue
        closes = out[idx].rstrip().endswith(("。", "！", "？", ".", "!", "?"))
        if idx + 1 < len(out) and not (closes and idx > 0):
            out[idx : idx + 2] = [_join(out[idx], out[idx + 1])]
        else:
            out[idx - 1 : idx + 1] = [_join(out[idx - 1], out[idx])]
            idx -= 1
    return out


def _append_fragment(
    fragments: list[str], new_text: str, max_len: int, min_tail_length: int
) -> list[str]:
    new_text = new_text.lstrip("，,:;" + string.whitespace)
    if not _has_valid_content(new_text):
        return fragments
    if not fragments:
        fragments.append(new_text)
        return fragments
    last = fragments[-1]
    last_len = get_semantic_length(last)
    new_len = get_semantic_length(new_text)
    if last_len + new_len <= max_len:
        if last.endswith(("。", "！", "？")) and new_len < min_tail_length:
            fragments.append(new_text)
        else:
            fragments[-1] = _join(last, new_text)
    else:
        fragments.append(new_text)
    return fragments


def _split_long_fragment(text_fragment: str, max_len: int) -> list[str]:
    if get_semantic_length(text_fragment) <= max_len:
        return [text_fragment]
    clause_pattern = r"([，、；。！？,;.!?]|\s+[-•·])"
    parts = re.split(clause_pattern, text_fragment)
    merged: list[str] = []
    for part in parts:
        if not part:
            continue
        if merged and re.fullmatch(clause_pattern, part):
            merged[-1] += part
        else:
            merged.append(part)
    fragments: list[str] = []
    current = ""
    for clause in merged:
        c_len = get_semantic_length(clause)
        if c_len > max_len:
            if current:
                fragments.append(current)
                current = ""
            fragments.append(clause)
            continue
        if get_semantic_length(current) + c_len <= max_len:
            current += clause
        else:
            if current:
                fragments.append(current)
            current = clause
    if current:
        fragments.append(current)
    return fragments


def split_text(text: str, max_length: int = 24, *, min_tail_length: int = 5) -> list[str]:
    """Group whole clauses at punctuation with target semantic length ``max_length``.

    Ports upstream ``cut_text_by_semantic_length`` with two fixes: clauses merged across
    a comma keep the space between Latin words (upstream writes "month,fifty"), and no
    fragment is shorter than ``min_tail_length`` units (upstream can emit "Cornered,").
    """
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    if not _has_valid_content(text):
        raise ValueError(f"text produced no synthesizable fragments: {text!r}")

    punct = ".,;!?，。！？"
    available = (chr(i) for i in range(0xE000, 0xF900) if chr(i) not in text)
    shields = {ch: next(available) for ch in punct}
    shield_table = str.maketrans(shields)
    restore_table = str.maketrans({v: k for k, v in shields.items()})
    structures = re.compile(
        r"(?i:https?://|www\.)[^\s，。！？]+|"
        r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|"
        r"\d+(?:[.,]\d+)+|(?:[A-Za-z]\.){2,}|"
        r"(?i:(?<![A-Za-z])(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc)\.)"
    )

    def _shield(match: re.Match[str]) -> str:
        token = match[0]
        tail = ""
        if token.lower().startswith(("http://", "https://", "www.")):
            while token and token[-1] in ".,;!?":
                tail = token[-1] + tail
                token = token[:-1]
        return token.translate(shield_table) + tail

    processed = structures.sub(_shield, text)
    if get_semantic_length(processed) <= max_length:
        return [text]

    sentences: list[str] = []
    buf = ""
    for ch in processed:
        buf += ch
        if ch in "。！？.!?":
            s = buf.strip()
            if s:
                sentences.append(s)
            buf = ""
    if buf.strip():
        sentences.append(buf.strip())

    result: list[str] = []
    for sentence in sentences:
        clauses: list[str] = []
        cbuf = ""
        for ch in sentence:
            cbuf += ch
            if ch in "，,;；":
                c = cbuf.strip()
                if c and _has_valid_content(c):
                    clauses.append(c)
                elif c and clauses:
                    clauses[-1] += c
                cbuf = ""
        if cbuf:
            c = cbuf.strip()
            if c and _has_valid_content(c):
                clauses.append(c)
            elif c and clauses:
                clauses[-1] += c

        idx = 0
        while idx < len(clauses):
            clause = clauses[idx]
            c_len = get_semantic_length(clause)
            if c_len < min_tail_length and idx + 1 < len(clauses):
                combined = _join(clause, clauses[idx + 1])
                if get_semantic_length(combined) <= max_length:
                    result = _append_fragment(result, combined, max_length, min_tail_length)
                    idx += 2
                    continue
            if c_len > max_length:
                for sub in _split_long_fragment(clause, max_length):
                    result = _append_fragment(result, sub, max_length, min_tail_length)
            else:
                result = _append_fragment(result, clause, max_length, min_tail_length)
            idx += 1

    fragments = [frag.translate(restore_table) for frag in result if frag.strip()]
    fragments = _absorb_short_fragments(fragments, min(min_tail_length, max_length))
    if not fragments or not any(ch.isalnum() for part in fragments for ch in part):
        raise ValueError(f"text produced no synthesizable fragments: {text!r}")
    return fragments


def trim_trailing_silence(
    waveform: np.ndarray,
    sample_rate: int,
    *,
    threshold: float = SILENCE_THRESHOLD,
    tail_seconds: float = SILENCE_TAIL_SECONDS,
) -> np.ndarray:
    """Trim trailing silence beyond ``tail_seconds`` matching ``frontend/audio_processing.py``."""
    arr = np.asarray(waveform, dtype=np.float32)
    if arr.size == 0:
        return arr
    frame = int(sample_rate * SILENCE_FRAME_SECONDS)
    tail = int(sample_rate * tail_seconds)
    length = arr.shape[-1]
    if frame <= 0 or length < frame:
        return arr[..., :tail]

    num_frames = (length - frame) // frame + 1
    trimmed = arr[..., : num_frames * frame]
    framed = trimmed.reshape(*trimmed.shape[:-1], num_frames, frame)
    scores = np.abs(framed).mean(axis=-1)
    if scores.ndim > 1:
        scores = scores.mean(axis=tuple(range(scores.ndim - 1)))

    idx = int(scores.shape[0]) - 1
    while idx >= 0 and scores[idx] <= threshold:
        idx -= 1
    if idx < 0:
        return trimmed[..., :tail]
    return trimmed[..., : idx * frame + frame + tail]


__all__ = [
    "BGM_FIELD_ORDER",
    "CONTROL_FIELD_ORDER",
    "DIALECT_ALIASES",
    "DIALECT_VALUES",
    "EMOTION_ALIASES",
    "EMOTION_CONTROL_FIELD_ORDER",
    "EMOTION_VALUES",
    "FORMAL_CFG",
    "FORMAL_FLOW_STEPS",
    "FORMAL_PODCAST_SEED",
    "FORMAL_SEED",
    "FORMAL_SIGMA",
    "FORMAL_TEMPERATURE",
    "MingTokenizer",
    "OLD_SHIFT_DECODE_ALIGNMENT",
    "PARALINGUISTIC_TAGS",
    "PITCH_VALUES",
    "ResolvedTaskRequest",
    "SPEED_VALUES",
    "TASK_ALIASES",
    "TASK_SPECS",
    "TaskSpec",
    "UNSHIFTED_DECODE_ALIGNMENT",
    "VOLUME_VALUES",
    "add_period",
    "build_control_instruction",
    "build_multispeaker_prompt_ids",
    "build_podcast_prompt_transcript",
    "build_tts_prompt_ids",
    "canonicalize_podcast_script",
    "get_semantic_length",
    "infer_language_from_text",
    "normalize_target_language",
    "normalize_task",
    "podcast_frame_bounds_to_decode_steps",
    "podcast_generation_frame_bounds",
    "prepare_text",
    "preprosess_text",
    "resolve_generation_seed",
    "resolve_task_request",
    "split_text",
    "trim_trailing_silence",
]
