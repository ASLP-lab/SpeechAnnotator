"""Qwen3-Omni output field groups (shared, no vLLM imports)."""

OUTPUT_FIELDS = [
    "language",
    "text_and_paralanguage",
    "background_sound",
    "environment",
    "gender",
    "age",
    "pitch",
    "speed",
    "emotion",
    "accent",
    "tone",
    "rhythm",
    "texture",
    "pronunciation",
    "paralinguistic",
]

PRIOR_FIELDS = ["gender", "age", "pitch", "speed"]
LANGUAGE_FIELDS = ["language"]
TEXT_FIELDS = ["text_and_paralanguage"]
FOLLOWUP_FIELDS = [
    field
    for field in OUTPUT_FIELDS
    if field not in PRIOR_FIELDS + LANGUAGE_FIELDS + TEXT_FIELDS
]
