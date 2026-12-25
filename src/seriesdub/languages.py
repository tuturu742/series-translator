"""Language codes. The project uses two-letter codes; Matroska wants three-letter ones."""

_THREE = {"en": "eng", "ru": "rus", "sv": "swe"}
_ALIASES = {
    "en": "en", "eng": "en", "english": "en",
    "ru": "ru", "rus": "ru", "russian": "ru",
    "sv": "sv", "swe": "sv", "swedish": "sv", "svenska": "sv",
}  # fmt: skip
NAMES = {"en": "English", "ru": "Русский", "sv": "Svenska"}


def normalize(tag: str | None) -> str | None:
    """Two-letter code for known languages, other tags unchanged, None when undetermined."""
    if not tag:
        return None
    tag = tag.strip().lower()
    if tag in {"", "und", "unk", "mis", "zxx"}:
        return None
    return _ALIASES.get(tag) or _ALIASES.get(tag.split("-")[0].split("_")[0]) or tag


def known(token: str) -> str | None:
    """Two-letter code when `token` names a supported language exactly, else None."""
    return _ALIASES.get(token.lower())


def matroska(code: str | None) -> str:
    return _THREE.get(code, code) if code else "und"


def display(code: str | None) -> str:
    return NAMES.get(code, code) if code else "Unknown"
