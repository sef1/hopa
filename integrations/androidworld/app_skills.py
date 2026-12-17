"""Per-app SKILL.md catalog loader and runtime resolver for AndroidWorld.

Pure-stdlib YAML-frontmatter + Markdown parser (zero external YAML dependencies)
providing concise per-app operational cards for MAI-UI-2B and routing flags
(`vlm_first`, `multi_item`, `suppress_early_commit`) for the hybrid agent.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

MAX_CARD_CHARS = 440

_ENABLED_VALUES = frozenset({"1", "true", "yes", "on"})
_DISABLED_VALUES = frozenset({"0", "false", "no", "off"})
_IGNORED_PKG_TOKENS = ("launcher", "nexuslauncher", "inputmethod", "gboard")
_DEFAULT_SKILLS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills")
_DEFAULT_SKILLS_CACHE: Optional[List["AppSkill"]] = None


@dataclass
class AppSkill:
    """Loaded metadata and compact VLM guidance card for one Android app."""

    name: str
    packages: Tuple[str, ...] = ()
    app_names: Tuple[str, ...] = ()
    keywords: Tuple[str, ...] = ()
    vlm_first: bool = False
    vlm_first_intents: Tuple[str, ...] = ()
    multi_item: bool = False
    suppress_early_commit: bool = False
    platform: str = "android"
    card_text: str = ""
    path: str = ""


def _flag_state(value: Optional[str]) -> str:
    """Classify an env-flag value into 'enabled', 'disabled', or 'unset'.

    ``None`` and empty/whitespace-only values are treated as unset (neutral). A
    value in ``_ENABLED_VALUES`` enables; a value in ``_DISABLED_VALUES``
    disables; any other non-empty value is treated conservatively as disabling.
    """
    if value is None:
        return "unset"
    norm = value.strip().lower()
    if not norm:
        return "unset"
    if norm in _ENABLED_VALUES:
        return "enabled"
    if norm in _DISABLED_VALUES:
        return "disabled"
    return "disabled"


def is_enabled() -> bool:
    """Return True only when a non-generic flag is explicitly enabled.

    ``HOPA_NON_GENERIC`` is the primary flag and ``HOPA_APP_SKILLS`` is a
    backward-compatible alias. The default (both flags unset) is OFF. An
    enabling value on either flag enables the feature, but an explicit disabling
    value on either flag wins and disables it.
    """
    non_generic = _flag_state(os.environ.get("HOPA_NON_GENERIC"))
    app_skills = _flag_state(os.environ.get("HOPA_APP_SKILLS"))
    if non_generic == "disabled" or app_skills == "disabled":
        return False
    return non_generic == "enabled" or app_skills == "enabled"


def clear_cache() -> None:
    """Clear the cached default skills list (primarily for tests)."""
    global _DEFAULT_SKILLS_CACHE
    _DEFAULT_SKILLS_CACHE = None


def _strip_inline_comment(value: str) -> str:
    """Strip unquoted `# comment` suffix from a YAML value string."""
    in_quote: Optional[str] = None
    for idx, ch in enumerate(value):
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
        elif ch == "#" and in_quote is None:
            if idx == 0 or value[idx - 1].isspace():
                return value[:idx]
    return value


def _parse_scalar(raw: str) -> Any:
    """Parse a YAML scalar string into bool or unquoted str."""
    text = raw.strip()
    if len(text) >= 2 and (
        (text[0] == '"' and text[-1] == '"') or (text[0] == "'" and text[-1] == "'")
    ):
        return text[1:-1]
    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    return text


def _parse_inline_list(raw: str) -> List[str]:
    """Parse a bracketed YAML inline list `[a, b, "c"]` into strings."""
    inner = raw.strip()[1:-1].strip()
    if not inner:
        return []
    items: List[str] = []
    buf: List[str] = []
    in_quote: Optional[str] = None
    for ch in inner:
        if ch in ('"', "'"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            buf.append(ch)
        elif ch == "," and in_quote is None:
            item = _parse_scalar("".join(buf))
            if str(item).strip():
                items.append(str(item).strip())
            buf = []
        else:
            buf.append(ch)
    tail = _parse_scalar("".join(buf))
    if str(tail).strip():
        items.append(str(tail).strip())
    return items


def _parse_frontmatter(content: str) -> Tuple[Dict[str, Any], str]:
    """Split YAML frontmatter and Markdown body from a SKILL.md document."""
    text = content.lstrip("\ufeff")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text

    end_idx: Optional[int] = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}, text

    meta: Dict[str, Any] = {}
    current_list_key: Optional[str] = None
    for raw_line in lines[1:end_idx]:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if current_list_key is not None and stripped.startswith("-"):
            item_raw = _strip_inline_comment(stripped[1:].strip()).strip()
            if item_raw:
                meta[current_list_key].append(str(_parse_scalar(item_raw)))
            continue
        if ":" not in raw_line:
            current_list_key = None
            continue
        key, rest = raw_line.split(":", 1)
        key = key.strip()
        rest = _strip_inline_comment(rest).strip()
        if not rest:
            meta[key] = []
            current_list_key = key
        elif rest.startswith("[") and rest.endswith("]"):
            meta[key] = _parse_inline_list(rest)
            current_list_key = None
        else:
            meta[key] = _parse_scalar(rest)
            current_list_key = None

    body = "\n".join(lines[end_idx + 1 :])
    return meta, body


def _truncate_card(text: str, limit: int = MAX_CARD_CHARS) -> str:
    """Normalize whitespace and cleanly enforce MAX_CARD_CHARS on card text."""
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    if limit < 4:
        return normalized[:limit]
    clipped = normalized[: limit - 3].rstrip()
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0].rstrip()
    return f"{clipped}..."


def extract_card_section(body: str) -> str:
    """Extract and normalize the `## Card` section from a SKILL.md Markdown body."""
    lines = body.splitlines()
    in_card = False
    collected: List[str] = []
    for line in lines:
        s = line.strip()
        if re.match(r"^##\s+card\s*$", s, flags=re.IGNORECASE):
            in_card = True
            continue
        if in_card:
            if re.match(r"^#{1,6}\s+\S", s):
                break
            if s:
                collected.append(s)
    return _truncate_card(" ".join(collected), MAX_CARD_CHARS)


def _as_tuple(val: Any) -> Tuple[str, ...]:
    if isinstance(val, (list, tuple)):
        return tuple(str(x).strip() for x in val if str(x).strip())
    if isinstance(val, str) and val.strip():
        return (val.strip(),)
    return ()


def _as_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    return default


def parse_skill_file(skill_md_path: str, fallback_name: str = "") -> AppSkill:
    """Parse one SKILL.md file into an AppSkill dataclass."""
    with open(skill_md_path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    meta, body = _parse_frontmatter(raw)
    name = str(meta.get("name") or fallback_name).strip()
    card_text = extract_card_section(body)
    return AppSkill(
        name=name,
        packages=_as_tuple(meta.get("packages")),
        app_names=_as_tuple(meta.get("app_names")),
        keywords=_as_tuple(meta.get("keywords")),
        vlm_first=_as_bool(meta.get("vlm_first"), False),
        vlm_first_intents=tuple(x.lower() for x in _as_tuple(meta.get("vlm_first_intents"))),
        multi_item=_as_bool(meta.get("multi_item"), False),
        suppress_early_commit=_as_bool(meta.get("suppress_early_commit"), False),
        platform=str(meta.get("platform") or "android").strip(),
        card_text=card_text,
        path=os.path.abspath(skill_md_path),
    )


def load_skills(skills_dir: Optional[str] = None) -> List[AppSkill]:
    """Load all SKILL.md entries from skills_dir (cached when using default dir)."""
    global _DEFAULT_SKILLS_CACHE
    if not is_enabled():
        return []

    use_default = skills_dir is None
    if use_default and _DEFAULT_SKILLS_CACHE is not None:
        return list(_DEFAULT_SKILLS_CACHE)

    target_dir = _DEFAULT_SKILLS_DIR if use_default else skills_dir
    if not target_dir or not os.path.isdir(target_dir):
        return []

    loaded: List[AppSkill] = []
    for entry in sorted(os.listdir(target_dir)):
        subdir = os.path.join(target_dir, entry)
        if not os.path.isdir(subdir):
            continue
        skill_path = os.path.join(subdir, "SKILL.md")
        if os.path.isfile(skill_path):
            loaded.append(parse_skill_file(skill_path, fallback_name=entry))

    if use_default:
        _DEFAULT_SKILLS_CACHE = list(loaded)
    return loaded


def _normalize_package(foreground_pkg: str) -> str:
    pkg = (foreground_pkg or "").strip()
    if "/" in pkg:
        pkg = pkg.split("/", 1)[0].strip()
    return pkg.lower()


def _is_ignored_foreground(pkg: str, goal: str) -> bool:
    if not pkg:
        return True
    if any(tok in pkg for tok in _IGNORED_PKG_TOKENS):
        return True
    if "chrome" in pkg and "clipboard" in (goal or "").lower():
        return True
    return False


def _word_match_span(text_lower: str, phrase: str) -> Optional[Tuple[int, int]]:
    p = phrase.strip().lower()
    if not p:
        return None
    m = re.search(r"(?<![a-z0-9_])" + re.escape(p) + r"(?![a-z0-9_])", text_lower)
    return (len(p), -m.start()) if m else None


def resolve_skill(
    goal: str = "",
    foreground_pkg: str = "",
    app_hint: Optional[str] = None,
) -> Optional[AppSkill]:
    """Resolve the active AppSkill by foreground package, app_hint, or goal text."""
    if not is_enabled():
        return None
    skills = load_skills()
    if not skills:
        return None

    # Priority 1: foreground package (ignoring launchers, IMEs, and Chrome on clipboard goals)
    pkg = _normalize_package(foreground_pkg)
    if not _is_ignored_foreground(pkg, goal):
        for skill in skills:
            if any(pkg == p.lower() for p in skill.packages):
                return skill

    # Priority 2: explicit app_hint
    hint = (app_hint or "").strip().lower()
    if hint:
        for skill in skills:
            if hint == skill.name.lower() or hint == skill.name.lower().replace("_", " "):
                return skill
            if any(hint == a.lower() for a in skill.app_names):
                return skill
        best_hint_rank: Optional[Tuple[int, int]] = None
        best_hint_skill: Optional[AppSkill] = None
        for skill in skills:
            for a in skill.app_names:
                rank = _word_match_span(hint, a)
                if rank is not None and (best_hint_rank is None or rank > best_hint_rank):
                    best_hint_rank = rank
                    best_hint_skill = skill
        if best_hint_skill is not None:
            return best_hint_skill

    # Priority 3: goal matching (longest phrase wins, app_names break length ties)
    goal_lower = (goal or "").strip().lower()
    if not goal_lower:
        return None

    best_rank: Optional[Tuple[int, int, int]] = None
    best_skill: Optional[AppSkill] = None
    for skill in skills:
        for a in skill.app_names:
            span = _word_match_span(goal_lower, a)
            if span is not None:
                rank = (1, span[0], span[1])
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best_skill = skill
        for kw in skill.keywords:
            span = _word_match_span(goal_lower, kw)
            if span is not None:
                rank = (0, span[0], span[1])
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best_skill = skill
    return best_skill


def format_skill_card(skill: Optional[AppSkill]) -> str:
    """Format an AppSkill card for injection into the VLM user context."""
    if skill and skill.card_text:
        return f"App guide ({skill.name}): {skill.card_text}"
    return ""
