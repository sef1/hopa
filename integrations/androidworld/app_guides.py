"""Benchmark app-guide loader and foreground resolver.

Guides are short, verified markdown notes for one Android package. Metadata must be a
leading HTML comment `<!-- verified: <device>, <YYYY-MM-DD> -->`; anything unverified,
pending or malformed is ignored so an unverified guide never reaches the prompt.
"""
import re
from datetime import date
from functools import lru_cache
from pathlib import Path

import goal_rules
import skill_v1

MAX_GUIDE_TOKENS = 120
GUIDE_DIR = Path(__file__).with_name("app_guides")

TRANSIENT_PACKAGES = frozenset({
    "com.android.systemui",
    "com.google.android.apps.nexuslauncher",
    "com.android.launcher3",
    "com.android.launcher",
    "com.google.android.permissioncontroller",
    "com.android.permissioncontroller",
})

_PACKAGE_RE = re.compile(r"[A-Za-z0-9_.]+")
_META_RE = re.compile(
    r"^<!--\s*verified\s*:\s*([^,\n]+?)\s*,\s*(\d{4}-\d{2}-\d{2})\s*-->",
    re.IGNORECASE,
)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def package_from_activity(activity: str) -> str:
    if not activity:
        return ""
    return activity.split("/", 1)[0].strip()


@lru_cache(maxsize=1)
def _load_pattern_packages() -> dict:
    from android_world.env import adb_utils
    table = adb_utils._PATTERN_TO_ACTIVITY
    packages = {}
    for patterns, activity in table.items():
        pkg = package_from_activity(activity)
        if not pkg:
            continue
        for name in str(patterns).split("|"):
            key = name.strip().lower()
            if key:
                packages.setdefault(key, pkg)
    return packages


def _pattern_packages() -> dict:
    try:
        return _load_pattern_packages()
    except Exception:
        return {}


_pattern_packages.cache_clear = _load_pattern_packages.cache_clear


def package_for_app_name(app_name: str) -> str:
    if not app_name:
        return ""
    return _pattern_packages().get(str(app_name).strip().lower(), "")


def _valid_metadata(raw: str) -> bool:
    body = raw.lstrip("\ufeff \t\r\n")
    m = _META_RE.match(body)
    if not m:
        return False
    device = m.group(1).strip()
    if not device or device.lower() == "pending":
        return False
    try:
        date.fromisoformat(m.group(2))
    except ValueError:
        return False
    return True


def _trim_to_budget(text: str) -> str:
    text = text.strip()
    lines = text.splitlines()
    while lines and estimate_tokens("\n".join(lines).strip()) > MAX_GUIDE_TOKENS:
        lines.pop()
        while lines and not lines[-1].strip():
            lines.pop()
    trimmed = "\n".join(lines).strip()
    if not any(line.lstrip().startswith("- ") for line in trimmed.splitlines()):
        return ""
    return trimmed


@lru_cache(maxsize=512)
def _load_guide_cached(package: str, directory: str) -> str:
    if not package or not _PACKAGE_RE.fullmatch(package) or ".." in package:
        return ""
    path = Path(directory) / f"{package}.md"
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return ""
    if not _valid_metadata(raw):
        return ""
    text = _COMMENT_RE.sub("", raw)
    return _trim_to_budget(text)


def load_guide(package: str, guides_dir: str | None = None) -> str:
    directory = Path(guides_dir) if guides_dir is not None else GUIDE_DIR
    return _load_guide_cached(package, str(directory))


def guide_for_foreground(
    foreground: str,
    goal: str,
    last_guide: str = "",
    last_package: str = "",
) -> tuple[str, str]:
    pkg = package_from_activity(foreground)
    if not pkg or pkg in TRANSIENT_PACKAGES:
        if last_guide:
            return last_guide, last_package
        app_name = goal_rules.app_for_goal(goal) or skill_v1.app_hint(goal)
        goal_pkg = package_for_app_name(app_name) if app_name else ""
        return (load_guide(goal_pkg) if goal_pkg else ""), goal_pkg
    return load_guide(pkg), pkg
