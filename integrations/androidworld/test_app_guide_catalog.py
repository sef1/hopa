"""Offline tests for the benchmark app-guide catalog."""
import os
import re
import sys
from datetime import date

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app_guides as ag

PACKAGES = [
    "com.android.camera2",
    "com.google.android.deskclock",
    "com.google.android.contacts",
    "com.google.android.documentsui",
    "com.android.settings",
    "com.android.chrome",
    "net.gsantner.markor",
    "com.arduia.expense",
    "com.flauschcode.broccoli",
    "com.simplemobiletools.calendar.pro",
    "com.simplemobiletools.smsmessenger",
    "com.simplemobiletools.draw.pro",
    "com.simplemobiletools.gallery.pro",
    "org.tasks",
    "code.name.monkey.retromusic",
    "net.osmand",
    "org.videolan.vlc",
    "de.dennisguse.opentracks",
    "com.dimowner.audiorecorder",
    "net.cozic.joplin",
]

FORBIDDEN = ("checker", "task.html", "success!", "benchmark", "gold label", "harness")
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
PENDING_RE = re.compile(r"^<!--\s*verified\s*:\s*pending\s*-->", re.IGNORECASE)
VERIFIED_RE = re.compile(
    r"^<!--\s*verified\s*:\s*([^,\n]+?)\s*,\s*(\d{4}-\d{2}-\d{2})\s*-->",
    re.IGNORECASE,
)


def _path(package):
    return ag.GUIDE_DIR / f"{package}.md"


def _read(package):
    return _path(package).read_text(encoding="utf-8")


def test_catalog_has_20_packages():
    assert len(PACKAGES) == 20
    assert len(set(PACKAGES)) == 20


def test_catalog_directory_matches_packages():
    on_disk = {p.name for p in ag.GUIDE_DIR.glob("*.md")}
    expected = {f"{package}.md" for package in PACKAGES}
    assert on_disk == expected


@pytest.mark.parametrize("package", PACKAGES)
def test_guide_file_exists(package):
    assert _path(package).is_file(), f"missing guide for {package}"


@pytest.mark.parametrize("package", PACKAGES)
def test_guide_metadata_and_loading_follow_verification_state(package):
    raw = _read(package)
    stripped = raw.lstrip("\ufeff \t\r\n")
    if PENDING_RE.match(stripped):
        assert raw.startswith("<!-- verified: pending -->"), (
            f"{package} pending metadata must use the pending prefix"
        )
        assert ag.load_guide(package) == "", f"{package} pending guide must load empty"
    else:
        match = VERIFIED_RE.match(stripped)
        assert match, f"{package} must start with pending or verified metadata"
        device = match.group(1).strip()
        assert device, f"{package} verified metadata has empty device"
        assert device.lower() != "pending", f"{package} must use the pending prefix while unverified"
        try:
            date.fromisoformat(match.group(2))
        except ValueError as exc:
            pytest.fail(f"{package} verified metadata has invalid date: {exc}")
        assert ag.load_guide(package) != "", f"{package} verified guide must load non-empty"

    body = COMMENT_RE.sub("", raw).strip()
    assert re.search(r"^# ", body, re.MULTILINE), f"{package} has no heading"
    assert re.search(r"^- ", body, re.MULTILINE), f"{package} has no bullet"


@pytest.mark.parametrize("package", PACKAGES)
def test_guide_respects_budget(package):
    body = COMMENT_RE.sub("", _read(package)).strip()
    assert ag.estimate_tokens(body) <= ag.MAX_GUIDE_TOKENS, f"{package} exceeds token budget"
    assert len(body.split()) <= 100, f"{package} exceeds word budget"


@pytest.mark.parametrize("package", PACKAGES)
def test_guide_has_no_harness_leakage(package):
    lowered = _read(package).lower()
    for term in FORBIDDEN:
        assert term not in lowered, f"{package} mentions {term!r}"
