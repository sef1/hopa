"""Offline tests for the pending benchmark app-guide catalog."""
import os
import re
import sys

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


def _path(package):
    return ag.GUIDE_DIR / f"{package}.md"


def _read(package):
    return _path(package).read_text(encoding="utf-8")


def test_catalog_has_20_packages():
    assert len(PACKAGES) == 20
    assert len(set(PACKAGES)) == 20


@pytest.mark.parametrize("package", PACKAGES)
def test_guide_file_exists(package):
    assert _path(package).is_file(), f"missing guide for {package}"


@pytest.mark.parametrize("package", PACKAGES)
def test_guide_is_pending_and_well_formed(package):
    raw = _read(package)
    assert raw.startswith("<!-- verified: pending -->")
    body = COMMENT_RE.sub("", raw).strip()
    assert re.search(r"^# ", body, re.MULTILINE), f"{package} has no heading"
    assert re.search(r"^- ", body, re.MULTILINE), f"{package} has no bullet"


@pytest.mark.parametrize("package", PACKAGES)
def test_guide_respects_budget(package):
    body = COMMENT_RE.sub("", _read(package)).strip()
    assert ag.estimate_tokens(body) <= 120, f"{package} exceeds token budget"
    assert len(body.split()) <= 100, f"{package} exceeds word budget"


@pytest.mark.parametrize("package", PACKAGES)
def test_guide_has_no_harness_leakage(package):
    lowered = _read(package).lower()
    for term in FORBIDDEN:
        assert term not in lowered, f"{package} mentions {term!r}"


@pytest.mark.parametrize("package", PACKAGES)
def test_pending_guide_is_inert(package):
    assert ag.load_guide(package) == ""
