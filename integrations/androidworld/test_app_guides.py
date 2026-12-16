"""Offline tests for benchmark app-guide loading, metadata validation and foreground resolution."""
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app_guides as ag


def _guide(device="emulator-5554", day="2026-12-15", body="# App\n\n- Tap add."):
    return f"<!-- verified: {device}, {day} -->\n{body}"


def _write(path, text):
    path.write_text(text, encoding="utf-8")


# --- pure helpers -----------------------------------------------------------------

def test_estimate_tokens():
    assert ag.estimate_tokens("") == 1
    assert ag.estimate_tokens("a") == 1
    assert ag.estimate_tokens("abcd") == 1
    assert ag.estimate_tokens("abcde") == 2
    assert ag.estimate_tokens("x" * 480) == 120
    assert ag.estimate_tokens("x" * 481) == 121


def test_package_from_activity():
    assert ag.package_from_activity("com.foo/.Main") == "com.foo"
    assert ag.package_from_activity("  com.foo/ com.foo.Main  ") == "com.foo"
    assert ag.package_from_activity("com.arduia.expense/com.arduia.expense.ui.MainActivity") == "com.arduia.expense"
    assert ag.package_from_activity("") == ""
    assert ag.package_from_activity("   ") == ""


def test_package_for_app_name():
    assert ag.package_for_app_name("Pro Expense") == "com.arduia.expense"
    assert ag.package_for_app_name("pro expense") == "com.arduia.expense"
    assert ag.package_for_app_name("PRO EXPENSE APP") == "com.arduia.expense"
    assert ag.package_for_app_name("Clock") == "com.google.android.deskclock"
    assert ag.package_for_app_name("clock") == "com.google.android.deskclock"
    assert ag.package_for_app_name("Not A Real App") == ""
    assert ag.package_for_app_name("") == ""


def test_package_for_app_name_failed_import_is_not_cached(monkeypatch):
    ag._pattern_packages.cache_clear()
    parent = sys.modules.get("android_world.env")
    try:
        if parent is not None:
            monkeypatch.delattr(parent, "adb_utils", raising=False)
        monkeypatch.setitem(sys.modules, "android_world.env.adb_utils", None)
        assert ag.package_for_app_name("Pro Expense") == ""

        fake = types.ModuleType("android_world.env.adb_utils")
        fake._PATTERN_TO_ACTIVITY = {
            "Pro Expense|Pro Expense App": "com.arduia.expense/com.arduia.expense.ui.MainActivity"
        }
        monkeypatch.setitem(sys.modules, "android_world.env.adb_utils", fake)
        if parent is not None:
            monkeypatch.setattr(parent, "adb_utils", fake, raising=False)
        assert ag.package_for_app_name("Pro Expense") == "com.arduia.expense"
    finally:
        ag._pattern_packages.cache_clear()


def test_transient_packages_contains_launchers_and_permission_controllers():
    expected = {
        "com.android.systemui",
        "com.google.android.apps.nexuslauncher",
        "com.android.launcher3",
        "com.android.launcher",
        "com.google.android.permissioncontroller",
        "com.android.permissioncontroller",
    }
    assert expected <= set(ag.TRANSIENT_PACKAGES)


# --- load_guide -------------------------------------------------------------------

def test_load_guide_verified_returns_comment_stripped_text(tmp_path):
    pkg = "com.example.verified"
    body = "# Pro Expense\n\n- Tap add.\n- Save <!-- secret note -->\n<!-- hidden block -->\n"
    _write(tmp_path / f"{pkg}.md", _guide(body=body))

    text = ag.load_guide(pkg, str(tmp_path))

    assert "<!--" not in text
    assert "-->" not in text
    assert "secret note" not in text
    assert "hidden block" not in text
    assert "# Pro Expense" in text
    assert "- Tap add." in text


def test_load_guide_valid_metadata_returns_text(tmp_path):
    pkg = "com.example.validmeta"
    _write(tmp_path / f"{pkg}.md", _guide(body="# App\n- Tap add."))

    text = ag.load_guide(pkg, str(tmp_path))

    assert "verified" not in text
    assert "# App" in text
    assert "- Tap add." in text


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(_guide(device="pending"), id="pending-lower"),
        pytest.param(_guide(device="PENDING"), id="pending-upper"),
        pytest.param("# No metadata\n\n- Tap add.", id="missing-metadata"),
        pytest.param("<!-- verified emulator-5554, 2026-12-15 -->\n# App", id="missing-colon"),
        pytest.param("<!-- verified: emulator-5554 -->\n# App", id="date-less"),
        pytest.param("<!-- verified: pending -->\n# App", id="pending-date-less"),
        pytest.param(_guide(day="2026-13-01"), id="month-13"),
        pytest.param(_guide(day="2026-02-30"), id="feb-30"),
        pytest.param(_guide(day="not-a-date"), id="non-date"),
    ],
)
def test_load_guide_rejects_bad_metadata(tmp_path, content):
    pkg = "com.example.meta"
    _write(tmp_path / f"{pkg}.md", content)

    assert ag.load_guide(pkg, str(tmp_path)) == ""


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("# Only a heading", id="heading-only"),
        pytest.param("# App\n\n- " + ("long bullet " * 60).strip(), id="trims-to-heading"),
    ],
)
def test_load_guide_without_bullet_after_trimming_returns_empty(tmp_path, body):
    pkg = "com.example.nobullet"
    _write(tmp_path / f"{pkg}.md", _guide(body=body))

    assert ag.load_guide(pkg, str(tmp_path)) == ""


def test_load_guide_missing_and_unreadable(tmp_path):
    assert ag.load_guide("com.example.missing", str(tmp_path)) == ""
    pkg = "com.example.unreadable"
    (tmp_path / f"{pkg}.md").mkdir()  # opening the directory as a file raises OSError
    assert ag.load_guide(pkg, str(tmp_path)) == ""


def test_load_guide_rejects_invalid_package_names_and_traversal(tmp_path):
    guides = tmp_path / "guides"
    guides.mkdir()
    _write(tmp_path / "secret.md", _guide(body="# secret"))
    _write(guides / "secret.md", _guide(body="# inside"))
    for pkg in ("", "..", "../secret", "..\\secret", "com.foo/bar", "com.foo\\bar", "com..foo", "com.foo bar", "com-foo"):
        assert ag.load_guide(pkg, str(guides)) == "", pkg


def test_load_guide_caches_by_package_and_directory(tmp_path):
    pkg = "com.example.cached"
    d1 = tmp_path / "one"
    d2 = tmp_path / "two"
    d1.mkdir()
    d2.mkdir()
    _write(d1 / f"{pkg}.md", _guide(body="# First version\n- Tap add."))
    _write(d2 / f"{pkg}.md", _guide(body="# Second version\n- Tap add."))

    first = ag.load_guide(pkg, str(d1))
    assert first == "# First version\n- Tap add."

    # Overwrite the file: same package and directory must come from the cache.
    _write(d1 / f"{pkg}.md", _guide(body="# Changed on disk\n- Tap add."))
    assert ag.load_guide(pkg, str(d1)) == first

    # The directory is part of the cache key.
    assert ag.load_guide(pkg, str(d2)) == "# Second version\n- Tap add."


def test_load_guide_trims_whole_lines_to_token_budget(tmp_path):
    pkg = "com.example.trim"
    lines = [
        "# Pro Expense",
        "- Tap the + button to add an expense.",
    ] + [f"- Step {i}: " + ("detailed instruction text " * 5).strip() for i in range(15)]
    _write(tmp_path / f"{pkg}.md", _guide(body="\n".join(lines)))

    text = ag.load_guide(pkg, str(tmp_path))

    assert text
    assert ag.estimate_tokens(text) <= ag.MAX_GUIDE_TOKENS
    out_lines = text.splitlines()
    assert text == text.strip()
    assert out_lines[0] == "# Pro Expense"
    assert out_lines == lines[: len(out_lines)]
    assert len(out_lines) < len(lines)
    # The trimmed result is maximal: keeping the next line would exceed the budget.
    assert ag.estimate_tokens("\n".join(lines[: len(out_lines) + 1])) > ag.MAX_GUIDE_TOKENS


# --- guide_for_foreground ---------------------------------------------------------

@pytest.fixture
def patched_loader(monkeypatch):
    calls = []

    def fake_load(package, guides_dir=None):
        calls.append(package)
        if package.startswith("com.unknown"):
            return ""
        return f"GUIDE:{package}"

    monkeypatch.setattr(ag, "load_guide", fake_load)
    return calls


def test_guide_for_foreground_real_app_uses_its_guide(patched_loader):
    guide, pkg = ag.guide_for_foreground(
        "com.arduia.expense/com.arduia.expense.ui.MainActivity", "Add an expense"
    )
    assert (guide, pkg) == ("GUIDE:com.arduia.expense", "com.arduia.expense")


@pytest.mark.parametrize("pkg", sorted(ag.TRANSIENT_PACKAGES))
def test_guide_for_foreground_transient_holds_last_guide(patched_loader, pkg):
    guide, out_pkg = ag.guide_for_foreground(
        f"{pkg}/.SomeActivity", "Use Pro Expense", last_guide="PREVIOUS", last_package="com.prev.app"
    )
    assert (guide, out_pkg) == ("PREVIOUS", "com.prev.app")
    assert patched_loader == []


def test_guide_for_foreground_transient_without_last_guide_falls_back_to_goal_app(patched_loader):
    guide, pkg = ag.guide_for_foreground(
        "com.android.systemui/.SystemUI", "Use Pro Expense", last_guide="", last_package=""
    )
    assert (guide, pkg) == ("GUIDE:com.arduia.expense", "com.arduia.expense")


def test_guide_for_foreground_goal_fallback_uses_skill_hint(monkeypatch, patched_loader):
    monkeypatch.setattr(ag.goal_rules, "app_for_goal", lambda goal: None)
    monkeypatch.setattr(ag.skill_v1, "app_hint", lambda goal: "Clock")
    guide, pkg = ag.guide_for_foreground("", "What time is it?", last_guide="", last_package="")
    assert (guide, pkg) == ("GUIDE:com.google.android.deskclock", "com.google.android.deskclock")


def test_guide_for_foreground_empty_foreground_holds_last_guide(patched_loader):
    guide, pkg = ag.guide_for_foreground("", "Anything", last_guide="PREVIOUS", last_package="com.prev.app")
    assert (guide, pkg) == ("PREVIOUS", "com.prev.app")


def test_guide_for_foreground_switching_to_unknown_real_app_clears_guide(patched_loader):
    guide, pkg = ag.guide_for_foreground(
        "com.unknown.app/.Main", "Use Pro Expense", last_guide="PREVIOUS", last_package="com.prev.app"
    )
    assert (guide, pkg) == ("", "com.unknown.app")


def test_guide_for_foreground_multi_app_switches_guide(patched_loader):
    g1, p1 = ag.guide_for_foreground(
        "com.arduia.expense/.Main", "Create an expense and check the time",
        last_guide="", last_package="",
    )
    assert (g1, p1) == ("GUIDE:com.arduia.expense", "com.arduia.expense")

    # Launcher between apps keeps the last real app's guide.
    gl, pl = ag.guide_for_foreground(
        "com.google.android.apps.nexuslauncher/.NexusLauncherActivity",
        "Create an expense and check the time",
        last_guide=g1, last_package=p1,
    )
    assert (gl, pl) == (g1, p1)

    # Moving to a second real app switches to its own guide.
    g2, p2 = ag.guide_for_foreground(
        "com.google.android.deskclock/com.android.deskclock.DeskClock",
        "Create an expense and check the time",
        last_guide=gl, last_package=pl,
    )
    assert (g2, p2) == ("GUIDE:com.google.android.deskclock", "com.google.android.deskclock")


def test_guide_for_foreground_loads_verified_guide_from_default_dir(tmp_path, monkeypatch):
    pkg = "com.arduia.expense"
    _write(tmp_path / f"{pkg}.md", _guide(body="# Expense Guide\n- Tap add."))
    monkeypatch.setattr(ag, "GUIDE_DIR", tmp_path)

    guide, out_pkg = ag.guide_for_foreground(
        "com.arduia.expense/com.arduia.expense.ui.MainActivity", "Add an expense"
    )
    assert out_pkg == pkg
    assert "Expense Guide" in guide
    assert "verified" not in guide
