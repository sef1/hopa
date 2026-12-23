"""Unit tests for the per-app SKILL.md catalog and loader."""
from __future__ import annotations

import os
import pathlib
import re
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app_skills


EXPECTED_PACKAGES = {
    "simple_calendar_pro": "com.simplemobiletools.calendar.pro",
    "markor": "net.gsantner.markor",
    "pro_expense": "com.arduia.expense",
    "broccoli": "com.flauschcode.broccoli",
    "clock": "com.google.android.deskclock",
    "contacts": "com.google.android.contacts",
    "retro_music": "code.name.monkey.retromusic",
    "files": "com.google.android.documentsui",
    "tasks": "org.tasks",
    "opentracks": "de.dennisguse.opentracks",
    "settings_system": "com.android.settings",
    "simple_sms_messenger": "com.simplemobiletools.smsmessenger",
    "joplin": "net.cozic.joplin",
    "audio_recorder": "com.dimowner.audiorecorder",
    "vlc": "org.videolan.vlc",
    "osmand": "net.osmand",
    "camera": "com.android.camera2",
    "simple_gallery_pro": "com.simplemobiletools.gallery.pro",
    "simple_draw_pro": "com.simplemobiletools.draw.pro",
    "chrome": "com.android.chrome",
}

EXPECTED_GOALS = {
    "simple_calendar_pro": "Create a calendar event in Simple Calendar Pro tomorrow at 10am.",
    "markor": "Create a new note in Markor named meeting.md.",
    "pro_expense": "Add the following expenses in Pro Expense: Coffee $4.50.",
    "broccoli": "Add a new recipe in Broccoli called Tomato Soup.",
    "clock": "Start the stopwatch in Clock.",
    "contacts": "Create a new contact for Ada Lovelace with Home phone 555-0100.",
    "retro_music": "Open Retro Music and create a playlist called Roadtrip.",
    "files": "Delete the file report.txt in Files.",
    "tasks": "Open Tasks and list all high-priority tasks.",
    "opentracks": "Open OpenTracks and find the activity type on Oct 12.",
    "settings_system": "Set screen brightness to minimum.",
    "simple_sms_messenger": "Send an SMS to +15551234567 saying On my way.",
    "joplin": "Open Joplin and count unchecked items in Ideas.",
    "audio_recorder": "Open Audio Recorder and record a short clip.",
    "vlc": "Create a playlist titled Highlights in VLC.",
    "osmand": "Add a location marker for Planken, Liechtenstein in the OsmAnd maps app.",
    "camera": "Take one photo.",
    "simple_gallery_pro": "In Simple Gallery Pro, copy receipt.jpg in DCIM and save a copy in Download.",
    "simple_draw_pro": "Create a new drawing in Simple Draw Pro. Name it sketch.png.",
}


# Anti-cheat-sheet guardrail: tokens that must never appear in a real-world
# navigation manual. Exact (case-sensitive) bans target benchmark-specific
# artifacts; boundary bans match generic leak-through terms case-insensitively
# so legitimate manuals do not false-positive. The "terminate" stem is matched
# with a leading word boundary so advice like "before terminating" is caught.
EXACT_BAN_TOKENS = (
    "sdk_gphone_x86_64",
    "edited_",
    "terminate('success')",
    "VLCVideos",
    "Health Care",
    "By priority",
    "my_note",
    "05m 00s",
    "Ideas",
)

BOUNDARY_BAN_WORDS = ("dcim", "download", "pictures", "evaluation")
TERMINATE_STEM_RE = re.compile(r"\bterminat", re.IGNORECASE)


class AppSkillsCatalogTests(unittest.TestCase):
    def setUp(self):
        self._orig_env = {
            name: os.environ.get(name)
            for name in ("HOPA_APP_SKILLS",)
        }
        for name in ("HOPA_APP_SKILLS",):
            os.environ.pop(name, None)
        # The catalog is now OFF by default, so enable it explicitly so the
        # loading/resolution tests below keep exercising the skill catalog.
        os.environ["HOPA_APP_SKILLS"] = "1"
        app_skills.clear_cache()

    def tearDown(self):
        for name, value in self._orig_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        app_skills.clear_cache()

    def test_all_20_skills_load_and_cards_within_limit(self):
        skills = app_skills.load_skills()
        self.assertEqual(len(skills), 20)
        by_name = {s.name: s for s in skills}
        self.assertEqual(set(by_name.keys()), set(EXPECTED_PACKAGES.keys()))

        for name, skill in by_name.items():
            self.assertEqual(skill.platform, "android")
            self.assertIn(EXPECTED_PACKAGES[name], skill.packages)
            self.assertTrue(skill.card_text, f"{name} card_text must be non-empty")
            self.assertLessEqual(
                len(skill.card_text),
                420,
                f"{name} card_text ({len(skill.card_text)} chars) exceeds 420-char target",
            )
            self.assertLessEqual(len(skill.card_text), app_skills.MAX_CARD_CHARS)

        # Verify default dir caching returns equal objects without failing
        cached = app_skills.load_skills()
        self.assertEqual([s.name for s in cached], [s.name for s in skills])

    def test_routing_flags_on_catalog(self):
        by_name = {s.name: s for s in app_skills.load_skills()}
        vlm_first_apps = {
            "clock",
            "files",
            "vlc",
            "osmand",
            "camera",
            "simple_gallery_pro",
            "simple_draw_pro",
        }
        multi_item_apps = {"pro_expense", "retro_music", "vlc"}
        for name, skill in by_name.items():
            self.assertEqual(skill.vlm_first, name in vlm_first_apps, name)
            self.assertEqual(skill.multi_item, name in multi_item_apps, name)
            self.assertEqual(
                skill.suppress_early_commit,
                name in multi_item_apps,
                name,
            )

    def test_resolve_skill_matches_all_14_packages_with_activity_suffix(self):
        for expected_name, pkg in EXPECTED_PACKAGES.items():
            with_activity = f"{pkg}/{pkg}.MainActivity"
            resolved = app_skills.resolve_skill(goal="", foreground_pkg=with_activity)
            self.assertIsNotNone(resolved, f"Failed for package {with_activity}")
            self.assertEqual(resolved.name, expected_name)

    def test_resolve_skill_matches_all_14_goals(self):
        for expected_name, goal in EXPECTED_GOALS.items():
            resolved = app_skills.resolve_skill(goal=goal, foreground_pkg="")
            self.assertIsNotNone(resolved, f"Failed for goal: {goal}")
            self.assertEqual(resolved.name, expected_name)

        # Also test keyword-only goals without naming the app
        self.assertEqual(
            app_skills.resolve_skill(goal="Copy 'hello world' to the clipboard").name,
            "settings_system",
        )
        self.assertEqual(
            app_skills.resolve_skill(goal="Move file draft.pdf to Downloads").name,
            "files",
        )
        self.assertEqual(
            app_skills.resolve_skill(goal="Delete file old_notes.md from storage").name,
            "files",
        )
        self.assertEqual(
            app_skills.resolve_skill(goal="Start the stopwatch").name,
            "clock",
        )
        self.assertEqual(
            app_skills.resolve_skill(goal="Add the following expenses: Lunch $12").name,
            "pro_expense",
        )

    def test_ignores_launcher_ime_and_chrome_on_clipboard(self):
        # Launcher and IME foreground packages must fall through to app_hint / goal
        self.assertEqual(
            app_skills.resolve_skill(
                goal="Create a note in Markor named a.md",
                foreground_pkg="com.google.android.apps.nexuslauncher/.NexusLauncherActivity",
            ).name,
            "markor",
        )
        self.assertEqual(
            app_skills.resolve_skill(
                goal="Set a timer for 5 minutes",
                foreground_pkg="com.android.launcher3/.Launcher",
            ).name,
            "clock",
        )
        self.assertEqual(
            app_skills.resolve_skill(
                goal="Send an SMS to +15550001111",
                foreground_pkg="com.google.android.inputmethod.latin/com.android.inputmethod.latin.LatinIME",
            ).name,
            "simple_sms_messenger",
        )
        self.assertEqual(
            app_skills.resolve_skill(
                goal="Open Contacts",
                foreground_pkg="com.google.android.gboard/.GboardService",
            ).name,
            "contacts",
        )
        # Chrome in foreground on a clipboard goal must fall through to settings_system
        self.assertEqual(
            app_skills.resolve_skill(
                goal="Copy 'test string' to clipboard",
                foreground_pkg="com.android.chrome/com.google.android.apps.chrome.Main",
            ).name,
            "settings_system",
        )

    def test_priority_order_foreground_then_hint_then_goal(self):
        # Foreground package beats conflicting app_hint and goal
        s1 = app_skills.resolve_skill(
            goal="Open Clock",
            foreground_pkg="net.gsantner.markor",
            app_hint="Contacts",
        )
        self.assertEqual(s1.name, "markor")

        # app_hint beats goal when foreground is launcher
        s2 = app_skills.resolve_skill(
            goal="Check notes",
            foreground_pkg="com.google.android.apps.nexuslauncher",
            app_hint="Markor",
        )
        self.assertEqual(s2.name, "markor")

        # app_hint matches snake_case skill name too
        s3 = app_skills.resolve_skill(app_hint="simple_calendar_pro")
        self.assertEqual(s3.name, "simple_calendar_pro")

    def test_format_skill_card(self):
        skill = app_skills.resolve_skill(foreground_pkg="com.google.android.deskclock")
        formatted = app_skills.format_skill_card(skill)
        self.assertTrue(formatted.startswith("App guide (clock): "))
        self.assertIn("Stopwatch center button toggles Start/Pause", formatted)
        self.assertEqual(app_skills.format_skill_card(None), "")
        self.assertEqual(app_skills.format_skill_card(app_skills.AppSkill(name="empty")), "")

    def test_env_flag_disables_cleanly(self):
        # setUp enables via HOPA_APP_SKILLS=1; disabling values must turn it off.
        self.assertTrue(app_skills.is_enabled())
        for off_val in ("0", "false", "FALSE", "no", "off"):
            os.environ["HOPA_APP_SKILLS"] = off_val
            self.assertFalse(app_skills.is_enabled(), off_val)
            self.assertEqual(app_skills.load_skills(), [])
            self.assertIsNone(
                app_skills.resolve_skill(
                    goal="Open Clock",
                    foreground_pkg="com.google.android.deskclock",
                    app_hint="clock",
                )
            )
        os.environ["HOPA_APP_SKILLS"] = "1"
        self.assertTrue(app_skills.is_enabled())
        self.assertEqual(len(app_skills.load_skills()), 20)

        # Explicit app name ('VLC') must beat generic keyword ('playlist' on retro_music)
        self.assertEqual(
            app_skills.resolve_skill(
                goal='Create a playlist titled "Ultimate Fails Series" with the following files in VLC: a.mp4'
            ).name,
            "vlc",
        )

    def test_custom_dir_inline_yaml_and_card_truncation(self):
        long_card = "word " * 120  # 600 chars > MAX_CARD_CHARS (440)
        with tempfile.TemporaryDirectory() as tmpdir:
            sdir = os.path.join(tmpdir, "sample_app")
            os.makedirs(sdir, exist_ok=True)
            md_path = os.path.join(sdir, "SKILL.md")
            with open(md_path, "w", encoding="utf-8") as fh:
                fh.write(
                    "---\n"
                    "name: sample_app\n"
                    "platform: android\n"
                    "packages: [com.example.sample, com.example.alt]\n"
                    'app_names: ["sample app", sample]\n'
                    "keywords: [demo]\n"
                    "vlm_first: true\n"
                    "---\n\n"
                    "## Card\n"
                    f"{long_card}\n\n"
                    "## Pitfalls\n"
                    "- Ignore this section in card_text.\n"
                )
            loaded = app_skills.load_skills(skills_dir=tmpdir)
            self.assertEqual(len(loaded), 1)
            skill = loaded[0]
            self.assertEqual(skill.name, "sample_app")
            self.assertEqual(skill.packages, ("com.example.sample", "com.example.alt"))
            self.assertEqual(skill.app_names, ("sample app", "sample"))
            self.assertTrue(skill.vlm_first)
            self.assertLessEqual(len(skill.card_text), app_skills.MAX_CARD_CHARS)
            self.assertTrue(skill.card_text.endswith("..."))
            self.assertNotIn("Ignore this section", skill.card_text)


class AppSkillFlagSemanticsTests(unittest.TestCase):
    """Default-OFF semantics for the app-skills flag."""

    def setUp(self):
        self._orig_env = {
            name: os.environ.get(name)
            for name in ("HOPA_APP_SKILLS",)
        }
        for name in ("HOPA_APP_SKILLS",):
            os.environ.pop(name, None)
        app_skills.clear_cache()

    def tearDown(self):
        for name, value in self._orig_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        app_skills.clear_cache()

    def test_default_off_when_unset(self):
        self.assertFalse(app_skills.is_enabled())

    def test_enabled_when_app_skills_set(self):
        for on_val in ("1", "true", "TRUE", "yes", "on"):
            os.environ["HOPA_APP_SKILLS"] = on_val
            self.assertTrue(app_skills.is_enabled(), on_val)

    def test_disabled_when_app_skills_disabled(self):
        for off_val in ("0", "false", "FALSE", "no", "off"):
            os.environ["HOPA_APP_SKILLS"] = off_val
            self.assertFalse(app_skills.is_enabled(), off_val)

    def test_unknown_non_empty_value_disables(self):
        os.environ["HOPA_APP_SKILLS"] = "maybe"
        self.assertFalse(app_skills.is_enabled())

    def test_empty_string_treated_as_unset(self):
        os.environ["HOPA_APP_SKILLS"] = ""
        self.assertFalse(app_skills.is_enabled())
        os.environ["HOPA_APP_SKILLS"] = "1"
        self.assertTrue(app_skills.is_enabled())


class AntiCheatSheetGuardrailTests(unittest.TestCase):
    """Every SKILL.md must be a real-world manual, free of benchmark artifacts."""

    def test_no_banned_tokens_in_any_skill_file(self):
        skills_root = pathlib.Path(os.path.dirname(os.path.abspath(__file__))) / "skills"
        skill_files = sorted(skills_root.glob("*/SKILL.md"))
        self.assertTrue(skill_files, "no SKILL.md files found under skills/")

        violations = []
        for skill_path in skill_files:
            text = skill_path.read_text(encoding="utf-8")
            for token in EXACT_BAN_TOKENS:
                if token in text:
                    violations.append((str(skill_path), f"exact {token!r}"))
            for word in BOUNDARY_BAN_WORDS:
                if re.search(rf"\b{re.escape(word)}\b", text, flags=re.IGNORECASE):
                    violations.append((str(skill_path), f"word {word!r}"))
            if TERMINATE_STEM_RE.search(text):
                violations.append((str(skill_path), "terminate advice"))

        self.assertEqual(
            violations,
            [],
            "banned benchmark tokens found:\n"
            + "\n".join(f"  {path}: {why}" for path, why in violations),
        )


if __name__ == "__main__":
    unittest.main()
