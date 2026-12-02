"""Vin keeps every file in ~/.vin, and moves files from the old folders once."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from vin import paths
from vin.auth import credentials, openrouter as openrouter_auth, search
from vin.provider import model_cache, openrouter as openrouter_provider, preferences
from vin.sessions import storage
from vin import mcp, settings


class LayoutTests(unittest.TestCase):
    def test_every_file_lives_under_vin_home(self) -> None:
        home = Path.home() / ".vin"
        self.assertEqual(paths.VIN_HOME, home)
        expected = {
            settings.SETTINGS_PATH: home / "settings.json",
            mcp.MCP_CONFIG_PATH: home / "mcp.json",
            mcp.MCP_ANSWERS_PATH: home / "mcp_projects.json",
            mcp.MCP_LOG_DIR: home / "logs" / "mcp",
            mcp.BROWSER_DIR: home / "browser" / "browsers",
            mcp.BROWSER_PROFILE: home / "browser" / "profile",
            mcp.BROWSER_OUTPUT: home / "browser" / "output",
            credentials.HOST_ID_PATH: home / "host_id",
            credentials.CREDENTIALS_DIR: home / "accounts",
            credentials.ACTIVE_SESSION_PATH: home / "active_session.json",
            openrouter_auth.ACCOUNT_PATH: home / "openrouter.json",
            search.SEARCH_KEY_PATH: home / "search.json",
            preferences.PREFERENCES_PATH: home / "preferences.json",
            openrouter_provider.WHITELIST_PATH: home / "openrouter_models.json",
            model_cache.MODEL_CACHE_DIR: home / "cache" / "chatgpt",
            storage.SESSIONS_DIR: home / "sessions",
        }
        for actual, wanted in expected.items():
            with self.subTest(path=wanted):
                self.assertEqual(actual, wanted)


class MoveToVinHomeTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.home = Path(temporary.name)
        self.config = self.home / ".config" / "vin"
        self.share = self.home / ".local" / "share" / "vin"
        self.cache = self.home / ".cache" / "vin"
        self.vin = self.home / ".vin"

    def make(self, path: Path, text: str = "x", mode: int = 0o600) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_text(text, encoding="utf-8")
        path.chmod(mode)
        return path

    def old_home(self) -> None:
        _ = self.make(self.config / "settings.json", '{"browser": true}')
        _ = self.make(self.config / "openrouter.json", '{"key": "sk-or-secret"}')
        _ = self.make(self.config / "accounts" / "abc.json", "{}")
        _ = self.make(self.config / "host_id", "host", 0o644)
        _ = self.make(self.share / "sessions" / "project" / "id.json", "{}")
        _ = self.make(self.share / "mcp" / "playwright.log", "log", 0o644)
        _ = self.make(self.share / "browsers" / "chromium-1255" / "chrome", "bin", 0o755)
        _ = self.make(self.share / "browser-profile" / "Default" / "Cookies", "c")
        _ = self.make(self.share / "browser-output" / "page.yml", "p", 0o644)
        _ = self.make(self.cache / "chatgpt" / "models.json", "[]")

    def test_everything_moves_into_the_new_layout_and_the_old_folders_go(self) -> None:
        self.old_home()
        self.assertEqual(paths.move_to_vin_home(self.home), [])
        moved = {
            "settings.json": '{"browser": true}', "openrouter.json": '{"key": "sk-or-secret"}',
            "accounts/abc.json": "{}", "host_id": "host", "sessions/project/id.json": "{}",
            "logs/mcp/playwright.log": "log", "browser/browsers/chromium-1255/chrome": "bin",
            "browser/profile/Default/Cookies": "c", "browser/output/page.yml": "p", "cache/chatgpt/models.json": "[]",
        }
        for relative, text in moved.items():
            with self.subTest(file=relative):
                self.assertEqual((self.vin / relative).read_text(), text)
        self.assertEqual((self.vin / "openrouter.json").stat().st_mode & 0o777, 0o600, "Permissions are kept.")
        self.assertEqual((self.vin / "browser/browsers/chromium-1255/chrome").stat().st_mode & 0o777, 0o755)
        self.assertEqual(self.vin.stat().st_mode & 0o777, 0o700, "~/.vin is private.")
        for old in (self.config, self.share, self.cache):
            self.assertFalse(old.exists(), f"{old} is gone")
        self.assertTrue((self.home / ".config").exists(), "Only Vin's own folders are removed.")

    def test_only_what_exists_is_moved(self) -> None:
        _ = self.make(self.share / "sessions" / "p" / "a.json", "{}")
        self.assertEqual(paths.move_to_vin_home(self.home), [])
        self.assertEqual((self.vin / "sessions" / "p" / "a.json").read_text(), "{}")
        self.assertEqual(self.vin.stat().st_mode & 0o777, 0o700)

    def test_an_existing_vin_home_is_never_merged_into(self) -> None:
        self.old_home()
        _ = self.make(self.vin / "settings.json", "{}")
        self.assertEqual(paths.move_to_vin_home(self.home), [])
        self.assertEqual((self.vin / "settings.json").read_text(), "{}")
        self.assertTrue((self.config / "openrouter.json").exists(), "Nothing was moved.")
        self.assertFalse((self.vin / "sessions").exists())

    def test_a_new_user_gets_nothing_created(self) -> None:
        self.assertEqual(paths.move_to_vin_home(self.home), [])
        self.assertFalse(self.vin.exists())

    def test_an_item_that_cannot_move_stays_and_is_named_while_the_rest_move(self) -> None:
        self.old_home()
        real = paths.shutil.move

        def move(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> object:
            if Path(source).name == "sessions":
                raise PermissionError(13, "Permission denied")
            return real(source, destination)

        with patch.object(paths.shutil, "move", move):
            problems = paths.move_to_vin_home(self.home)
        self.assertEqual(problems, [f"Could not move {self.share / 'sessions'} to {self.vin / 'sessions'}: "
                                    "Permission denied. Move it there by hand."])
        self.assertTrue((self.share / "sessions" / "project" / "id.json").exists(), "It stayed where it was.")
        self.assertTrue((self.vin / "settings.json").exists())
        self.assertTrue((self.vin / "logs" / "mcp" / "playwright.log").exists())

    def test_if_the_settings_folder_cannot_move_nothing_else_moves(self) -> None:
        self.old_home()

        def move(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> object:
            raise PermissionError(13, "Permission denied")

        with patch.object(paths.shutil, "move", move):
            problems = paths.move_to_vin_home(self.home)
        self.assertEqual(problems, [f"Could not move {self.config} to {self.vin}: Permission denied. "
                                    "Vin's files are still in the old folders; move them there by hand."])
        self.assertFalse(self.vin.exists())
        self.assertTrue((self.share / "sessions").exists())


if __name__ == "__main__":
    _ = unittest.main()
