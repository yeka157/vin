"""Browser on/off in /settings and the one-time browser install (#19 step 2)."""

from collections.abc import Callable
import gc
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import threading
import time
import unittest
import warnings
from unittest.mock import Mock, patch

from prompt_toolkit.keys import Keys

from vin import mcp
from vin.settings import DEFAULT_SETTINGS
from vin.tui import settings_menu
from vin.tui.app import VinApp
from vin.tui.bindings import create_bindings

# A stand-in for npx: records what it was run with, then behaves as FAKE_NPX_MODE says.
FAKE_NPX = """#!/bin/sh
printf '%s\\n' "$@" > "$FAKE_NPX_RECORD"
printf '%s' "$PLAYWRIGHT_BROWSERS_PATH" > "$FAKE_NPX_RECORD.env"
case "$FAKE_NPX_MODE" in
  ok)
    printf 'Downloading Chrome for Testing\\n|■■■■      | 40%% of 150.3 MiB\\r|■■■■■■■■■■| 100%% of 150.3 MiB\\n'
    exit 0 ;;
  fail)
    printf 'Downloading Chrome for Testing\\nError: getaddrinfo ENOTFOUND cdn.playwright.dev\\n'
    exit 1 ;;
  slow)
    /bin/sleep 30 ;;
esac
"""


class InstallBrowserTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        self.bin = folder / "bin"
        self.bin.mkdir()
        npx = self.bin / "npx"
        _ = npx.write_text(FAKE_NPX, encoding="utf-8")
        npx.chmod(npx.stat().st_mode | stat.S_IXUSR)
        self.record = folder / "npx-args"
        self.browsers = folder / "share" / "browsers"
        self.enterContext(patch.object(mcp, "BROWSER_DIR", self.browsers))
        self.progress: list[str] = []

    def install(self, mode: str, cancel: threading.Event | None = None, path: str | None = None) -> bool:
        environment = {"PATH": str(self.bin) if path is None else path, "FAKE_NPX_MODE": mode,
                       "FAKE_NPX_RECORD": str(self.record)}
        with patch.dict(os.environ, environment), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            try:
                return mcp.install_browser(self.progress.append, cancel or threading.Event())
            finally:
                _ = gc.collect()
                leaks = [str(item.message) for item in caught if issubclass(item.category, ResourceWarning)]
                self.assertEqual(leaks, [], "The install's output pipe is closed.")

    def test_installs_the_pinned_browser_into_vins_folder_with_progress(self) -> None:
        self.assertTrue(self.install("ok"))
        self.assertEqual(self.record.read_text().split(),
                         ["-y", "@playwright/mcp@0.0.86", "install-browser", "chromium", "--no-shell"])
        self.assertEqual(Path(f"{self.record}.env").read_text(), str(self.browsers))
        self.assertTrue(self.browsers.is_dir())
        self.assertEqual(self.progress[-1], "100% of 150.3 MiB")

    def test_a_failed_install_says_why(self) -> None:
        with self.assertRaisesRegex(RuntimeError,
                                    "^Could not install the browser: Error: getaddrinfo ENOTFOUND cdn.playwright.dev$"):
            _ = self.install("fail")

    def test_no_node_says_how_to_get_it(self) -> None:
        with self.assertRaisesRegex(RuntimeError, r"^The browser needs Node\.js \(npx\)\. Install it from nodejs\.org"):
            _ = self.install("ok", path=str(self.browsers.parent))
        self.assertFalse(self.record.exists(), "Nothing runs without npx.")

    def test_esc_stops_a_slow_install(self) -> None:
        cancel = threading.Event()
        threading.Timer(0.2, cancel.set).start()
        started = time.monotonic()
        self.assertFalse(self.install("slow", cancel))
        self.assertLess(time.monotonic() - started, 5)


class ToggleBrowserTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.owner = VinApp()
        self.owner.settings = DEFAULT_SETTINGS.copy()
        self.owner.app = Mock()
        self.statuses: list[str | None] = []
        self.owner.app.invalidate = lambda: self.statuses.append(self.owner.auth_status)
        self.start = Mock()
        self.stop = Mock()
        self.owner.start_browser = self.start
        self.owner.stop_browser = self.stop
        self.save = self.enterContext(patch.object(settings_menu, "save_settings"))

    def installing(self, result: bool | Exception) -> Callable[[Callable[[str], None], threading.Event], bool]:
        def fake(progress: Callable[[str], None], cancel: threading.Event) -> bool:
            progress("42% of 150.3 MiB")
            time.sleep(0.05)
            if isinstance(result, Exception):
                raise result
            return result
        return fake

    async def test_turning_it_on_installs_then_starts_the_server(self) -> None:
        with patch.object(settings_menu, "install_browser", self.installing(True)):
            await self.owner.toggle_browser()
        self.assertTrue(self.owner.settings["browser"])
        self.start.assert_called_once_with()
        self.assertIn("Installing the browser (one time)… 42% of 150.3 MiB · Esc to cancel", self.statuses)
        self.assertEqual((self.owner.auth_status, self.owner.install_cancel, self.owner.loading_model),
                         (None, None, False))

    async def test_cancel_or_failure_leaves_it_off(self) -> None:
        for result in (False, RuntimeError("Could not install the browser: offline")):
            with self.subTest(result=result), patch.object(settings_menu, "install_browser", self.installing(result)):
                if isinstance(result, Exception):
                    with self.assertRaisesRegex(RuntimeError, "offline"):
                        await self.owner.toggle_browser()
                else:
                    await self.owner.toggle_browser()
                self.assertFalse(self.owner.settings["browser"])
                self.start.assert_not_called()
                self.save.assert_not_called()
                self.assertEqual((self.owner.auth_status, self.owner.install_cancel), (None, None))

    async def test_turning_it_off_stops_the_server_without_installing(self) -> None:
        self.owner.settings = {**DEFAULT_SETTINGS, "browser": True}
        install = Mock()
        with patch.object(settings_menu, "install_browser", install):
            await self.owner.toggle_browser()
        self.assertFalse(self.owner.settings["browser"])
        self.stop.assert_called_once_with()
        install.assert_not_called()

    async def test_esc_during_the_install_cancels_it(self) -> None:
        binding = next(item for item in create_bindings(self.owner).get_bindings_for_keys((Keys.Escape,))
                       if item.handler.__name__ == "cancel_install")
        self.assertFalse(binding.filter(), "Esc is left alone when nothing installs.")
        seen: list[bool] = []

        def fake(progress: Callable[[str], None], cancel: threading.Event) -> bool:
            seen.append(binding.filter())
            _ = binding.handler(Mock())
            return not cancel.is_set()

        with patch.object(settings_menu, "install_browser", fake):
            await self.owner.toggle_browser()
        self.assertEqual(seen, [True])
        self.assertFalse(self.owner.settings["browser"])
        self.assertFalse(binding.filter())


if __name__ == "__main__":
    _ = unittest.main()
