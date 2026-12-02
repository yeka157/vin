"""Console entry point."""

from vin.tui.app import VinApp
from vin.debug_log import setup_debug_log


def main() -> None:
    setup_debug_log()
    VinApp().run()
