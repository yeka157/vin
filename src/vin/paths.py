"""Where Vin keeps its files: everything under ~/.vin.

Vin used to spread its files over ~/.config/vin, ~/.local/share/vin and ~/.cache/vin.
`move_to_vin_home` moves them here once, on the first launch after that change.
"""

from pathlib import Path
import shutil

VIN_HOME = Path.home() / ".vin"
LOG_DIR = VIN_HOME / "logs"
BROWSER_HOME = VIN_HOME / "browser"
CACHE_DIR = VIN_HOME / "cache"


def move_to_vin_home(home: Path | None = None) -> list[str]:
    """Move the old folders into ~/.vin; returns one message per item that stayed behind.

    Runs only while ~/.vin doesn't exist, so an existing ~/.vin is never merged into.
    Each item is renamed, not copied, so sign-ins never end up in two places.
    """
    home = home or Path.home()
    vin = home / ".vin"
    config = home / ".config" / "vin"
    share = home / ".local" / "share" / "vin"
    cache = home / ".cache" / "vin"
    moves = [
        (share / "sessions", vin / "sessions"),
        (share / "mcp", vin / "logs" / "mcp"),
        (share / "browsers", vin / "browser" / "browsers"),
        (share / "browser-profile", vin / "browser" / "profile"),
        (share / "browser-output", vin / "browser" / "output"),
        (cache / "chatgpt", vin / "cache" / "chatgpt"),
    ]
    if vin.exists() or not (config.exists() or any(old.exists() for old, _ in moves)):
        return []

    try:
        if config.exists():
            _ = shutil.move(config, vin)
        else:
            vin.mkdir(parents=True)
        vin.chmod(0o700)
    except OSError as error:
        return [
            f"Could not move {config} to {vin}: {error.strerror or error}. "
            "Vin's files are still in the old folders; move them there by hand."
        ]

    problems: list[str] = []
    for old, new in moves:
        if not old.exists():
            continue
        try:
            new.parent.mkdir(parents=True, exist_ok=True)
            _ = shutil.move(old, new)
        except OSError as error:
            problems.append(f"Could not move {old} to {new}: {error.strerror or error}. Move it there by hand.")

    for folder in (share, cache):
        try:
            folder.rmdir()  # only when empty: anything that stayed behind keeps its folder
        except OSError:
            pass
    return problems
