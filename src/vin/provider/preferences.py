from typing import cast
from vin.paths import VIN_HOME
from vin.types.data import is_record
from vin.types.models import ModelPreference

import json
from pathlib import Path

from vin.auth.credentials import save_private_json

PREFERENCES_PATH = VIN_HOME / "preferences.json"


def load_model_preference() -> ModelPreference | None:
    try:
        preference = cast(
            object, json.loads(PREFERENCES_PATH.read_text(encoding="utf-8"))
        )
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        raise RuntimeError("Could not read saved model preference.") from None

    if not is_record(preference):
        raise RuntimeError("Saved model preference is invalid.")

    model = preference.get("model")

    if (
        preference.get("provider") not in ("chatgpt", "openrouter")
        or not isinstance(model, str)
        or not model.strip()
    ):
        raise RuntimeError("Saved model preference is invalid.")

    return cast(ModelPreference, preference)


def save_model_preference(provider: str, model: object) -> Path:
    if (
        provider not in ("chatgpt", "openrouter")
        or not isinstance(model, str)
        or not model.strip()
    ):
        raise RuntimeError("Invalid model preference.")

    try:
        return save_private_json(
            PREFERENCES_PATH,
            {"provider": provider, "model": model},
        )
    except (OSError, RuntimeError):
        raise RuntimeError("Could not save model preference") from None
