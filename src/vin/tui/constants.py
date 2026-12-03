"""Provider labels and recognized terminal commands."""

import re

PROVIDER_LABELS = {"chatgpt": "ChatGPT", "openrouter": "OpenRouter"}
COMMANDS = {
    "/help": "Show commands",
    "/user": "Show the signed-in accounts",
    "/login": "Sign in with ChatGPT or an OpenRouter API key",
    "/logout": "Sign out of ChatGPT or remove the OpenRouter key",
    "/model": "Set the AI model; /model add [search] or /model remove for OpenRouter",
    "/resume": "Resume a saved conversation; /resume [title-or-id]",
    "/rename": "Rename the current conversation; /rename <name>",
    "/clear": "Start a new conversation with empty context",
    "/compact": "Compact the conversation context",
    "/settings": "Manage settings",
    "/tasks": "Open a subagent from this conversation",
    "/mcp": "Show MCP servers and their tools",
    "/exit": "Leave Vin",
    "/quit": "Leave Vin",
}
ARGUMENT_COMMANDS = ("/resume", "/rename", "/model")


def is_command(text: str) -> bool:
    return normalize_command(text) is not None


def normalize_command(text: str) -> str | None:
    parts = text.strip().split(maxsplit=1)
    if not parts:
        return None
    name = parts[0].lower()
    if name not in COMMANDS or (len(parts) > 1 and name not in ARGUMENT_COMMANDS):
        return None
    return name if len(parts) == 1 else f"{name} {parts[1]}"


def is_unknown_command(text: str) -> bool:
    return (
        normalize_command(text) is None
        and re.fullmatch(r"/[A-Za-z][\w-]*", text.strip()) is not None
    )
