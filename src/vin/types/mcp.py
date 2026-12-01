"""MCP server tools as Vin sees them."""

from typing import TypedDict

from vin.types.data import JSONValue


class McpTool(TypedDict):
    name: str
    description: str
    input_schema: dict[str, JSONValue]


class McpServerConfig(TypedDict):
    command: str
    args: list[str]
    env: dict[str, str]
