"""MCP server tools as Vin sees them."""

from typing import TypedDict

from vin.types.data import JSONValue


class McpTool(TypedDict):
    name: str
    description: str
    input_schema: dict[str, JSONValue]
