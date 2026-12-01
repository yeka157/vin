"""Starting and stopping MCP servers for the app."""

import asyncio
from typing import TYPE_CHECKING

from rich.text import Text

from vin.mcp import (
    MCP_CONFIG_PATH,
    MCP_LOG_DIR,
    McpError,
    McpServer,
    load_mcp_config,
    save_project_answer,
    saved_project_answer,
    set_mcp_servers,
)
from vin.tui.menus import task_is_cancelling

if TYPE_CHECKING:
    from vin.tui.app import VinApp


async def start_mcp_servers(owner: "VinApp") -> None:
    servers, problems = load_mcp_config(MCP_CONFIG_PATH)
    project = owner.project_dir / ".mcp.json"
    project_servers, project_problems = load_mcp_config(project)
    problems += project_problems
    if project_servers:
        answer = saved_project_answer(project)
        if answer is None:
            commands = [
                f"  {name}: {' '.join([config['command'], *config['args']])}"
                for name, config in project_servers.items()
            ]
            message = "\n".join([f"{project} wants to start MCP servers:", *commands])
            try:
                choice = await owner.choose_inline(
                    message, [("yes", "Start them"), ("no", "Don't start them")]
                )
                answer = choice == "yes"
                try:
                    save_project_answer(project, answer)
                except RuntimeError:
                    owner.transcript.append(
                        {
                            "role": "notice",
                            "content": Text(
                                f"Could not save your answer for {project}; Vin will ask again next time.",
                                style="red",
                            ),
                        }
                    )
            except asyncio.CancelledError:
                if task_is_cancelling():
                    raise
                answer = False
        if answer:
            servers.update(project_servers)
    for problem in problems:
        owner.transcript.append(
            {"role": "notice", "content": Text(problem, style="red")}
        )
    owner.mcp_servers = {
        name: McpServer(
            name,
            config["command"],
            config["args"],
            config["env"],
            MCP_LOG_DIR / f"{name}.log",
        )
        for name, config in servers.items()
    }
    set_mcp_servers(owner.mcp_servers)
    for server in owner.mcp_servers.values():
        owner.app.create_background_task(asyncio.to_thread(_start_one, server))
    owner.app.invalidate()


def _start_one(server: McpServer) -> None:
    try:
        server.start()
    except (McpError, OSError, ValueError) as error:
        server.error = str(error)


def stop_mcp_servers(owner: "VinApp") -> None:
    for server in owner.mcp_servers.values():
        server.stop()
    set_mcp_servers({})
