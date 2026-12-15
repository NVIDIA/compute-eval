"""codex, grok-build, cursor-cli and pi, run from the CLI baked into the task image.

Harbor's own classes for these agents download and install their CLI while a trial runs. These
subclasses replace that install step with one version check, so a trial never installs anything and
the version recorded for the trial is the version that ran. Everything else is Harbor's own class,
except that cursor-cli runs with web search and fetch denied and with auto-update off.
Build the CLIs into the image with docker/harbor-agent/Dockerfile.
"""

import json
import shlex
from typing import Any, override

from harbor.agents.installed.base import with_prompt_template
from harbor.agents.installed.codex import Codex as HarborCodex
from harbor.agents.installed.cursor_cli import CursorCli as HarborCursorCli
from harbor.agents.installed.grok_build import GrokBuild as HarborGrokBuild
from harbor.agents.installed.pi import Pi as HarborPi
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


class BakedCli:
    """Mixin for a Harbor installed agent. List it first: ``class Codex(BakedCli, HarborCodex)``."""

    async def install(self, environment: BaseEnvironment) -> None:
        # Harbor runs setup as the task's agent user, so this checks the CLI the agent will run.
        command = self.get_version_command()
        try:
            result = await self.exec_as_agent(environment, command=command)
            stdout = (result.stdout or "").strip()
            if not stdout:
                raise RuntimeError(f"{command!r} printed nothing")
        except RuntimeError as exc:
            raise RuntimeError(
                f"{self.name()}: the agent CLI is not in the task image or does not run. Build "
                f"docker/harbor-agent/Dockerfile --target {self.name()}: a trial never installs it. {exc}"
            ) from exc
        self._version = self.parse_version(stdout)


class Codex(BakedCli, HarborCodex):
    pass


# Cursor's tool policy (~/.cursor/cli-config.json). Web search and fetch are denied, and a deny rule
# beats an allow rule. Cursor CLI 2026.12.10 rejects every shell call in --print mode when approvalMode
# is "allowlist", whatever the allow rules say; "unrestricted" runs the allowed tools and still applies
# the deny rules. The run never uses --yolo or -f: they skip the deny rules. Channel "static" is the
# config setting that turns off Cursor's auto-update, like the --disable-auto-update flag on the run.
CURSOR_CLI_CONFIG: dict[str, Any] = {
    "version": 1,
    "channel": "static",
    "permissions": {
        "allow": ["Shell(**)", "Read(**)", "Write(**)", "Grep(**)"],
        "deny": ["WebSearch(**)", "WebFetch(**)"],
    },
    "approvalMode": "unrestricted",
    "autoAcceptWebSearch": False,
    "sandbox": {"mode": "disabled", "networkAccess": "user_config_only"},
}


class CursorCli(BakedCli, HarborCursorCli):
    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await super().install(environment)
        text = shlex.quote(json.dumps(CURSOR_CLI_CONFIG, separators=(",", ":")))
        await self.exec_as_agent(
            environment,
            command=(
                "mkdir -p ~/.cursor && rm -f ~/.cursor/cli-config.json && "
                f"printf '%s' {text} > ~/.cursor/cli-config.json && chmod 600 ~/.cursor/cli-config.json"
            ),
        )
        # Harbor's own install step ends by registering skills.
        if command := self._build_register_skills_command():
            await self.exec_as_agent(environment, command=command)

    @with_prompt_template
    @override
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        # Harbor's own run, with --trust and --disable-auto-update in place of --yolo. Without --yolo,
        # --print needs --trust to start in the task's directory.
        escaped_instruction = shlex.quote(instruction)
        model = shlex.quote(self._model_arg())
        if (credential := self._get_env("CURSOR_API_KEY")) is None:
            raise ValueError("CURSOR_API_KEY environment variable is required. Please set your Cursor API key.")
        env = {"CURSOR_API_KEY": credential}
        if mcp_command := self._build_register_mcp_servers_command():
            await self.exec_as_agent(environment, command=mcp_command, env=env)
        cli_flags = self.build_cli_flags()
        extra_flags = (cli_flags + " ") if cli_flags else ""
        await self.exec_as_agent(
            environment,
            command=(
                'export PATH="$HOME/.local/bin:$PATH"; '
                "cursor-agent --trust --disable-auto-update --print --output-format=stream-json "
                f"{extra_flags}--model={model} -- {escaped_instruction} "
                f"2>&1 | stdbuf -oL tee /logs/agent/{self._OUTPUT_FILENAME}"
            ),
            env=env,
        )


class GrokBuild(BakedCli, HarborGrokBuild):
    @override
    async def install(self, environment: BaseEnvironment) -> None:
        await super().install(environment)
        # Harbor's own install step ends by registering skills.
        if command := self._build_register_skills_command():
            await self.exec_as_agent(environment, command=command)


class Pi(BakedCli, HarborPi):
    pass


IMPORT_PATHS = {
    "codex": "compute_eval.harbor.agents:Codex",
    "cursor-cli": "compute_eval.harbor.agents:CursorCli",
    "grok-build": "compute_eval.harbor.agents:GrokBuild",
    "pi": "compute_eval.harbor.agents:Pi",
}
