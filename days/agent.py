"""A small, sandboxed local agent for "do this for me" tasks.

It is deliberately limited: it can look around a few folders you allow, write
files only inside its own workspace folder, and glance at the screen.  It has
no shell and no network access, so a confused (or tricked) model cannot do much
damage.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .config import Config
from .llm import OllamaClient, OllamaError

MAX_TOOL_OUTPUT = 4000
TEXT_SUFFIXES = {".txt", ".md", ".py", ".js", ".ts", ".json", ".csv", ".log", ".html", ".css",
                 ".java", ".c", ".cpp", ".h", ".cs", ".yml", ".yaml", ".toml", ".ini", ".xml", ".rst"}

AGENT_SYSTEM = """You are a careful background assistant that completes tasks for the user.
You work in steps. Each reply must be ONE JSON object and nothing else.
To use a tool:   {"thought": "why", "tool": "<name>", "args": {...}}
To finish:       {"final": "short spoken summary of what you did and where results are"}

Tools:
- list_dir     args: {"path": "<folder>"}                      list files in a folder you may read
- read_file    args: {"path": "<file>"}                        read a text file you may read
- search_files args: {"query": "<text>", "path": "<folder>"}   find files containing text
- write_file   args: {"path": "<name in workspace>", "content": "<text>"}   save a file in the workspace
- look_at_screen args: {}                                      get a description of the user's screen

Rules: use relative paths for the workspace. Read before you summarise. Do not guess file contents.
Finish within a few steps. Keep the final answer to 1-3 plain sentences with no markdown."""


@dataclass
class AgentResult:
    ok: bool
    summary: str
    steps: list[dict] = field(default_factory=list)


class AgentError(Exception):
    pass


class Sandbox:
    """Path rules: read from allowed roots, write only inside the workspace."""

    def __init__(self, workspace: Path, read_roots: list[Path]):
        self.workspace = workspace.resolve()
        self.read_roots = [r.resolve() for r in read_roots]
        if self.workspace not in self.read_roots:
            self.read_roots.insert(0, self.workspace)

    def _resolve(self, raw: str) -> Path:
        if not raw or "\x00" in raw:
            raise AgentError("empty or invalid path")
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = self.workspace / path
        return path.resolve()

    @staticmethod
    def _within(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def readable(self, raw: str) -> Path:
        path = self._resolve(raw)
        if not any(self._within(path, root) for root in self.read_roots):
            raise AgentError(f"not allowed to read outside the allowed folders: {raw}")
        return path

    def writable(self, raw: str) -> Path:
        path = self._resolve(raw)
        if not self._within(path, self.workspace):
            raise AgentError(f"can only write inside the workspace: {raw}")
        return path


class LocalAgent:
    def __init__(self, cfg: Config, client: OllamaClient, screen_fn: Callable[[], str] | None = None):
        self.cfg = cfg
        self.client = client
        self.screen_fn = screen_fn
        self.sandbox = Sandbox(cfg.workspace_path(), cfg.read_roots())

    # -- tools ----------------------------------------------------------
    def _tool_list_dir(self, args: dict) -> str:
        path = self.sandbox.readable(str(args.get("path", ".")))
        if not path.is_dir():
            raise AgentError(f"not a folder: {args.get('path')}")
        rows = []
        for child in sorted(path.iterdir())[:200]:
            rows.append(f"{'[dir] ' if child.is_dir() else ''}{child.name}")
        return "\n".join(rows) or "(empty)"

    def _tool_read_file(self, args: dict) -> str:
        path = self.sandbox.readable(str(args.get("path", "")))
        if not path.is_file():
            raise AgentError(f"not a file: {args.get('path')}")
        if path.suffix.lower() not in TEXT_SUFFIXES:
            raise AgentError(f"can only read text files, not {path.suffix or 'this type'}")
        return path.read_text(encoding="utf-8", errors="replace")

    def _tool_search_files(self, args: dict) -> str:
        query = str(args.get("query", "")).lower()
        if not query:
            raise AgentError("query is empty")
        root = self.sandbox.readable(str(args.get("path", ".")))
        hits = []
        for file in root.rglob("*"):
            if len(hits) >= 25:
                break
            if file.is_file() and file.suffix.lower() in TEXT_SUFFIXES and file.stat().st_size < 1_000_000:
                try:
                    for number, line in enumerate(file.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                        if query in line.lower():
                            hits.append(f"{file}:{number}: {line.strip()[:120]}")
                            break
                except OSError:
                    continue
        return "\n".join(hits) or "no matches"

    def _tool_write_file(self, args: dict) -> str:
        path = self.sandbox.writable(str(args.get("path", "")))
        content = str(args.get("content", ""))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"saved {len(content)} characters to {path}"

    def _tool_look_at_screen(self, args: dict) -> str:
        if not self.screen_fn:
            raise AgentError("screen access is not available")
        return self.screen_fn()

    def call_tool(self, name: str, args: dict) -> str:
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None or name.startswith("_"):
            raise AgentError(f"unknown tool: {name}")
        if not isinstance(args, dict):
            raise AgentError("args must be an object")
        return handler(args)

    # -- loop -----------------------------------------------------------
    @staticmethod
    def _parse_step(text: str) -> dict:
        text = text.strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            start, end = text.find("{"), text.rfind("}")
            if start == -1 or end <= start:
                raise AgentError("reply was not JSON")
            try:
                data = json.loads(text[start:end + 1])
            except json.JSONDecodeError as exc:
                raise AgentError("reply was not valid JSON") from exc
        if not isinstance(data, dict):
            raise AgentError("reply must be a JSON object")
        return data

    def run(self, task: str, on_step: Callable[[str], None] | None = None,
            cancel: threading.Event | None = None) -> AgentResult:
        notify = on_step or (lambda s: None)
        messages = [
            {"role": "system", "content": AGENT_SYSTEM + f"\nWorkspace folder: {self.sandbox.workspace}"},
            {"role": "user", "content": task},
        ]
        steps: list[dict] = []
        bad_replies = 0

        for number in range(1, self.cfg.agent_max_steps + 1):
            if cancel and cancel.is_set():
                return AgentResult(False, "Stopped.", steps)
            try:
                reply = self.client.chat(
                    self.cfg.brain_model, messages, num_ctx=self.cfg.num_ctx,
                    think=False, json_mode=True, temperature=0.2,
                )
            except OllamaError as exc:
                return AgentResult(False, str(exc), steps)
            messages.append({"role": "assistant", "content": reply})

            try:
                step = self._parse_step(reply)
            except AgentError as exc:
                bad_replies += 1
                if bad_replies >= 3:
                    return AgentResult(False, "The model kept replying in the wrong format.", steps)
                messages.append({"role": "user", "content": f"Error: {exc}. Reply with one JSON object."})
                continue

            if "final" in step:
                summary = str(step["final"]).strip() or "Done."
                steps.append({"step": number, "final": summary})
                return AgentResult(True, summary, steps)

            tool = str(step.get("tool", ""))
            args = step.get("args") or {}
            notify(f"step {number}: {tool}")
            try:
                result = self.call_tool(tool, args)
            except AgentError as exc:
                result = f"Error: {exc}"
            except OSError as exc:
                result = f"Error: {exc}"
            result = result[:MAX_TOOL_OUTPUT]
            steps.append({"step": number, "tool": tool, "args": args, "result": result[:300]})
            messages.append({"role": "user", "content": f"Result of {tool}:\n{result}"})

        return AgentResult(False, "I ran out of steps before finishing.", steps)
