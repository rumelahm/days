"""Claude as Days' brain, through Claude Code signed in with the user's Claude plan.

No API key: we run the `claude` program that ships with the Claude desktop app
(or one on PATH) in headless stream-json mode and keep it running between
questions, so each answer starts in about a second.  Tools are switched off;
Claude only ever receives text (plus an image only if Days explicitly sends one).
"""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable


class ClaudeError(RuntimeError):
    def __init__(self, message: str, limit: bool = False):
        super().__init__(message)
        self.limit = limit


def _version_key(path: str):
    m = re.search(r"claude-code[\\/](\d+(?:\.\d+)*)", path)
    return tuple(int(p) for p in m.group(1).split(".")) if m else (0,)


def find_claude(configured: str = "") -> str | None:
    """The configured path, else the newest copy bundled with the Claude app, else PATH."""
    if configured and Path(configured).exists():
        return configured
    local = os.environ.get("LOCALAPPDATA", "")
    found = glob.glob(os.path.join(local, "Claude-Data", "*", "claude-code", "*", "*", "claude.exe"))
    found += glob.glob(os.path.join(local, "AnthropicClaude", "**", "claude.exe"), recursive=True)
    if found:
        return max(found, key=_version_key)
    for name in ("claude", "claude.exe"):
        path = shutil.which(name)
        if path:
            return path
    home_bin = Path.home() / ".local" / "bin" / "claude.exe"
    return str(home_bin) if home_bin.exists() else None


_LIMIT_WORDS = ("limit", "usage", "quota", "rate", "overloaded", "529", "429")


class ClaudeSession:
    """One long-running `claude -p` process holding one conversation."""

    MAX_TURNS = 24          # start fresh after this many questions to keep it light

    def __init__(self, exe: str, model: str, system_prompt: str, timeout: float = 90.0):
        self.exe, self.model, self.system_prompt, self.timeout = exe, model, system_prompt, timeout
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._turns = 0
        self._lines: list[str] = []
        self._cond = threading.Condition()
        self._reader: threading.Thread | None = None

    # -- process ---------------------------------------------------------
    def _start(self) -> None:
        self.close()
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self._proc = subprocess.Popen(
            [self.exe, "-p", "--model", self.model,
             "--input-format", "stream-json", "--output-format", "stream-json",
             "--include-partial-messages", "--verbose",
             "--tools", "", "--no-session-persistence", "--setting-sources", "",
             "--system-prompt", self.system_prompt],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=tempfile.gettempdir(), text=True, encoding="utf-8", errors="replace",
            bufsize=1, creationflags=flags,
        )
        self._turns = 0
        with self._cond:
            self._lines = []
        proc = self._proc

        def read():
            for line in proc.stdout:
                with self._cond:
                    self._lines.append(line)
                    self._cond.notify_all()
            with self._cond:
                self._lines.append("")        # EOF marker
                self._cond.notify_all()

        self._reader = threading.Thread(target=read, daemon=True)
        self._reader.start()

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass

    def warm(self) -> None:
        with self._lock:
            if not self.alive():
                self._start()

    def reset(self) -> None:
        with self._lock:
            self.close()

    def _next_line(self, deadline: float) -> str | None:
        with self._cond:
            while not self._lines:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._cond.wait(left)
            return self._lines.pop(0)

    # -- asking ----------------------------------------------------------
    def ask(self, content, on_text: Callable[[str], None] | None = None,
            should_stop: Callable[[], bool] | None = None) -> str:
        """Send one user message (text, or a list of content blocks); return the full reply."""
        with self._lock:
            if not self.alive() or self._turns >= self.MAX_TURNS:
                self._start()
            self._turns += 1
            msg = {"type": "user", "message": {"role": "user", "content": content}}
            try:
                self._proc.stdin.write(json.dumps(msg) + "\n")
                self._proc.stdin.flush()
            except (OSError, ValueError) as exc:
                self.close()
                raise ClaudeError(f"Claude stopped unexpectedly ({exc})")

            text, streamed = "", False
            deadline = time.monotonic() + self.timeout
            while True:
                line = self._next_line(deadline)
                if line is None:
                    self.close()
                    raise ClaudeError("Claude took too long to answer")
                if line == "":
                    self.close()
                    raise ClaudeError("Claude closed unexpectedly (is it signed in?)")
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = ev.get("type")
                if kind == "stream_event":
                    delta = ev.get("event", {}).get("delta", {})
                    if delta.get("type") == "text_delta":
                        streamed = True
                        text += delta.get("text", "")
                        if on_text and not (should_stop and should_stop()):
                            on_text(delta.get("text", ""))
                elif kind == "assistant" and not streamed:
                    for block in ev.get("message", {}).get("content", []):
                        if block.get("type") == "text":
                            text += block.get("text", "")
                elif kind == "result":
                    if ev.get("is_error"):
                        message = str(ev.get("result") or ev.get("subtype") or "error")
                        limit = any(w in message.lower() for w in _LIMIT_WORDS)
                        if "not logged in" in message.lower():
                            message = "Claude isn't signed in. Run `claude auth login` once."
                        raise ClaudeError(message, limit=limit)
                    if not text:
                        text = str(ev.get("result") or "")
                    record_usage(ev.get("usage") or {})
                    return text


def _usage_path() -> Path:
    from .config import data_dir

    return data_dir() / "claude_usage.json"


_usage_lock = threading.Lock()


def record_usage(usage: dict) -> None:
    """Count today's Claude questions and tokens (the plan's real limit isn't visible to apps)."""
    tokens = sum(int(usage.get(k) or 0) for k in
                 ("input_tokens", "output_tokens", "cache_creation_input_tokens"))
    day = time.strftime("%Y-%m-%d")
    with _usage_lock:
        path = _usage_path()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        today = data.get(day, {"questions": 0, "tokens": 0})
        today["questions"] += 1
        today["tokens"] += tokens
        data = {k: v for k, v in data.items() if k >= time.strftime("%Y-%m-%d", time.localtime(time.time() - 30 * 86400))}
        data[day] = today
        try:
            path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        except OSError:
            pass


def usage_today() -> dict:
    try:
        data = json.loads(_usage_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"questions": 0, "tokens": 0}
    return data.get(time.strftime("%Y-%m-%d"), {"questions": 0, "tokens": 0})


AGENT_PROMPT = """You are Days' background agent. The user gave you a task by voice.
You can read, search and write files only inside your workspace folder (your working directory), and search the web.
You cannot run programs or commands. Save anything you produce (notes, summaries, drafts, lists) as files in the workspace.
When you finish, reply with 1 to 3 short spoken sentences: what you did and the file name(s). No markdown."""


def run_agent(exe: str, task: str, workspace: str, model: str, extra_dirs: list[str] | None = None,
              timeout: float = 600, cancel=None) -> tuple[bool, str]:
    """Run one agent task with Claude Code in restricted mode. Returns (ok, spoken summary).

    --restricted removes every tool that runs code and confines file tools to the
    workspace (plus any extra folders), so a confused task can't touch the rest of the PC.
    """
    cmd = [exe, "-p", "--model", model, "--output-format", "json", "--restricted",
           "--permission-mode", "acceptEdits", "--no-session-persistence", "--setting-sources", "",
           "--tools", "Read,Write,Edit,Glob,Grep,WebSearch",
           "--append-system-prompt", AGENT_PROMPT]
    for d in extra_dirs or []:
        cmd += ["--add-dir", d]
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            cwd=workspace, text=True, encoding="utf-8", errors="replace",
                            creationflags=flags)
    out_box: dict = {}

    def talk():
        out_box["out"], out_box["err"] = proc.communicate(task)

    worker = threading.Thread(target=talk, daemon=True)
    worker.start()
    deadline = time.monotonic() + timeout
    while worker.is_alive():
        worker.join(0.5)
        if (cancel is not None and cancel.is_set()) or time.monotonic() > deadline:
            proc.kill()
            worker.join(5)
            return False, "Stopped." if cancel is not None and cancel.is_set() else "The agent took too long."
    try:
        data = json.loads(out_box.get("out") or "{}")
    except json.JSONDecodeError:
        return False, "The agent didn't give a readable answer."
    text = str(data.get("result") or "").strip()
    if data.get("is_error"):
        return False, text or "The agent ran into an error."
    return True, text or "Done."


class ClaudeBrain:
    """One chat session (keeps the conversation, so "click it" works) plus one for sketches."""

    def __init__(self, exe: str, model: str, system_prompt: str, sketch_model: str,
                 sketch_prompt: str):
        self.exe = exe
        self.chat = ClaudeSession(exe, model, system_prompt)
        self.artist = ClaudeSession(exe, sketch_model or model, sketch_prompt, timeout=120)
        self.limited_until = 0.0

    @property
    def available(self) -> bool:
        return time.monotonic() >= self.limited_until

    def note_limit(self, minutes: float = 20) -> None:
        self.limited_until = time.monotonic() + minutes * 60

    def warm(self) -> None:
        self.chat.warm()

    def reset(self) -> None:
        for s in (self.chat, self.artist):
            s.reset()

    def close(self) -> None:
        for s in (self.chat, self.artist):
            s.close()
