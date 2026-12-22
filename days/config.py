"""Settings, stored as JSON so you can edit them by hand."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path


def data_dir() -> Path:
    """Where config, logs and the agent workspace live."""
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) if base else Path.home() / ".local" / "share"
    path = root / "Days"
    path.mkdir(parents=True, exist_ok=True)
    return path


def config_path() -> Path:
    return data_dir() / "config.json"


@dataclass
class Config:
    # --- models (all served by Ollama) ---------------------------------
    ollama_url: str = "http://127.0.0.1:11434"
    brain_model: str = "qwen3:30b-a3b"      # thinking + chat, mostly runs from RAM
    vision_model: str = "qwen2.5vl:7b"      # reads the screen
    grounding_model: str = "qwen2.5vl:7b"   # turns "the Save button" into pixels
    fast_mode: bool = False                 # True = vision model does everything (quicker, dumber)
    keep_alive: str = "15m"                 # how long Ollama keeps models loaded
    num_ctx: int = 8192
    brain_think: bool = False               # Qwen3 "thinking" mode; slower, smarter
    sketch_think: bool = False              # think before drawing (much slower on small models)
    sketch_model: str = ""                  # model for drawings; "" = brain_model
    request_timeout: int = 600

    # --- Claude (through Claude Code + your Claude plan; no API key) ----
    brain_provider: str = "claude"          # "claude" or "local"
    claude_exe: str = ""                    # "" = find the copy bundled with the Claude app
    claude_model: str = "haiku"             # haiku = fastest, sonnet = smarter explanations
    claude_sketch_model: str = "sonnet"
    private_mode: bool = False              # True = nothing leaves this PC
    redact_private: bool = True             # strip personal info from the screen description
    image_sharing: str = "ask"              # send Claude a cropped image when it asks: ask | always | never
    allow_clicks: bool = True               # Days may click for you when you ask it to

    # --- screen ---------------------------------------------------------
    screenshot_max_side: int = 1288         # longest side sent to the vision model
    grounding_coords: str = "absolute"      # "absolute" or "normalized1000"
    max_points_per_answer: int = 3

    # --- voice ----------------------------------------------------------
    hotkey: str = "ctrl+alt"                # hold to talk
    stop_key: str = "esc"
    whisper_model: str = "small"            # faster-whisper model size
    whisper_language: str = ""              # "" = auto-detect
    tts_engine: str = "auto"                # auto | piper | sapi | none
    piper_voice: str = ""                   # path to a .onnx voice file
    kokoro_model: str = ""                  # path to kokoro-v1.0.onnx (auto prefers this)
    kokoro_voices: str = ""                 # path to voices-v1.0.bin
    kokoro_voice: str = "af_heart"          # e.g. af_heart, am_michael, bf_emma
    kokoro_speed: float = 1.0
    speak_answers: bool = True

    # --- agents ---------------------------------------------------------
    agent_wake_word: str = "agent"          # start a sentence with this to hand off a task
    agent_max_steps: int = 10
    agent_workspace: str = ""               # defaults to <data_dir>/workspace
    agent_read_roots: list = None           # extra folders the agent may READ

    # --- overlay --------------------------------------------------------
    theme: str = "retro"                    # "retro" (Win95/98 look) or "modern"
    buddy_color: str = "#3B82F6"
    buddy_size: float = 0.6                 # 1.0 = original size; smaller is subtler
    point_hold_seconds: float = 3.5
    show_buddy: bool = True
    show_notch: bool = True                 # status pill at the top of the screen

    def workspace_path(self) -> Path:
        path = Path(self.agent_workspace) if self.agent_workspace else data_dir() / "workspace"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def read_roots(self) -> list[Path]:
        roots = [self.workspace_path()]
        for extra in self.agent_read_roots or []:
            roots.append(Path(extra))
        return roots


def kokoro_opts(cfg: Config) -> dict:
    return {"model": cfg.kokoro_model, "voices": cfg.kokoro_voices,
            "voice": cfg.kokoro_voice, "speed": cfg.kokoro_speed}


def load_config(path: Path | None = None) -> Config:
    path = path or config_path()
    cfg = Config()
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cfg
        known = {f.name for f in fields(Config)}
        for key, value in raw.items():
            if key in known:
                setattr(cfg, key, value)
    return cfg


def save_config(cfg: Config, path: Path | None = None) -> Path:
    path = path or config_path()
    path.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return path
