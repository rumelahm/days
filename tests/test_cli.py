import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def run_cli(tmp_path, ollama, *args):
    local = tmp_path / "appdata"
    (local / "Days").mkdir(parents=True)
    (local / "Days" / "config.json").write_text(json.dumps({
        "ollama_url": ollama.url, "brain_model": "brain", "vision_model": "vision",
        "grounding_model": "vision", "tts_engine": "none",
        "agent_workspace": str(tmp_path / "ws"),
    }))
    env = dict(os.environ, LOCALAPPDATA=str(local), QT_QPA_PLATFORM="offscreen")
    return subprocess.run([sys.executable, "-m", "days", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)


def test_ask_with_image_and_annotation(tmp_path, ollama):
    shot = tmp_path / "shot.png"
    Image.new("RGB", (1920, 1080), "#333").save(shot)
    ollama.responders["vision"] = lambda p: (
        '{"point_2d": [600, 300]}' if "Locate this UI element" in p["messages"][-1]["content"]
        else "A window.")
    ollama.responders["brain"] = lambda p: "It's the big button. [POINT:big button]"
    out = tmp_path / "marked.png"
    result = run_cli(tmp_path, ollama, "--ask", "where?", "--image", str(shot), "--annotate", str(out))
    assert result.returncode == 0, result.stderr
    assert "It's the big button." in result.stdout
    assert "(600.0, 300.0)" in result.stdout
    assert out.exists() and Image.open(out).size[0] % 28 == 0


def test_ask_text_only(tmp_path, ollama):
    ollama.responders["brain"] = lambda p: "Hello there."
    result = run_cli(tmp_path, ollama, "--ask", "hi", "--no-screen")
    assert result.returncode == 0 and "Hello there." in result.stdout


def test_ask_reports_ollama_error(tmp_path, ollama):
    result = run_cli(tmp_path, ollama, "--ask", "hi", "--no-screen")   # no brain model registered
    assert result.returncode == 1 and "Error" in result.stdout


def test_check_runs_and_flags_missing_pieces(tmp_path, ollama):
    ollama.responders["brain"] = lambda p: "x"
    result = run_cli(tmp_path, ollama, "--check")
    assert "Ollama:" in result.stdout and "MISSING vision" in result.stdout
