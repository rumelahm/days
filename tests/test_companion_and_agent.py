import json

import pytest
from PIL import Image, ImageDraw

from days.agent import AgentError, LocalAgent, Sandbox
from days.companion import Companion
from days.config import Config
from days.llm import OllamaClient, OllamaError, strip_think
from days.screen import ImageFileGrabber


@pytest.fixture
def screenshot(tmp_path):
    path = tmp_path / "shot.png"
    img = Image.new("RGB", (1920, 1080), "#202020")
    ImageDraw.Draw(img).rectangle([1500, 950, 1700, 1010], fill="#2563eb")
    img.save(path)
    return str(path)


def make_cfg(ollama, tmp_path, **kw):
    return Config(ollama_url=ollama.url, brain_model="brain", vision_model="vision",
                  grounding_model="ground", agent_workspace=str(tmp_path / "ws"), **kw)


def client_for(cfg):
    return OllamaClient(cfg.ollama_url, timeout=10)


def test_client_basics(ollama):
    ollama.responders["m"] = lambda p: "<think>x</think>hello"
    c = OllamaClient(ollama.url, timeout=10)
    assert c.is_up() and c.has_model("m")
    tokens = []
    assert c.chat("m", [{"role": "user", "content": "hi"}], on_token=tokens.append) == "hello"
    assert "".join(tokens).endswith("hello")
    assert strip_think("a<think>b") == "a"


def test_client_errors():
    with pytest.raises(OllamaError):
        OllamaClient("http://127.0.0.1:9", timeout=2).list_models()


def test_images_attach_to_last_user_message(ollama):
    ollama.responders["m"] = lambda p: "ok"
    OllamaClient(ollama.url).chat("m", [{"role": "user", "content": "a"}], images=["AAA"])
    assert ollama.requests[-1]["messages"][-1]["images"] == ["AAA"]


def test_full_pipeline_with_pointing(ollama, tmp_path, screenshot):
    cfg = make_cfg(ollama, tmp_path)
    seen = {}

    def vision(p):
        seen["vision_has_image"] = bool(p["messages"][-1].get("images"))
        return "A dark window with a blue Save button at the bottom right."

    def brain(p):
        seen["brain_prompt"] = p["messages"][-1]["content"]
        seen["brain_has_image"] = "images" in p["messages"][-1]
        return "Hit the Save button down there. [POINT:blue Save button]"

    def ground(p):
        return json.dumps({"point_2d": [1150, 650]})

    ollama.responders.update({"vision": vision, "brain": brain, "ground": ground})
    # use one responder for both vision-model roles
    ollama.responders["vision"] = lambda p: (
        ground(p) if "Locate this UI element" in p["messages"][-1]["content"] else vision(p))
    cfg.grounding_model = "vision"

    comp = Companion(cfg, client_for(cfg), ImageFileGrabber(screenshot))
    statuses = []
    ans = comp.ask("how do I save?", on_status=statuses.append)

    assert ans.text == "Hit the Save button down there."
    assert "[SCREEN]" in seen["brain_prompt"] and "blue Save button" in seen["brain_prompt"]
    assert seen["vision_has_image"] and not seen["brain_has_image"]
    assert len(ans.directives) == 1 and ans.directives[0].xy == (1150, 650)
    sx, sy = ans.capture.to_screen(*ans.directives[0].xy)
    assert 1000 < sx < 1920 and 500 < sy < 1080
    assert statuses == ["looking at your screen", "thinking", "finding it on screen"]
    assert len(comp.history) == 2


def test_unfindable_element_is_reported_not_crashed(ollama, tmp_path, screenshot):
    cfg = make_cfg(ollama, tmp_path)
    ollama.responders["vision"] = lambda p: (
        '{"point_2d": null}' if "Locate" in p["messages"][-1]["content"] else "a window")
    ollama.responders["brain"] = lambda p: "Try the thing. [POINT:nonexistent widget]"
    cfg.grounding_model = "vision"
    ans = Companion(cfg, client_for(cfg), ImageFileGrabber(screenshot)).ask("help")
    assert ans.directives == [] and ans.unresolved == ["nonexistent widget"]
    assert ans.text == "Try the thing."


def test_out_of_bounds_grounding_rejected(ollama, tmp_path, screenshot):
    cfg = make_cfg(ollama, tmp_path)
    ollama.responders["vision"] = lambda p: (
        '{"point_2d": [99999, 5]}' if "Locate" in p["messages"][-1]["content"] else "a window")
    ollama.responders["brain"] = lambda p: "Here. [POINT:thing]"
    cfg.grounding_model = "vision"
    ans = Companion(cfg, client_for(cfg), ImageFileGrabber(screenshot)).ask("help")
    assert ans.directives == []


def test_fast_mode_single_model(ollama, tmp_path, screenshot):
    cfg = make_cfg(ollama, tmp_path, fast_mode=True)
    ollama.responders["vision"] = lambda p: (
        '{"point_2d": [100, 100]}' if "Locate" in p["messages"][-1]["content"]
        else "It is up there. [POINT:menu]")
    cfg.grounding_model = "vision"
    ans = Companion(cfg, client_for(cfg), ImageFileGrabber(screenshot)).ask("where?")
    assert ans.directives[0].xy == (100, 100)
    assert not any(r["model"] == "brain" for r in ollama.requests)


def test_text_only_skips_screen(ollama, tmp_path):
    cfg = make_cfg(ollama, tmp_path)
    ollama.responders["brain"] = lambda p: "Paris."
    ans = Companion(cfg, client_for(cfg), grabber=None).ask("capital of France?", use_screen=False)
    assert ans.text == "Paris." and ans.capture is None
    assert not any(r["model"] == "vision" for r in ollama.requests)


def test_history_is_trimmed(ollama, tmp_path):
    cfg = make_cfg(ollama, tmp_path)
    ollama.responders["brain"] = lambda p: "ok"
    comp = Companion(cfg, client_for(cfg), None, history_turns=2)
    for i in range(5):
        comp.ask(f"q{i}", use_screen=False)
    assert len(comp.history) == 4 and comp.history[0]["content"] == "q3"


# ---------------------------- agent ---------------------------------------

def test_sandbox_blocks_escape_and_foreign_writes(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("nope")
    sb = Sandbox(ws, [ws])
    with pytest.raises(AgentError):
        sb.readable("../secret.txt")
    with pytest.raises(AgentError):
        sb.readable(str(outside))
    with pytest.raises(AgentError):
        sb.writable("../evil.txt")
    with pytest.raises(AgentError):
        sb.writable(str(outside))
    assert sb.writable("notes/a.md") == (ws / "notes" / "a.md").resolve()


def test_sandbox_blocks_symlink_escape(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    target = tmp_path / "private"
    target.mkdir()
    (target / "x.txt").write_text("secret")
    try:
        (ws / "link").symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(AgentError):
        Sandbox(ws, [ws]).readable("link/x.txt")


def scripted(steps):
    it = iter(steps)
    return lambda p: next(it)


def test_agent_reads_and_writes_then_finishes(ollama, tmp_path):
    cfg = make_cfg(ollama, tmp_path)
    ws = cfg.workspace_path()
    (ws / "todo.txt").write_text("buy milk\nwrite report\n")
    ollama.responders["brain"] = scripted([
        json.dumps({"thought": "read", "tool": "read_file", "args": {"path": "todo.txt"}}),
        json.dumps({"thought": "save", "tool": "write_file",
                    "args": {"path": "summary.md", "content": "2 tasks"}}),
        json.dumps({"final": "Saved a summary of your 2 tasks to summary.md."}),
    ])
    result = LocalAgent(cfg, client_for(cfg)).run("summarize todo.txt")
    assert result.ok and "summary.md" in result.summary
    assert (ws / "summary.md").read_text() == "2 tasks"
    assert [s.get("tool") for s in result.steps[:2]] == ["read_file", "write_file"]


def test_agent_tool_errors_are_fed_back(ollama, tmp_path):
    cfg = make_cfg(ollama, tmp_path)
    ollama.responders["brain"] = scripted([
        json.dumps({"tool": "read_file", "args": {"path": "../../etc/passwd"}}),
        json.dumps({"tool": "rm_rf", "args": {}}),
        json.dumps({"final": "Could not do it."}),
    ])
    result = LocalAgent(cfg, client_for(cfg)).run("bad idea")
    assert result.ok
    assert result.steps[0]["result"].startswith("Error")
    assert result.steps[1]["result"].startswith("Error")


def test_agent_recovers_from_bad_json_then_gives_up(ollama, tmp_path):
    cfg = make_cfg(ollama, tmp_path)
    ollama.responders["brain"] = lambda p: "not json at all"
    result = LocalAgent(cfg, client_for(cfg)).run("task")
    assert not result.ok and "format" in result.summary


def test_agent_step_limit(ollama, tmp_path):
    cfg = make_cfg(ollama, tmp_path, agent_max_steps=3)
    ollama.responders["brain"] = lambda p: json.dumps({"tool": "list_dir", "args": {"path": "."}})
    result = LocalAgent(cfg, client_for(cfg)).run("loop forever")
    assert not result.ok and len(result.steps) == 3


def test_agent_look_at_screen_tool(ollama, tmp_path):
    cfg = make_cfg(ollama, tmp_path)
    ollama.responders["brain"] = scripted([
        json.dumps({"tool": "look_at_screen", "args": {}}),
        json.dumps({"final": "You have a browser open."}),
    ])
    agent = LocalAgent(cfg, client_for(cfg), screen_fn=lambda: "a browser window")
    result = agent.run("what is open?")
    assert result.steps[0]["result"] == "a browser window"
