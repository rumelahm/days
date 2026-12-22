# Days

A little buddy that sits next to your cursor on Windows. Hold a key and talk: it looks at your screen, answers out loud, and flies over to point at the exact button you need.

Written from scratch in Python (PyQt6), inspired by heyclicky. It is not a fork of any Clicky code.

![Days in its retro theme](docs/preview-retro.png)

## What it does

- **Hold Ctrl+Alt and talk.** It looks at your screen, answers out loud, and shows what it means.
- **Cursor buddy.** A small arrow floats beside your real cursor and shows when it is listening,
  thinking or speaking.
- **Two brains.** Claude (through your signed-in Claude app, no API key) or a fully local model through Ollama.
- **Whiteboard.** For math, stats and graph theory it draws the explanation step by step.
- **Clicks for you, if you ask.** It can click, type and press keys on request. Turn it off with `"allow_clicks": false`.
- **Pointing.** The buddy flies to the thing it is talking about, pulses a halo (or a box), and
  labels it. It can also draw an arrow from one element to another.
- **Agents.** Start a sentence with "agent" (e.g. *"agent, summarize todo.txt"*) and it works
  through the task in steps and tells you the result.
- **Status pill.** A small pill at the top-centre of your screen shows what it's doing (listening,
  thinking, speaking). Click it to open the chat window, or use the tray icon.
- **Chat window.** For typing instead of talking. A checkbox decides whether your screen is
  included in typed questions (voice questions always look at the screen).
- **Settings window.** The gear in the chat window (or tray → Settings): models, hotkey, buddy
  color, how long it points, and the on/off options.
- **Esc** stops speaking, pointing and anything in progress.

## Quick start (Windows)

1. Install [Python 3.10+](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download).
2. In PowerShell, in this folder:
   ```
   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
   ```
   It makes a virtual environment, installs packages, pulls the models, and runs a self-check.
3. Start it with `run.bat` (or `.venv\Scripts\python -m days`).

If anything is off, `python -m days --check` tells you exactly what is missing.

## Claude or fully local

| Setting | What happens |
|---|---|
| `"brain_provider": "claude"` (default) | A local vision model describes your screen, personal details are stripped, and Claude answers from that text |
| `"brain_provider": "local"` | Ollama answers. |
| `"private_mode": true` | Nothing leaves your PC, whatever else is set |

If Claude wants to see an actual picture of part of the screen, it asks you first (`"image_sharing": "ask"`).

## How it works

```
hold hotkey → mic → faster-whisper (CPU) ─┐
                                          ▼
        screenshot → vision model: "describe this screen"
                                          ▼
              brain model: answer + [POINT:the Save button] tags
                                          ▼
        grounding model: "where is the Save button?" → pixel coordinates
                                          ▼
   Piper / Windows voice speaks    +    overlay flies the buddy there
```

For the local setup, three models, because no single small model is good at everything:

| Role | Default | Why |
|---|---|---|
| Brain (chat, reasoning) | `qwen3:30b-a3b` | Mixture-of-experts: only ~3B parameters work per word, so it runs at usable speed from system RAM even though it won't fit in 8 GB of VRAM |
| Vision (reads the screen) | `qwen2.5vl:7b` | Fits a 8 GB card |
| Grounding (finds things) | `qwen2.5vl:7b` | Same model; it can output pixel coordinates |

Screenshots are resized to a multiple of 28 pixels so the coordinates the model returns line up
with the picture it was shown.

## Status

103 automated tests cover the question-to-pointing pipeline (against a fake model server), tag and coordinate parsing, hotkeys, config, the agent sandbox, the overlay and the whole app with a fake microphone. They run without a GPU, a mic or Windows.

What tests can't promise:

- Pointing accuracy depends on the vision model and can be a bit off.
- 8 GB of VRAM is tight. Ollama may swap models between steps, which adds seconds.
- Games in exclusive fullscreen hide the overlay. Use borderless windowed.

## Check the pointing before trusting it

```
python -m days --ask "where is the start button" --annotate out.png
```

Takes a real screenshot, runs the full pipeline, and saves the screenshot with numbered marks
where the model thinks things are. Use `--image some.png` to test a saved picture. If the marks
land in the wrong place:

- Set `"grounding_coords": "normalized1000"` in the config (some models answer on a 0–1000 grid)
- Or try a different `grounding_model` (a dedicated GUI-grounding model if you can get one into Ollama)

## If it's slow

Open Settings (gear in the chat window), or edit the config file directly:

| Problem | Try |
|---|---|
| Whole thing slow | `"fast_mode": true` — the vision model does everything (quicker, noticeably dumber) |
| Brain slow | `"brain_model": "qwen3:8b"` |
| Model swapping on 8 GB | `"vision_model": "qwen2.5vl:3b"` and the same for `grounding_model` |
| Speech-to-text slow | `"whisper_model": "base"` |
| Want smarter, slower answers | `"brain_think": true` |

## Settings

Stored at `%LOCALAPPDATA%\Days\config.json` (created the first time you save in the Settings window).
Extra options only in the file: `show_notch`, `whisper_language`, `agent_read_roots`. Useful ones: `hotkey` (default `ctrl+alt`, hold), `stop_key`, `agent_wake_word`,
`tts_engine` (`auto`, `piper`, `sapi`, `none`), `piper_voice` (path to a `.onnx` voice),
`buddy_color`, `point_hold_seconds`, `show_buddy`, `whisper_language`.

Voice out: with `auto` it uses Piper if `piper_voice` points to a voice file, otherwise the
built-in Windows voice. To use Piper, download a voice and set `piper_voice` to its `.onnx` path.

## Agents

Say "agent" and a task. Agents can read, search and write files inside their workspace (`%LOCALAPPDATA%\Days\workspace`) and read any extra folders you add to `agent_read_roots`. They can't run programs. With Claude as the brain they can also search the web; the local agent has no internet. Keep tasks short and specific.

## Privacy

Audio and screenshots are processed on your PC. In the default Claude mode, your question and a text description of the screen are sent to Claude, with personal details removed as best it can. It is not perfect, so turn on `private_mode` for anything sensitive. In private mode the only network use is downloading models.

## Layout

```
days/
  app.py        wires hotkey, mic, models, voice and overlay together
  companion.py  screen → description → answer → pointing
  overlay.py    cursor buddy, halo, boxes, arrows (PyQt6)
  pointing.py   tag + coordinate parsing
  agent.py      sandboxed background agent
  llm.py        small Ollama client
  claude_brain.py  Claude through the signed-in Claude app
  board.py      the whiteboard
  audio.py      recording, faster-whisper, Piper / SAPI
  screen.py     screenshots sized for the vision model
  panel.py      chat window and tray icon
tests/          103 tests (run: pip install -r requirements-dev.txt; pytest)
scripts/render_preview.py   see the overlay without any setup
```

## Look (themes)

Days ships with a **retro** Windows 95/98 look by default: beveled grey windows, navy title bars,
a pixel-art cursor buddy (with a REC chip while listening, an hourglass while thinking and
equalizer bars while speaking), marching-ants selection boxes and yellow tooltip labels when it points.

Switch in Settings → Look (restart to apply), or set `"theme": "modern"` in the config file for the
dark rounded style. Preview either without running anything:

    python scripts/render_preview.py preview.png retro
    python scripts/render_preview.py preview.png modern

![Modern theme](docs/preview-modern.png)

## License

MIT
