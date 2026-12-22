"""Entry point:  python -m days  [--check | --ask "question" ...]"""
from __future__ import annotations

import argparse
import importlib
import platform
import sys


def check() -> int:
    from .audio import make_speaker
    from .config import config_path, load_config
    from .llm import OllamaClient

    cfg = load_config()
    ok = True
    print(f"Python {platform.python_version()} on {platform.system()}")
    print(f"Config file: {config_path()}")
    print("\nPython packages:")
    for module, pip_name in (("PyQt6", "PyQt6"), ("mss", "mss"), ("PIL", "pillow"),
                             ("numpy", "numpy"), ("sounddevice", "sounddevice"),
                             ("faster_whisper", "faster-whisper"), ("pynput", "pynput"),
                             ("pyttsx3", "pyttsx3"), ("piper", "piper-tts")):
        try:
            importlib.import_module(module)
            print(f"  ok       {pip_name}")
        except Exception:
            required = module not in ("pyttsx3", "piper")
            print(f"  {'MISSING ' if required else 'optional'} {pip_name}")
            ok = ok and not required

    print("\nOllama:")
    client = OllamaClient(cfg.ollama_url)
    if not client.is_up():
        print(f"  NOT RUNNING at {cfg.ollama_url}  (open the Ollama app)")
        ok = False
    else:
        have = client.list_models()
        print(f"  running, {len(have)} models installed")
        needed = {cfg.vision_model, cfg.grounding_model}
        if not cfg.fast_mode:
            needed.add(cfg.brain_model)
        for model in sorted(needed):
            present = model in have or f"{model}:latest" in have
            print(f"  {'ok     ' if present else 'MISSING'} {model}" + ("" if present else f"   ->  ollama pull {model}"))
            ok = ok and present

    print("\nAudio:")
    try:
        import sounddevice as sd

        inputs = [d["name"] for d in sd.query_devices() if d["max_input_channels"] > 0]
        print(f"  microphones found: {len(inputs)}" + (f" (default: {sd.query_devices(kind='input')['name']})" if inputs else ""))
        ok = ok and bool(inputs)
    except Exception as exc:
        print(f"  can't query audio devices: {exc}")
        ok = False
    from .config import kokoro_opts

    _speaker, note = make_speaker(cfg.tts_engine, cfg.piper_voice, kokoro_opts(cfg))
    print(f"  voice out: {note}")
    print("\nAll good." if ok else "\nFix the items above, then run --check again.")
    return 0 if ok else 1


def ask(args) -> int:
    from .annotate import annotate_capture
    from .companion import Companion
    from .config import load_config
    from .llm import OllamaClient, OllamaError
    from .screen import ImageFileGrabber, ScreenGrabber

    cfg = load_config()
    client = OllamaClient(cfg.ollama_url, cfg.request_timeout, cfg.keep_alive)
    grabber = ImageFileGrabber(args.image, cfg.screenshot_max_side) if args.image else ScreenGrabber(cfg.screenshot_max_side)
    companion = Companion(cfg, client, grabber)
    try:
        answer = companion.ask(args.ask, use_screen=not args.no_screen,
                               on_status=lambda s: print(f"  ... {s}", file=sys.stderr))
    except OllamaError as exc:
        print(f"Error: {exc}")
        return 1
    print(answer.text)
    for d in answer.directives:
        print(f"  {d.kind}: {d.label or ''}{' -> ' + d.label2 if d.label2 else ''} at image {d.xy}"
              + (f" / {d.xy2}" if d.xy2 else ""))
    for label in answer.unresolved:
        print(f"  could not locate: {label}")
    print("  timings: " + ", ".join(f"{k} {v:.1f}s" for k, v in answer.seconds.items()))
    if args.annotate and answer.capture is not None:
        print(f"  annotated screenshot: {annotate_capture(answer.capture, answer.directives, args.annotate)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="days", description=__doc__)
    parser.add_argument("--check", action="store_true", help="diagnose your setup")
    parser.add_argument("--ask", metavar="QUESTION", help="ask once from the command line (no voice, no overlay)")
    parser.add_argument("--image", help="with --ask: use this picture instead of the live screen")
    parser.add_argument("--no-screen", action="store_true", help="with --ask: skip the screenshot")
    parser.add_argument("--annotate", metavar="PNG", help="with --ask: save the screenshot with pointing marks")
    args = parser.parse_args()
    if args.check:
        return check()
    if args.ask:
        return ask(args)
    from .app import run

    return run()


if __name__ == "__main__":
    raise SystemExit(main())
