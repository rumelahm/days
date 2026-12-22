"""Wires everything together: hotkey -> mic -> whisper -> brain -> voice + overlay."""
from __future__ import annotations

import os
import queue
import re
import subprocess
import sys
import threading

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QCursor
from PyQt6.QtWidgets import QApplication

from .agent import LocalAgent
from .audio import Recorder, Transcriber, make_speaker, sentences
from .companion import Companion
from .config import Config, config_path, kokoro_opts, load_config, save_config
from .hotkeys import HotkeyListener
from .llm import OllamaClient, OllamaError
from .overlay import OverlayManager
from .panel import ChatPanel, NotchPill, SettingsDialog, Tray
from .routing import split_agent_request
from .screen import ScreenGrabber


_TAG = re.compile(r"\[\s*[A-Z_]+\s*:[^\]]*\]")


def click_at(x: int, y: int) -> None:
    """Move the real mouse to physical screen pixels (x, y) and left-click once (Windows)."""
    import ctypes

    user32 = ctypes.windll.user32
    user32.SetCursorPos(x, y)
    user32.mouse_event(0x0002, 0, 0, 0, 0)   # left down
    user32.mouse_event(0x0004, 0, 0, 0, 0)   # left up


_VK = {"enter": 0x0D, "return": 0x0D, "tab": 0x09, "escape": 0x1B, "esc": 0x1B, "backspace": 0x08,
       "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "space": 0x20, "delete": 0x2E}


def _send_inputs(events) -> None:
    """events: list of (vk, scan, flags). Uses SendInput so Unicode text works in any app."""
    import ctypes
    from ctypes import wintypes

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]

    class _U(ctypes.Union):
        _fields_ = [("ki", KEYBDINPUT), ("pad", ctypes.c_byte * 32)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", wintypes.DWORD), ("u", _U)]

    arr = (INPUT * len(events))()
    for i, (vk, scan, flags) in enumerate(events):
        arr[i].type = 1                                   # INPUT_KEYBOARD
        arr[i].u.ki = KEYBDINPUT(vk, scan, flags, 0, 0)
    ctypes.windll.user32.SendInput(len(events), arr, ctypes.sizeof(INPUT))


def type_text(text: str) -> None:
    events = []
    for ch in text[:500]:
        if ch == "\n":
            events += [(0x0D, 0, 0), (0x0D, 0, 0x0002)]
            continue
        units = ch.encode("utf-16-le")
        for k in range(0, len(units), 2):
            code = int.from_bytes(units[k:k + 2], "little")
            events += [(0, code, 0x0004), (0, code, 0x0004 | 0x0002)]   # KEYEVENTF_UNICODE (+KEYUP)
    if events:
        _send_inputs(events)


def press_key(name: str) -> None:
    vk = _VK.get(name.strip().lower())
    if vk:
        _send_inputs([(vk, 0, 0), (vk, 0, 0x0002)])


class SentenceStream:
    """Collects streamed reply text and hands out whole sentences (tags removed) to speak."""

    def __init__(self):
        self.buf = ""
        self.out: queue.Queue = queue.Queue()
        self.any = False
        self.board: list[str] = []

    def feed(self, delta: str) -> None:
        self.buf += delta
        while True:
            start = self.buf.find("<draw>")
            if start == -1:
                break
            # everything before a drawing is spoken first, even a half sentence
            self._emit(_TAG.sub(" ", self.buf[:start]))
            end = self.buf.find("</draw>", start)
            if end == -1:
                self.buf = self.buf[start:]
                return                              # wait for the rest of the drawing
            self.board.append(self.buf[start + 6:end])
            self.out.put(("board", self.buf[start + 6:end]))
            self.buf = self.buf[end + 7:]
        safe = self.buf
        cut = safe.rfind("[")
        if cut != -1 and "]" not in safe[cut:]:
            safe = safe[:cut]                      # don't speak half a tag
        lt = safe.rfind("<")
        if lt != -1 and ">" not in safe[lt:]:
            safe = safe[:lt]                       # or half of "<draw>"
        # blank out tags with spaces of the same length so positions still match self.buf
        clean = _TAG.sub(lambda m: " " * len(m.group(0)), safe)
        ends = list(re.finditer(r"[.!?](?=\s)", clean))
        if not ends:
            return
        idx = ends[-1].end()
        self.buf = self.buf[idx:]
        self._emit(clean[:idx])

    def _emit(self, text: str) -> None:
        text = text.strip()
        if text:
            self.any = True
            self.out.put(text)

    def finish(self, fallback: str = "") -> None:
        self._emit(_TAG.sub(" ", re.sub(r"<draw>.*$", " ", self.buf, flags=re.DOTALL)))
        self.buf = ""
        if not self.any and fallback:
            self._emit(fallback)
        self.out.put(None)


class Controller(QObject):
    # worker threads -> GUI thread
    sig_note = pyqtSignal(str)
    sig_user = pyqtSignal(str)
    sig_reply = pyqtSignal(str)
    sig_status = pyqtSignal(str)
    sig_state = pyqtSignal(str)
    sig_play = pyqtSignal(object, object)
    sig_board = pyqtSignal(str)
    sig_permission = pyqtSignal(str)
    sig_board_cmd = pyqtSignal(str)
    sig_mouse_click = pyqtSignal()
    # hotkey thread -> GUI thread
    sig_down = pyqtSignal()
    sig_up = pyqtSignal()
    sig_stop = pyqtSignal()

    def __init__(self, cfg: Config, app: QApplication):
        super().__init__()
        self.cfg, self.app = cfg, app
        self.client = OllamaClient(cfg.ollama_url, cfg.request_timeout, cfg.keep_alive)
        self.grabber = ScreenGrabber(cfg.screenshot_max_side)
        self.companion = Companion(cfg, self.client, self.grabber)
        self.agent = LocalAgent(cfg, self.client, screen_fn=self._agent_screen)
        self.recorder = Recorder()
        self.transcriber = Transcriber(cfg.whisper_model, cfg.whisper_language)
        self.speaker, self.speaker_note = make_speaker(cfg.tts_engine, cfg.piper_voice, kokoro_opts(cfg))
        self.generation = 0
        self.cancel = threading.Event()
        self.recording = False
        self.working = False

        self.overlay = OverlayManager(cfg.buddy_color, cfg.point_hold_seconds, cfg.show_buddy, cfg.theme,
                                      cfg.buddy_size)
        self.panel = ChatPanel(cfg.buddy_color, cfg.theme)
        self.notch = NotchPill(cfg.buddy_color, cfg.theme) if cfg.show_notch else None
        self.overlay.avoid = [self.panel, self.notch]
        self.tray = Tray(self.toggle_panel, self.open_settings, self.stop_everything, self.quit,
                         cfg.buddy_color, cfg.theme)
        self.hotkeys = HotkeyListener(cfg.hotkey, cfg.stop_key, self.sig_down.emit,
                                      self.sig_up.emit, self.sig_stop.emit)

        self.sig_note.connect(self.panel.add_note)
        self.sig_user.connect(self.panel.add_user)
        self.sig_reply.connect(self.panel.add_assistant)
        self.sig_status.connect(self._apply_status)
        self.sig_state.connect(self._apply_state)
        self.sig_play.connect(self.overlay.play)
        self.sig_board.connect(self.overlay.board_add)
        self.sig_permission.connect(self._show_permission)
        self.sig_board_cmd.connect(self._on_board_cmd)
        self.sig_mouse_click.connect(self._on_mouse_click)
        self.overlay.board_saved.connect(lambda path: self.sig_note.emit(f"Saved: {path}"))
        from .hotkeys import ClickWatcher

        self.clicks = ClickWatcher(self.sig_mouse_click.emit)
        self._perm_event = threading.Event()
        self._perm_answer = False
        self.companion.ask_permission = self._ask_permission
        self.sig_down.connect(self.on_down)
        self.sig_up.connect(self.on_up)
        self.sig_stop.connect(self.on_escape)
        self.panel.submitted.connect(self.on_typed)
        self.panel.stop_requested.connect(self.stop_everything)
        self.panel.new_chat_requested.connect(self.companion.reset)
        self.panel.settings_requested.connect(self.open_settings)
        if self.notch:
            self.notch.clicked.connect(self.toggle_panel)

    # ------------------------------------------------------------------ start
    def start(self) -> None:
        try:
            self.hotkeys.start()
            hotkey_note = f"Hold {self.cfg.hotkey.upper()} and talk. Esc stops."
        except Exception as exc:  # pynput missing or blocked
            hotkey_note = f"Hotkey unavailable ({exc}). You can still type in this window."
        try:
            self.clicks.start()
        except Exception:
            pass                                    # the board then just times out on its own
        self.panel.show()
        if self.notch:
            self.notch.show()
        self.sig_note.emit(hotkey_note)
        self.sig_note.emit(f"Voice out: {self.speaker_note}.")
        threading.Thread(target=self._warm_up, daemon=True).start()

    def _warm_up(self) -> None:
        self.sig_status.emit("checking Ollama…")
        if not self.client.is_up():
            self.sig_note.emit("Ollama isn't running. Start it (open the Ollama app), then try again.")
            self.sig_status.emit("Ollama not running")
            return
        have = set(self.client.list_models())
        wanted = {self.cfg.brain_model, self.cfg.vision_model, self.cfg.grounding_model}
        if self.cfg.fast_mode:
            wanted = {self.cfg.vision_model, self.cfg.grounding_model}
        for model in sorted(wanted):
            if model not in have and f"{model}:latest" not in have:
                self.sig_note.emit(f"Missing model. In a terminal run:  ollama pull {model}")
        self._start_claude()
        self.sig_status.emit("loading speech model…")
        try:
            self.transcriber.load()
        except Exception as exc:
            self.sig_note.emit(f"Speech-to-text isn't ready ({exc}). Typing still works.")
        self.sig_status.emit("ready")

    def _start_claude(self) -> None:
        if self.cfg.brain_provider != "claude":
            self.sig_note.emit("Brain: local model.")
            return
        from .claude_brain import ClaudeBrain, find_claude
        from .companion import CLAUDE_SYSTEM, SKETCH_PROMPT

        exe = find_claude(self.cfg.claude_exe)
        if not exe:
            self.sig_note.emit("Claude Code wasn't found, so Days is using the local model.")
            return
        sketch_system = SKETCH_PROMPT.rsplit("Now draw:", 1)[0].format() + \
            "Each message names one thing to draw. Reply with only the JSON."
        brain = ClaudeBrain(exe, self.cfg.claude_model, CLAUDE_SYSTEM,
                            self.cfg.claude_sketch_model, sketch_system)
        self.sig_status.emit("connecting to Claude…")
        try:
            brain.warm()
        except Exception as exc:
            self.sig_note.emit(f"Couldn't start Claude ({exc}); using the local model.")
            return
        self.companion.claude = brain
        mode = " Private mode is on, so it stays local until you say “private mode off”." \
            if self.cfg.private_mode else ""
        self.sig_note.emit(f"Brain: Claude ({self.cfg.claude_model}) through your Claude plan. "
                           f"Your screen is read locally; only text is sent.{mode}")

    # ----------------------------------------------------------- voice input
    def on_down(self) -> None:
        if self.recording:
            return
        self.stop_everything(quiet=True)
        try:
            self.recorder.start()
        except Exception as exc:
            self.sig_note.emit(f"Can't open the microphone: {exc}")
            return
        self.recording = True
        self._apply_state("listening")
        self._apply_status("listening…")

    def on_up(self) -> None:
        if not self.recording:
            return
        self.recording = False
        audio = self.recorder.stop()
        self._apply_state("thinking")
        gen = self._next_generation()
        threading.Thread(target=self._from_audio, args=(audio, gen), daemon=True).start()

    def on_typed(self, text: str, include_screen: bool) -> None:
        self.stop_everything(quiet=True)
        gen = self._next_generation()
        self.sig_user.emit(text)
        self._apply_state("thinking")
        threading.Thread(target=self._handle, args=(text, include_screen, gen), daemon=True).start()

    # ------------------------------------------------------------ workers
    def _next_generation(self) -> int:
        self.generation += 1
        self.cancel = threading.Event()
        self.working = True
        return self.generation

    def _current(self, gen: int) -> bool:
        return gen == self.generation and not self.cancel.is_set()

    def _from_audio(self, audio, gen: int) -> None:
        try:
            self.sig_status.emit("listening to you…")
            text = self.transcriber.transcribe(audio)
        except Exception as exc:
            self.sig_note.emit(f"Couldn't transcribe: {exc}")
            self._finish(gen)
            return
        if not text:
            self.sig_note.emit("Didn't catch anything. Hold the keys while you talk.")
            self._finish(gen)
            return
        self.sig_user.emit(text)
        self._handle(text, True, gen)

    def _private_command(self, text: str) -> str | None:
        m = re.match(r"^\W*(?:turn\s+)?private\s+mode\s+(on|off)\W*$", text.strip(), re.IGNORECASE)
        if not m:
            return None
        self.cfg.private_mode = m.group(1).lower() == "on"
        save_config(self.cfg)
        return ("Private mode on. Everything stays on this PC." if self.cfg.private_mode
                else "Private mode off. I'll use Claude again.")

    def _board_command(self, text: str) -> str | None:
        t = text.strip().lower().strip(".!?")
        if re.fullmatch(r"(?:please\s+)?(?:pin|keep)\s+(?:the|this)\s+(?:white)?board(?:\s+open)?", t):
            self.sig_board_cmd.emit("pin")
            return "Okay, the whiteboard stays until you close it."
        if re.fullmatch(r"(?:please\s+)?save\s+(?:the|this)\s+(?:white)?board", t):
            self.sig_board_cmd.emit("save")
            return "Saved the whiteboard to your Pictures folder."
        if re.fullmatch(r"(?:please\s+)?(?:close|hide|clear)\s+(?:the|this)\s+(?:white)?board", t):
            self.sig_board_cmd.emit("close")
            return "Closed it."
        return None

    def _handle(self, text: str, include_screen: bool, gen: int) -> None:
        cancel = self.cancel
        reply = self._private_command(text) or self._board_command(text)
        if reply:
            self.sig_reply.emit(reply)
            self._speak(reply, gen)
            self._finish(gen)
            return
        stream = SentenceStream()
        voice = threading.Thread(target=self._speak_stream, args=(stream, gen), daemon=True)
        voice.start()
        try:
            task = split_agent_request(text, self.cfg.agent_wake_word)
            if task is not None:
                stream.finish()
                self._run_agent(task, gen, cancel)
                return
            answer = self.companion.ask(
                text, use_screen=include_screen,
                on_status=lambda s: self._current(gen) and self.sig_status.emit(s),
                on_token=stream.feed,
                should_stop=cancel.is_set,
            )
        except OllamaError as exc:
            stream.finish()
            self.sig_note.emit(str(exc))
            self._finish(gen)
            return
        except Exception as exc:  # keep the app alive no matter what
            stream.finish()
            self.sig_note.emit(f"Something went wrong: {exc}")
            self._finish(gen)
            return
        for note in answer.notes:
            self.sig_note.emit(note)
        if not self._current(gen):
            stream.finish()
            return
        self.sig_reply.emit(answer.text or "(no answer)")
        if answer.unresolved:
            self.sig_note.emit("Couldn't find on screen: " + ", ".join(answer.unresolved))
        if answer.directives:
            self.sig_play.emit(answer.capture, answer.directives)
            clicks = [d for d in answer.directives if d.kind == "click" and d.xy]
            keys = [d for d in answer.directives if d.kind in ("type", "key")]
            if (clicks and answer.capture is not None) or keys:
                threading.Thread(target=self._act_later,
                                 args=(answer.capture, clicks[0] if clicks else None, keys, gen),
                                 daemon=True).start()
        stream.finish(fallback=answer.text)
        voice.join()
        self._finish(gen)

    def _on_mouse_click(self) -> None:
        """Any real click: dismiss the whiteboard unless it's on the board or on Days itself."""
        if self.overlay.scene.board is None:
            return
        if QApplication.activePopupWidget() is not None or QApplication.activeModalWidget() is not None:
            return                                   # a menu or dialog is open
        pos = QCursor.pos()
        for widget in (self.panel, self.notch):
            if widget is not None and widget.isVisible() and widget.frameGeometry().contains(pos):
                return                               # typing a follow-up keeps the board
        self.overlay.click_outside_board()

    def _on_board_cmd(self, cmd: str) -> None:
        board = self.overlay.scene.board
        if cmd == "close":
            self.overlay.close_board()
        elif board is None:
            self.sig_note.emit("There's no whiteboard open right now.")
        elif cmd == "pin":
            board.pinned = True
        elif cmd == "save":
            path = self.overlay.save_board()
            if path:
                board.pinned = True
                self.sig_note.emit(f"Saved: {path}")

    # -------------------------------------------------- permission & clicks
    def _ask_permission(self, what: str) -> bool:
        """Called from a worker thread; shows a dialog on the GUI thread and waits."""
        self._perm_event.clear()
        self._perm_answer = False
        self.sig_permission.emit(what)
        self._perm_event.wait(90)
        return self._perm_answer

    def _show_permission(self, what: str) -> None:
        from PyQt6.QtWidgets import QMessageBox

        box = QMessageBox(self.panel)
        box.setWindowTitle("Days")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(f"Send Claude a picture of {what}?")
        box.setInformativeText("Only that part of your screen is sent, once. "
                               "Everything else stays on this PC.")
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.Yes)
        box.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self._perm_answer = box.exec() == QMessageBox.StandardButton.Yes
        self._perm_event.set()

    def _act_later(self, capture, click, keys, gen: int) -> None:
        """Let the buddy fly over first, then click, then type, for real."""
        import time as _time

        from .overlay import MarkerAnim

        def cancelled() -> bool:
            return gen != self.generation or self.cancel.is_set()   # Esc or a new question

        try:
            if click is not None and capture is not None:
                _time.sleep(MarkerAnim.FLY + MarkerAnim.DRAW + 0.1)   # click once the loop is drawn
                if cancelled():
                    return
                x, y = capture.to_screen(*click.xy)
                self.clicks.ignore_for(0.6)        # Days' own click shouldn't close the board
                click_at(int(x), int(y))
                _time.sleep(0.35)                   # let the field take focus
            for d in keys:
                if cancelled():
                    return
                if d.kind == "type":
                    type_text(d.label)
                else:
                    press_key(d.label)
                _time.sleep(0.12)
        except Exception as exc:
            self.sig_note.emit(f"Couldn't click or type: {exc}")

    def _speak_stream(self, stream: SentenceStream, gen: int) -> None:
        """Speak sentences as they arrive, while the rest of the answer is still coming."""
        started = False
        while True:
            chunk = stream.out.get()
            if chunk is None:
                return
            if isinstance(chunk, tuple):            # ("board", json): draw it as we reach it
                if self._current(gen):
                    self.sig_board.emit(chunk[1])
                continue
            if not self.cfg.speak_answers or not self._current(gen):
                continue
            if not started:
                self.sig_state.emit("speaking")
                started = True
            for sentence in sentences(chunk):
                if not self._current(gen):
                    break
                try:
                    self.speaker.speak(sentence)
                except Exception as exc:
                    self.sig_note.emit(f"Voice failed: {exc}")
                    break

    def _run_agent(self, task: str, gen: int, cancel: threading.Event) -> None:
        if not task:
            self.sig_note.emit("Say what you want the agent to do, e.g. “agent, summarize my notes”.")
            self._finish(gen)
            return
        self.sig_note.emit(f"Agent started: {task}")
        if self.companion.use_claude():
            from .claude_brain import run_agent

            self.sig_status.emit("agent working (Claude)…")
            workspace = str(self.cfg.workspace_path())
            ok, summary = run_agent(self.companion.claude.exe, task, workspace, self.cfg.claude_model,
                                    [str(p) for p in self.cfg.read_roots()[1:]], cancel=cancel)
            if ok:
                summary += " "
                self.sig_note.emit(f"Agent files are in {workspace}")
        else:
            summary = self.agent.run(
                task, on_step=lambda s: self.sig_status.emit(f"agent {s}"), cancel=cancel).summary
        if gen != self.generation:
            return
        self.sig_reply.emit(summary.strip())
        self._speak(summary.strip(), gen)
        self._finish(gen)

    def _speak(self, text: str, gen: int) -> None:
        if not self.cfg.speak_answers or not text:
            return
        self.sig_state.emit("speaking")
        for sentence in sentences(text):
            if not self._current(gen):
                return
            try:
                self.speaker.speak(sentence)
            except Exception as exc:
                self.sig_note.emit(f"Voice failed: {exc}")
                return

    def _finish(self, gen: int) -> None:
        if gen == self.generation:
            self.working = False
            self.sig_state.emit("idle")
            self.sig_status.emit("ready" + self._usage_note())

    def _usage_note(self) -> str:
        if not self.companion.use_claude():
            return " · local" if self.cfg.private_mode or self.cfg.brain_provider == "local" else ""
        from .claude_brain import usage_today

        u = usage_today()
        if not u["questions"]:
            return ""
        return f" · Claude today: {u['questions']} questions, {u['tokens'] // 1000}k tokens"

    def _agent_screen(self) -> str:
        return self.companion.describe_screen(self.grabber.capture())

    # ---------------------------------------------------------- controls
    def on_escape(self) -> None:
        """Esc is pressed everywhere, so only react when we're actually doing something."""
        board = self.overlay.scene.board
        if (self.recording or self.working or self.overlay.scene.busy
                or (board is not None and not board.pinned)):
            self.stop_everything()

    def stop_everything(self, quiet: bool = False) -> None:
        self.cancel.set()
        self.generation += 1
        self.working = False
        self.speaker.stop()
        self.overlay.clear(keep_board=quiet)    # a new question keeps the board until it draws
        if self.recording:
            self.recording = False
            self.recorder.stop()
        self._apply_state("idle")
        if not quiet:
            self._apply_status("stopped")

    # ------------------------------------------------------ windows & status
    def _apply_status(self, text: str) -> None:
        self.panel.set_status(text)
        if self.notch:
            self.notch.set_text(text)

    def _apply_state(self, state: str) -> None:
        self.overlay.set_state(state)
        if self.notch:
            self.notch.set_state(state)

    def toggle_panel(self) -> None:
        if self.panel.isVisible():
            self.panel.hide()
            return
        if self.notch and self.notch.isVisible():
            geo = self.notch.geometry()
            x = geo.center().x() - self.panel.width() // 2
            y = geo.bottom() + 10
            screen = QApplication.primaryScreen().availableGeometry()
            x = max(screen.left() + 8, min(x, screen.right() - self.panel.width() - 8))
            self.panel.move(x, y)
        self.panel.show()
        self.panel.raise_()
        self.panel.activateWindow()
        self.panel.input.setFocus()

    def open_config_file(self) -> None:
        path = config_path()
        if not path.exists():
            save_config(self.cfg, path)
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            self.sig_note.emit(f"Open this file to edit settings: {path} ({exc})")

    def open_settings(self) -> None:
        try:
            installed = self.client.list_models() if self.client.is_up() else []
        except Exception:
            installed = []
        dialog = SettingsDialog(self.cfg, installed, self.open_config_file, self.panel)
        if dialog.exec():
            dialog.apply()
            save_config(self.cfg)
            self._apply_live_settings()
            self.sig_note.emit("Settings saved. Look, hotkey, speech model and the status pill "
                               "need a restart of Days.")

    def _apply_live_settings(self) -> None:
        scene = self.overlay.scene
        scene.accent = QColor(self.cfg.buddy_color)
        scene.hold = self.cfg.point_hold_seconds
        scene.show_buddy = self.cfg.show_buddy
        if self.notch:
            self.notch.accent = QColor(self.cfg.buddy_color)
            self.notch.update()
        # voice
        voice = getattr(self.speaker, "voice_name", None)
        if voice is not None and voice != self.cfg.kokoro_voice:
            self.speaker.stop()
            self.speaker, self.speaker_note = make_speaker(self.cfg.tts_engine, self.cfg.piper_voice,
                                                           kokoro_opts(self.cfg))
        # brain
        brain = self.companion.claude
        if self.cfg.brain_provider == "claude" and brain is None:
            threading.Thread(target=self._start_claude, daemon=True).start()
        elif brain is not None and brain.chat.model != self.cfg.claude_model:
            brain.chat.model = self.cfg.claude_model
            brain.chat.reset()                      # next question starts with the new model

    def quit(self) -> None:
        self.stop_everything(quiet=True)
        self.hotkeys.stop()
        self.clicks.stop()
        if self.companion.claude:
            self.companion.claude.close()
        self.overlay.shutdown()
        if self.notch:
            self.notch.hide()
        self.tray.hide()
        self.app.quit()


def run() -> int:
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("Days")
    cfg = load_config()
    controller = Controller(cfg, app)
    controller.start()
    return app.exec()
