"""Hold-to-talk hotkey.  The tracker is plain logic; pynput is only the source of events."""
from __future__ import annotations

from typing import Callable

ALIASES = {
    "control": "ctrl", "ctrl_l": "ctrl", "ctrl_r": "ctrl",
    "alt_l": "alt", "alt_r": "alt", "alt_gr": "alt",
    "shift_l": "shift", "shift_r": "shift",
    "cmd": "win", "cmd_l": "win", "cmd_r": "win", "super": "win", "windows": "win",
    "escape": "esc",
}


def canon(name: str) -> str:
    name = name.strip().lower()
    return ALIASES.get(name, name)


def parse_combo(combo: str) -> frozenset[str]:
    keys = frozenset(canon(p) for p in combo.replace(" ", "").split("+") if p)
    if not keys:
        raise ValueError("hotkey is empty")
    return keys


class ComboTracker:
    """Turns raw key press/release events into 'down' / 'up' for a combo."""

    def __init__(self, combo: str):
        self.combo = parse_combo(combo)
        self.held: set[str] = set()
        self.active = False

    def press(self, key: str) -> str | None:
        self.held.add(canon(key))
        if not self.active and self.combo <= self.held:
            self.active = True
            return "down"
        return None

    def release(self, key: str) -> str | None:
        self.held.discard(canon(key))
        if self.active and not self.combo <= self.held:
            self.active = False
            return "up"
        return None


def _key_name(key) -> str | None:
    name = getattr(key, "name", None)
    if name:
        return name
    char = getattr(key, "char", None)
    return char.lower() if char else None


class HotkeyListener:
    def __init__(self, combo: str, stop_key: str, on_down: Callable[[], None],
                 on_up: Callable[[], None], on_stop: Callable[[], None]):
        self.tracker = ComboTracker(combo)
        self.stop_key = canon(stop_key) if stop_key else ""
        self.on_down, self.on_up, self.on_stop = on_down, on_up, on_stop
        self._listener = None

    def start(self) -> None:
        from pynput import keyboard

        def pressed(key):
            name = _key_name(key)
            if not name:
                return
            if self.stop_key and canon(name) == self.stop_key:
                self.on_stop()
            if self.tracker.press(name) == "down":
                self.on_down()

        def released(key):
            name = _key_name(key)
            if name and self.tracker.release(name) == "up":
                self.on_up()

        self._listener = keyboard.Listener(on_press=pressed, on_release=released)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        if self._listener:
            self._listener.stop()


class ClickWatcher:
    """Reports real mouse clicks anywhere on screen (used to dismiss the whiteboard).

    Clicks Days makes itself are ignored: `ignore_for(seconds)` mutes the watcher briefly.
    """

    def __init__(self, on_click: Callable[[], None]):
        import time

        self._time = time
        self.on_click = on_click
        self._mute_until = 0.0
        self._listener = None

    def ignore_for(self, seconds: float) -> None:
        self._mute_until = self._time.monotonic() + seconds

    def start(self) -> None:
        from pynput import mouse

        def clicked(x, y, button, pressed, *extra):
            injected = bool(extra[0]) if extra else False
            if pressed and not injected and self._time.monotonic() >= self._mute_until:
                self.on_click()

        self._listener = mouse.Listener(on_click=clicked)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        if self._listener:
            self._listener.stop()
