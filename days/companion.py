"""The brain loop: screen -> description -> answer -> pointing coordinates."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable

from .config import Config
from .llm import OllamaClient
from .pointing import (Directive, inside, normalize_target, parse_directives,
                       parse_grounding, shapes_to_strokes)
from .screen import Capture

SCREEN_DESCRIBE_PROMPT = (
    "You are the eyes for another assistant that cannot see the screen. "
    "Describe this screenshot for it in under 90 words: which app and window is open, "
    "the main areas, and the visible labels of the important buttons, menus, tabs, fields and icons "
    "(including taskbar icons). Quote labels exactly as written. Use short phrases, not full sentences. "
    "Do not answer any question, do not give advice, and do not repeat the user's question."
)

PRIVACY_RULE = (
    " Never copy personal information: write [private] instead of email addresses, phone numbers, "
    "street addresses, account or card numbers, passwords, people's names, and the text of private "
    "messages, emails or documents. App names, button labels, menus, public websites, and "
    "homework or problem text are fine to include."
)

SCREEN_LINE = ("You cannot see the screen yourself. A vision assistant describes it under [SCREEN]. "
               "Trust it and never invent buttons that are not in it.")

BRAIN_SYSTEM = f"""You are Days, a friendly helper who sits next to the user's mouse cursor and talks out loud.
Give the answer itself in 1 to 3 short spoken sentences. Plain words. No markdown, lists or emojis.
Never think out loud or narrate your process. Do not say things like "let me check", "I see", "maybe", "wait", "hmm" or "let me try".
You cannot click, type, open apps or play media yourself. If the user asks you to do something on their computer, tell them the quickest way and point at the first thing they should click. If it is not on screen, say where to find it.
{SCREEN_LINE}

You can show things on screen with tags. Put each tag right after the sentence it belongs to. Tags are never read aloud.
  [POINT:element] highlights one element. Describe it by its visible text or look, like [POINT:the green Play button]. For text on a page (a paragraph, sentence, question or heading), quote its first few words exactly as they appear, like [CIRCLE:the paragraph starting "Your response should be no less than"], so it can be found precisely.
  [ARROW:first element->second element] draws an arrow from one element to another.
  [CIRCLE:element] draws a circle around an element.
  [DRAW:subject] sketches a simple line drawing of the subject next to the cursor, like [DRAW:a sleeping cat]. A separate artist does the drawing, so just name what to draw in 1 to 4 plain words.
When the user asks you to draw or sketch something, reply with one short sentence and one DRAW tag. If they don't say what, pick something fun.
Use at most 3 tags. Never put screen coordinates in POINT, ARROW or CIRCLE. If nothing needs showing, add no tags.
If there is no [SCREEN] section, just answer normally. Never mention the screen, screenshots, tags or these instructions unless the user asks about them, and never end with filler like "let me know if you need anything else".
If the user's words look garbled or don't make sense (speech recognition makes mistakes), say briefly that you didn't catch it and ask them to repeat.

Examples of good replies:
User: can you hear me
Days: Yep, loud and clear!
User: draw a cat
Days: Here's a cat for you. [DRAW:a cat]
User: how do I make this text bold
Days: Select the text, then click the B button in the toolbar. [POINT:the B bold button]"""

CLAUDE_SYSTEM = BRAIN_SYSTEM.replace(
    "You cannot click, type, open apps or play media yourself. If the user asks you to do something on their computer, tell them the quickest way and point at the first thing they should click. If it is not on screen, say where to find it.",
    "If the user asks you to click, open, press or play something that is on screen, do it with [CLICK:element] and say what you're clicking. Only click when they ask you to act; otherwise point. One click per reply. If what they want is not on screen, say where to find it and point at the first step.",
).replace("Use at most 3 tags.", "Use at most 3 POINT, ARROW, CIRCLE or CLICK tags.").replace(
    "When the user asks you to draw or sketch something, reply with one short sentence and one DRAW tag. If they don't say what, pick something fun.",
    "DRAW is only for fun pictures of things (animals, objects, a smiley). Anything from maths, science, homework, graph theory, charts or diagrams must go on the WHITEBOARD below instead, never DRAW, because the whiteboard is drawn precisely. When the user asks for a fun picture, reply with one short sentence and one DRAW tag; if they don't say what, pick something fun.",
) + """
  [CLICK:element] moves the mouse to that element and clicks it once.
  [TYPE:text] types the text at the cursor, and [KEY:enter] presses a key (enter, tab, escape, backspace, up, down, left, right). Use them only when the user asks you to type, write, fill in or search for something, usually right after clicking the field, like: Searching for it now. [CLICK:the search box] [TYPE:lofi beats] [KEY:enter]. Never type passwords, card numbers or other private details.
  [LOOK:what] asks to see an exact picture of part of the screen (a graph, photo, diagram or formula) when the text description isn't enough. The user is asked for permission first. Write only one short sentence before it, like "Let me take a closer look at that graph." Then stop; you'll get the image in the next message.

WHITEBOARD: when explaining maths, statistics, science, data or any idea that a picture makes clearer, draw on a whiteboard that appears beside the user's work. Write a drawing as JSON inside <draw>...</draw>, placed right BEFORE the sentence that talks about it, so it appears as you say it. Build the explanation step by step: a short sentence, a drawing, another sentence, another drawing. For explanations you may use up to 8 short sentences.
The board is 100 wide and 75 tall, (0,0) top-left, y downward. Leave a margin of about 4. Each <draw> holds one element or a list of them:
  {"text": "z = (181 - 165) / 8 = 2", "at": [x, y], "size": "s|m|l", "color": "...", "align": "left|center|right"}
  {"graph": {"at": [x, y, w, h], "x": [min, max], "y": [min, max], "x_label": "...", "y_label": "...", "title": "...",
             "plots": [{"f": "normal(x, 165, 8)", "shade": [181, 200], "label": "..."}],
             "bars": [[x, height, "label"], ...], "points": [[x, y], ...], "line": [[x1, y1], [x2, y2]],
             "vlines": [{"x": 181, "label": "181 cm"}], "ticks_x": [...]}}
     "y" is optional (fits the data). f uses x with + - * / ^, sqrt, exp, log, sin, cos, abs, pi, e and normal(x, mean, sd) for a bell curve.
  {"table": {"at": [x, y], "rows": [["header", "header"], ["cell", "cell"]]}}
  {"arrow": [x1, y1, x2, y2], "label": "..."}   {"line": [x1, y1, x2, y2], "dashed": true}
  {"rect": [x, y, w, h], "label": "...", "fill": true}   {"circle": [cx, cy, r], "label": "...", "fill": true}
  {"poly": [[x, y], ...]}   {"curve": [[x, y], ...]}   {"clear": true} wipes the board.
  {"network": {"at": [x, y, w, h], "title": "...", "label": "...", ...}} draws graph-theory graphs (dots joined by lines), laid out for you:
     complete graph K5: {"nodes": ["1","2","3","4","5"], "complete": true}   (placed on a circle)
     complete bipartite K4,2: {"parts": [["a1","a2","a3","a4"], ["b1","b2"]], "complete": true}   (two columns)
     any graph: {"nodes": [...], "edges": [["1","2"], ["2","3"]], "directed": true}; "highlight": ["1"] colours some vertices.
     To show several graphs, give each its own "at" box side by side, e.g. [4, 8, 44, 50] and [52, 8, 44, 50].
Colors: accent (the main one), ink, red, green, orange, purple, blue, gray.
Keep text short so it fits (size m holds about 40 characters across the whole board). Don't overlap things: plan where each piece goes. A typical layout is a graph on the top 45 and the working underneath.
Never read the JSON aloud or describe the coordinates. Use the whiteboard only when it helps, not for simple questions.

Examples:
User: draw K4,2
Days: K four two has four dots on one side and two on the other, with every left dot joined to every right dot. <draw>{"network": {"at": [20, 8, 60, 50], "parts": [["1","2","3","4"], ["a","b"]], "complete": true, "label": "K4,2: 8 edges"}}</draw> That's four times two, so eight edges.

User: help me with this stats problem
Days: The heights are a bell curve centred on 165 centimetres. <draw>{"graph": {"at": [8, 6, 86, 40], "x": [133, 197], "ticks_x": [141, 149, 157, 165, 173, 181, 189], "plots": [{"f": "normal(x, 165, 8)"}], "x_label": "height (cm)"}}</draw> We want the part taller than 181. <draw>[{"graph": {"at": [8, 6, 86, 40], "x": [133, 197], "plots": [{"f": "normal(x, 165, 8)", "shade": [181, 197], "shade_color": "orange"}], "vlines": [{"x": 181, "label": "181"}], "ticks_x": []}}]</draw> First turn 181 into a z score: 181 minus 165, divided by 8, is 2. <draw>{"text": "z = (181 - 165) / 8 = 2", "at": [8, 56], "size": "m"}</draw> Two standard deviations above the mean leaves about 2.3 percent. <draw>{"text": "P(Z > 2) = 0.0228 = about 2.3%", "at": [8, 65], "size": "m", "color": "accent"}</draw>

More about how you work:
- The conversation continues across messages, so "it", "that one" or "click it" refer to what you just talked about or pointed at.
- The [SCREEN] description is written by a small local vision model on the user's PC, so their screenshot stays private. Parts may be replaced with [private]; don't ask about those. If the description is missing something you need, say what you can't make out and ask the user to describe or zoom in.
- A message without [SCREEN] means the screen wasn't needed or isn't shared. Answer from the conversation and general knowledge.
- Your replies are spoken aloud by a text-to-speech voice, so keep them short and natural. Spell out symbols in words when it reads better ("two times x", "about 2.3 percent")."""

FAST_SYSTEM = BRAIN_SYSTEM.replace(
    SCREEN_LINE,
    "You can see the screenshot the user attached. Only point at things that are really visible.",
)

SKETCH_PROMPT = """You make simple, recognisable line drawings out of basic shapes, like a children's book doodle.
Canvas: 0 to 100 on both axes, x to the right, y downward. Fill most of the canvas, centred.
Reply with only JSON: {{"shapes": [ ... ]}} using 4 to 16 of these shapes:
  {{"circle": [cx, cy, r]}}
  {{"ellipse": [cx, cy, rx, ry]}}
  {{"arc": [cx, cy, r, start_degrees, end_degrees]}}   (0 = right, 90 = down)
  {{"line": [x1, y1, x2, y2]}}
  {{"poly": [[x, y], [x, y], ...]}}    straight segments, repeat the first point to close
  {{"curve": [[x, y], [x, y], ...]}}   a smooth curve through 3 to 8 points
Build the main body first, then the parts that make it recognisable (ears, wheels, windows, leaves).
Example, a snowman: {{"shapes": [{{"circle": [50, 72, 20]}}, {{"circle": [50, 38, 14]}}, {{"circle": [45, 34, 1.5]}}, {{"circle": [55, 34, 1.5]}}, {{"poly": [[50, 39], [60, 41], [50, 42]]}}, {{"arc": [50, 40, 7, 30, 150]}}, {{"line": [30, 62, 14, 50]}}, {{"line": [70, 62, 86, 50]}}]}}
Now draw: {subject}"""

BOX_PROMPT = (
    'Find this in the screenshot: "{label}".\n'
    'Reply with only JSON like {{"bbox_2d": [x1, y1, x2, y2]}} giving a box around all of it. '
    "If it is not visible reply {{\"bbox_2d\": null}}."
)

_ACT_WORDS = re.compile(r"\b(click|open|press|tap|hit|select|play|pause|launch|start|close|"
                        r"go to|choose|pick|check|uncheck|do it|go ahead|yes|type|write|enter|"
                        r"fill|search for|look up)\b", re.IGNORECASE)
_DRAW_BLOCK = re.compile(r"<draw>.*?(?:</draw>|$)", re.DOTALL)

GROUND_PROMPT = (
    'Locate this UI element in the screenshot: "{label}".\n'
    'Reply with only JSON like {{"point_2d": [x, y]}} giving the pixel coordinates of its centre '
    "in this image. If it is not visible reply {{\"point_2d\": null}}."
)


@dataclass
class Resolved:
    kind: str
    label: str = ""
    label2: str = ""
    xy: tuple[float, float] | None = None     # image coordinates
    xy2: tuple[float, float] | None = None
    box: tuple | None = None
    box2: tuple | None = None
    strokes: list | None = None


@dataclass
class Answer:
    text: str
    directives: list[Resolved] = field(default_factory=list)
    capture: Capture | None = None
    raw: str = ""
    seconds: dict = field(default_factory=dict)
    unresolved: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    brain: str = "local"


_SCREEN_WORDS = set("""this that these those here there screen it its click open where button page
window app tab see look show find problem question error select menu icon highlight circle point read
explain graph chart table answer solve homework file folder settings type box link image picture
photo video song spotify chrome browser close save""".split())
_SCRUB = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[private]"),                       # emails
    (re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{8,}\d)(?!\d)"), "[private]"),        # phone / long numbers
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[private]"),                        # card numbers
]


def needs_screen(question: str) -> bool:
    """Cheap guess whether answering needs a look at the screen."""
    words = re.findall(r"[a-z']+", question.lower())
    if not words:
        return False
    if any(w.strip("'") in _SCREEN_WORDS or w in ("what's", "whats", "how's") for w in words):
        return True
    return len(words) > 6


def scrub(text: str) -> str:
    for pattern, repl in _SCRUB:
        text = pattern.sub(repl, text)
    return text


class Companion:
    def __init__(self, cfg: Config, client: OllamaClient, grabber, history_turns: int = 6,
                 claude=None):
        self.cfg = cfg
        self.client = client
        self.grabber = grabber
        self.history: list[dict] = []
        self.history_turns = history_turns
        self.claude = claude            # ClaudeBrain or None
        self.ask_permission = None      # callback(what) -> bool, set by the app
        self._last_capture = None
        self._screen_last_turn = False

    def reset(self) -> None:
        self.history.clear()
        if self.claude:
            self.claude.reset()

    def use_claude(self) -> bool:
        return (bool(self.claude) and self.cfg.brain_provider == "claude"
                and not self.cfg.private_mode and self.claude.available)

    # ------------------------------------------------------------------
    def describe_screen(self, capture: Capture, question: str = "", private: bool = False) -> str:
        prompt = SCREEN_DESCRIBE_PROMPT
        if question:
            prompt += f' The user is asking: "{question}". Focus on what is relevant to that. ' \
                      "If they are working on a problem or question, copy its full text exactly " \
                      "(this may go over the word limit)."
        if private:
            prompt += PRIVACY_RULE
        text = self.client.chat(
            self.cfg.vision_model,
            [{"role": "user", "content": prompt}],
            images=[capture.png_b64],
            num_ctx=self.cfg.num_ctx,
            temperature=0.1,
            think=False,
            max_tokens=450,
        )
        return scrub(text) if private else text

    def find_box(self, capture: Capture, label: str):
        """Bounding box (image px) around something on screen, or None."""
        reply = self.client.chat(
            self.cfg.grounding_model,
            [{"role": "user", "content": BOX_PROMPT.format(label=label)}],
            images=[capture.png_b64], num_ctx=self.cfg.num_ctx, temperature=0.0,
            think=False, max_tokens=200,
        )
        target = parse_grounding(reply)
        if target is None or not target.box:
            return None
        target = normalize_target(target, capture.image_w, capture.image_h, self.cfg.grounding_coords)
        return target.box

    def _look(self, what, capture, use_screen, status, on_token, should_stop, notes, seconds):
        """Send Claude a crop of `what` if the user allows it. Returns Claude's follow-up reply."""
        from .claude_brain import ClaudeError

        self._last_capture = None
        if not use_screen:
            return None
        if capture is None:
            # Take the picture now, BEFORE the permission popup appears; otherwise the
            # screenshot catches the popup instead of the thing Claude wants to see.
            capture = self.grabber.capture()
        policy = self.cfg.image_sharing
        allowed = policy == "always" or (policy == "ask" and self.ask_permission is not None
                                         and self.ask_permission(what))
        try:
            if not allowed:
                reason = "isn't allowed in settings" if policy == "never" else "was declined"
                notes.append(f"Didn't send the image of {what}.")
                return self.claude.chat.ask(
                    f"(Sharing the image of {what} {reason}. Answer as well as you can from the "
                    "description, in one or two sentences.)", on_text=on_token, should_stop=should_stop)
            status("looking closer")
            t = time.monotonic()
            self._last_capture = capture
            box = self.find_box(capture, what)
            crop = capture.crop_png_b64(box) if box else None
            seconds["crop"] = time.monotonic() - t
            if not crop:
                notes.append(f"Couldn't find {what} on screen to send.")
                return self.claude.chat.ask(
                    f"(Days couldn't find {what} on screen. Answer from the description, or ask the "
                    "user to scroll it into view.)", on_text=on_token, should_stop=should_stop)
            status("thinking")
            notes.append(f"Sent Claude an image of {what} only.")
            content = [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": crop}},
                {"type": "text", "text": f"Here is the image of {what}. Now answer the user's question."},
            ]
            return self.claude.chat.ask(content, on_text=on_token, should_stop=should_stop)
        except ClaudeError as exc:
            notes.append(f"Claude couldn't look at the image ({exc}).")
            return None

    def ground(self, capture: Capture, label: str):
        """Return a Target (image px, with a box around the whole element when possible), or None.

        Asking for a box rather than a point means a paragraph gets circled as a paragraph,
        not as one spot in its middle.
        """
        target = None
        for prompt in (BOX_PROMPT, GROUND_PROMPT):          # box first, single point as a fallback
            reply = self.client.chat(
                self.cfg.grounding_model,
                [{"role": "user", "content": prompt.format(label=label)}],
                images=[capture.png_b64],
                num_ctx=self.cfg.num_ctx,
                temperature=0.0,
                think=False,
                max_tokens=200,
            )
            target = parse_grounding(reply)
            if target is not None:
                break
        if target is None:
            return None
        target = normalize_target(target, capture.image_w, capture.image_h, self.cfg.grounding_coords)
        if not inside(target, capture.image_w, capture.image_h):
            return None
        return target

    def sketch(self, subject: str) -> list:
        """Line-art strokes on a 0-100 grid: a real doodle if we have one, else Claude, else local."""
        subject = subject or "a smiling face"
        from .doodles import find_doodle

        found = find_doodle(subject)          # real human doodle, if we have the category
        if found:
            return found[1]
        if self.use_claude():
            try:
                strokes = shapes_to_strokes(self.claude.artist.ask(f"Now draw: {subject}"))
                if strokes:
                    return strokes
            except Exception:
                pass
        reply = self.client.chat(
            self.cfg.sketch_model or self.cfg.brain_model,
            [{"role": "user", "content": SKETCH_PROMPT.format(subject=subject)}],
            num_ctx=self.cfg.num_ctx, think=self.cfg.sketch_think, temperature=0.4,
            max_tokens=4000 if self.cfg.sketch_think else 1600,
        )
        return shapes_to_strokes(reply)

    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        *,
        use_screen: bool = True,
        on_status: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Answer:
        status = on_status or (lambda s: None)
        seconds: dict = {}
        capture: Capture | None = None
        notes: list[str] = []
        brain = "local"
        raw = None

        if self.use_claude():
            # Qwen looks (locally, with private details removed), Claude thinks.
            from .claude_brain import ClaudeError

            description = ""
            # Short follow-ups ("try again", "and the next one?") keep looking if the last one did.
            wants_screen = needs_screen(question) or (self._screen_last_turn and len(question.split()) <= 6)
            self._screen_last_turn = use_screen and wants_screen
            if use_screen and wants_screen:
                status("looking at your screen")
                t = time.monotonic()
                capture = self.grabber.capture()
                try:
                    description = self.describe_screen(capture, question, private=self.cfg.redact_private)
                except Exception as exc:          # Ollama down: Claude can still answer without eyes
                    description = ""
                    capture = None
                    notes.append(f"Couldn't read the screen locally ({exc}).")
                seconds["describe"] = time.monotonic() - t
            content = f"[SCREEN]\n{description}\n[/SCREEN]\n\n{question}" if description else question
            status("thinking")
            t = time.monotonic()
            try:
                raw = self.claude.chat.ask(content, on_text=on_token, should_stop=should_stop)
                brain = "claude"
            except ClaudeError as exc:
                if exc.limit:
                    self.claude.note_limit()
                    notes.append("Claude hit a usage limit, so Days is using the local model for a while.")
                else:
                    notes.append(f"Claude unavailable ({exc}); using the local model.")
            seconds["answer"] = time.monotonic() - t

        if raw is None:
            description = ""
            if use_screen and capture is None:
                status("looking at your screen")
                t = time.monotonic()
                capture = self.grabber.capture()
                seconds["capture"] = time.monotonic() - t
            if use_screen and not self.cfg.fast_mode:
                t = time.monotonic()
                description = self.describe_screen(capture, question)
                seconds["describe"] = time.monotonic() - t

            status("thinking")
            t = time.monotonic()
            messages = self._build_messages(question, description, fast=use_screen and self.cfg.fast_mode)
            if use_screen and self.cfg.fast_mode:
                raw = self.client.chat(
                    self.cfg.vision_model, messages, images=[capture.png_b64],
                    num_ctx=self.cfg.num_ctx, think=self.cfg.brain_think,
                    on_token=on_token, should_stop=should_stop,
                )
            else:
                raw = self.client.chat(
                    self.cfg.brain_model, messages, num_ctx=self.cfg.num_ctx,
                    think=self.cfg.brain_think, on_token=on_token, should_stop=should_stop,
                )
            seconds["answer"] = time.monotonic() - t

        text, directives = parse_directives(_DRAW_BLOCK.sub(" ", raw))

        # Claude asked to see part of the screen: crop it and send it, with permission.
        looks = [d for d in directives if d.kind == "look"]
        directives = [d for d in directives if d.kind != "look"]
        if looks and brain == "claude":
            extra = self._look(looks[0].label, capture, use_screen, status, on_token, should_stop,
                               notes, seconds)
            if extra is not None:
                more_text, more = parse_directives(_DRAW_BLOCK.sub(" ", extra))
                raw += "\n" + extra
                text = (text + " " + more_text).strip()
                directives += [d for d in more if d.kind != "look"]
                capture = self._last_capture or capture

        # Clicks only happen when the user actually asked Days to do something.
        allow_click = self.cfg.allow_clicks and bool(_ACT_WORDS.search(question))
        for d in directives:
            if d.kind == "click" and not allow_click:
                d.kind = "point"
        resolved: list[Resolved] = []
        unresolved: list[str] = []

        # Typing and key presses: same rule as clicks; they run after any click.
        keyboard = [d for d in directives if d.kind in ("type", "key")]
        directives = [d for d in directives if d.kind not in ("type", "key")]
        if keyboard and allow_click:
            resolved.extend(Resolved(d.kind, d.label) for d in keyboard)

        for d in directives:
            if d.kind == "draw":
                if not d.strokes:
                    status("sketching")
                    t = time.monotonic()
                    d.strokes = self.sketch(d.label)
                    seconds["sketch"] = time.monotonic() - t
                if d.strokes:
                    resolved.append(Resolved("draw", d.label, strokes=d.strokes))
                    if not text.strip():
                        text = f"Here's {d.label or 'a little doodle'}."
                else:
                    unresolved.append(f"drawing of {d.label}")
        directives = [d for d in directives if d.kind != "draw"]

        if capture is None and directives and use_screen:
            capture = self.grabber.capture()          # the answer wants to point after all

        if capture is not None and directives and not self.client.is_up():
            unresolved.extend(d.label for d in directives)
            directives = []                           # can't locate things without Ollama

        if capture is not None and directives:
            status("finding it on screen")
            t = time.monotonic()
            cache: dict[str, object] = {}

            def locate(label: str):
                if not label:
                    return None
                if label not in cache:
                    cache[label] = self.ground(capture, label)
                return cache[label]

            for d in directives[: self.cfg.max_points_per_answer]:
                resolved_d = self._resolve(d, locate, capture, unresolved)
                if resolved_d:
                    resolved.append(resolved_d)
            seconds["ground"] = time.monotonic() - t

        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": text})
        del self.history[: max(0, len(self.history) - self.history_turns * 2)]
        return Answer(text=text, directives=resolved, capture=capture, raw=raw,
                      seconds=seconds, unresolved=unresolved, notes=notes, brain=brain)

    # ------------------------------------------------------------------
    def _build_messages(self, question: str, description: str, fast: bool) -> list[dict]:
        system = FAST_SYSTEM if fast else BRAIN_SYSTEM
        messages = [{"role": "system", "content": system}, *self.history]
        content = question
        if description:
            content = f"[SCREEN]\n{description}\n[/SCREEN]\n\n{question}"
        messages.append({"role": "user", "content": content})
        return messages

    @staticmethod
    def _resolve(d: Directive, locate, capture: Capture, unresolved: list[str]) -> Resolved | None:
        def pt(label, given):
            if given is not None:
                return given, None
            target = locate(label)
            if target is None:
                unresolved.append(label)
                return None, None
            return (target.x, target.y), target.box

        if d.kind in ("point", "circle", "click"):
            xy, box = pt(d.label, d.xy)
            if xy is None:
                return None
            return Resolved(d.kind, d.label, xy=xy, box=box)
        xy1, box1 = pt(d.label, d.xy)
        xy2, box2 = pt(d.label2, d.xy2)
        if xy1 is None or xy2 is None:
            return None
        return Resolved("arrow", d.label, d.label2, xy=xy1, xy2=xy2, box=box1, box2=box2)
