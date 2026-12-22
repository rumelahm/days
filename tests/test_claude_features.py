"""Tests for the Claude brain, whiteboard, privacy, drawing and click/type features (no network)."""
import json
import math

from days.app import SentenceStream
from days.audio import clean_for_speech, sentences
from days.board import compile_expr, parse_board
from days.claude_brain import _version_key
from days.companion import _ACT_WORDS, _DRAW_BLOCK, needs_screen, scrub
from days.doodles import match_category, to_grid
from days.pointing import parse_directives, shapes_to_strokes


def drain(stream):
    out = []
    while True:
        item = stream.out.get(timeout=1)
        if item is None:
            return out
        out.append(item)


# ---------------------------------------------------------------- speech
def test_clean_for_speech_drops_emojis_and_markdown():
    text = "Sure thing! 😊 The **Save** button — top left. 👉 [Docs](http://x.y) `code`"
    assert clean_for_speech(text) == "Sure thing! The Save button, top left. Docs code"


def test_sentences_skip_emoji_only_parts():
    assert sentences("Done! 🎉 🎉. Next step.") == ["Done!", "Next step."]


def test_sentence_stream_hides_tags_and_streams_whole_sentences():
    s = SentenceStream()
    for piece in ["Click the ", "Spotify icon. [POI", "NT:the green icon] Then press", " play! Done"]:
        s.feed(piece)
    s.finish()
    assert drain(s) == ["Click the Spotify icon.", "Then press play!", "Done"]


def test_sentence_stream_orders_drawings_between_sentences():
    s = SentenceStream()
    reply = ('It is a bell curve. <draw>{"text": "a", "at": [1, 1]}</draw> Now the z score. '
             '<draw>{"text": "z", "at": [1, 9]}</draw> Done.')
    for i in range(0, len(reply), 7):                     # arrive in small chunks
        s.feed(reply[i:i + 7])
    s.finish()
    items = drain(s)
    kinds = ["board" if isinstance(x, tuple) else "say" for x in items]
    assert kinds == ["say", "board", "say", "board", "say"]
    assert json.loads(items[1][1])["text"] == "a"


def test_sentence_stream_falls_back_to_full_text():
    s = SentenceStream()
    s.finish(fallback="Here's a cat.")
    assert drain(s) == ["Here's a cat."]


# ---------------------------------------------------------------- privacy & routing
def test_scrub_removes_contact_and_card_details():
    out = scrub("mail jo.smith@gmail.com or call 555-123-4567, card 4111 1111 1111 1111")
    assert "gmail" not in out and "555" not in out and "4111" not in out
    assert out.count("[private]") == 3


def test_needs_screen_guesses():
    assert not needs_screen("hello")
    assert not needs_screen("can you hear me")
    assert needs_screen("open spotify")
    assert needs_screen("yeah click it")


def test_clicks_need_an_action_word():
    assert _ACT_WORDS.search("open spotify")
    assert _ACT_WORDS.search("search for lofi beats")
    assert not _ACT_WORDS.search("where is spotify")


def test_draw_blocks_are_removed_from_displayed_text():
    raw = 'Here. <draw>{"text": "x", "at": [1, 1]}</draw> Next [POINT:the box] <draw>{"unfinished'
    text, ds = parse_directives(_DRAW_BLOCK.sub(" ", raw))
    assert "draw" not in text and "{" not in text
    assert [d.kind for d in ds] == ["point"]


def test_new_tags_parse():
    _, ds = parse_directives("Searching. [CLICK:the search box] [TYPE:lofi beats] [KEY:enter] "
                             "[LOOK:the chart] [CIRCLE:the total]")
    assert [(d.kind, d.label) for d in ds] == [
        ("click", "the search box"), ("type", "lofi beats"), ("key", "enter"),
        ("look", "the chart"), ("circle", "the total")]


# ---------------------------------------------------------------- whiteboard
def test_safe_expressions():
    f = compile_expr("normal(x, 165, 8)")
    assert math.isclose(f(165), 1 / (8 * math.sqrt(2 * math.pi)))
    assert compile_expr("y = 2x^2 + 1")(3) == 19
    for bad in ("__import__('os')", "x.__class__", "open('f')", "[1,2]"):
        try:
            compile_expr(bad)
        except Exception:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_board_graph_with_shading_and_text():
    payload = json.dumps([
        {"graph": {"at": [8, 6, 86, 40], "x": [133, 197],
                   "plots": [{"f": "normal(x, 165, 8)", "shade": [181, 197]}],
                   "vlines": [{"x": 181, "label": "181"}]}},
        {"text": "z = 2", "at": [8, 56], "color": "accent"}])
    clear, groups = parse_board(payload)
    assert not clear and len(groups) == 2
    kinds = [m.kind for m in groups[0]]
    assert "fill" in kinds and kinds.count("stroke") >= 3
    assert groups[1][0].text == "z = 2" and groups[1][0].color == "accent"


def test_board_tolerates_bad_input():
    assert parse_board("not json") == (False, [])
    clear, groups = parse_board('{"clear": true}, {"rect": [1, 1, 10, 10], "label": "box"}')
    assert clear and len(groups) == 1
    assert parse_board('{"graph": {"plots": [{"f": "__import__(1)"}]}}')[1]   # bad plot skipped, axes kept


def test_board_table_and_arrow():
    _, groups = parse_board(json.dumps([{"table": {"at": [5, 5], "rows": [["x", "y"], ["1", "2"]]}},
                                        {"arrow": [10, 10, 50, 10], "label": "next"}]))
    assert sum(m.kind == "text" for m in groups[0]) == 4
    assert any(m.text == "next" for m in groups[1])


def test_network_complete_bipartite_edge_count():
    _, groups = parse_board(json.dumps({"network": {"parts": [["1", "2", "3", "4"], ["a", "b"]],
                                                    "complete": True}}))
    edges = [m for m in groups[0] if m.kind == "stroke" and len(m.points) == 2]
    assert len(edges) == 8                                   # K4,2 has 4 x 2 edges


def test_network_complete_graph_and_explicit_edges():
    _, g1 = parse_board(json.dumps({"network": {"nodes": ["1", "2", "3", "4", "5"], "complete": True}}))
    assert sum(m.kind == "stroke" and len(m.points) == 2 for m in g1[0]) == 10   # K5
    _, g2 = parse_board(json.dumps({"network": {"nodes": ["a", "b", "c"], "edges": [["a", "b"], ["b", "c"]]}}))
    assert sum(m.kind == "stroke" and len(m.points) == 2 for m in g2[0]) == 2


# ---------------------------------------------------------------- drawings
def test_drawings_are_scaled_to_fit_not_squashed():
    from days.pointing import fit_strokes

    out = fit_strokes([[(20, 90), (20, 110)], [(50, 50), (60, 60)]])   # sticks out past the bottom
    ys = [y for s in out for _, y in s]
    assert max(ys) <= 100 and (out[0][1][1] - out[0][0][1]) > 0      # still a vertical line, not flattened

def test_shapes_to_strokes_survives_broken_json():
    reply = '{"shapes": [{"circle": [50, 50, 20]}, {"line": [0, 0, 10, 10]}, {"curve": [[0,0],[5,9],[10,0]]}, {"poly": [[1,'
    strokes = shapes_to_strokes(reply)
    assert len(strokes) == 3
    assert all(0 <= x <= 100 and 0 <= y <= 100 for s in strokes for x, y in s)


def test_doodle_categories_only_match_short_subjects():
    cats = ["cat", "nose", "rocket", "hot air balloon", "balloon", "The Eiffel Tower"]
    assert match_category("a sleeping cat", cats) == "cat"
    assert match_category("my kitty", cats) == "cat"
    assert match_category("a hot air balloon", cats) == "hot air balloon"
    assert match_category("the eiffel tower", cats) == "The Eiffel Tower"
    assert match_category("a rocket ship with a pointed nose and fins", cats) is None


def test_doodle_to_grid_is_centred_in_range():
    strokes = to_grid([[[0, 255], [0, 128]], [[10, 20], [200, 210]]])
    xs = [x for s in strokes for x, _ in s]
    ys = [y for s in strokes for _, y in s]
    assert min(xs) >= 0 and max(xs) <= 100 and min(ys) >= 0 and max(ys) <= 100


def test_newest_bundled_claude_wins():
    paths = [r"C:\x\claude-code\2.1.309\a\claude.exe", r"C:\x\claude-code\2.1.317\b\claude.exe",
             r"C:\x\claude-code\2.1.40\c\claude.exe"]
    assert max(paths, key=_version_key).endswith(r"2.1.317\b\claude.exe")
