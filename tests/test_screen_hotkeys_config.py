from PIL import Image

from days.config import Config, load_config, save_config
from days.hotkeys import ComboTracker
from days.screen import Capture, encode_image, target_size


def test_target_size_is_multiple_of_28_and_bounded():
    for w, h in [(1920, 1080), (2560, 1440), (3840, 2160), (800, 600), (1366, 768)]:
        tw, th = target_size(w, h, 1288)
        assert tw % 28 == 0 and th % 28 == 0
        assert max(tw, th) <= 1288 + 28


def test_capture_maps_to_second_monitor():
    cap = Capture("", 1288, 728, {"left": 1920, "top": 0, "width": 2576, "height": 1456})
    assert cap.to_screen(0, 0) == (1920, 0)
    x, y = cap.to_screen(644, 364)
    assert (round(x), round(y)) == (1920 + 1288, 728)


def test_encode_image_returns_resized_png():
    img = Image.new("RGB", (1920, 1080), "white")
    b64, w, h = encode_image(img, 1288)
    assert b64 and w % 28 == 0 and h % 28 == 0 and w <= 1316


def test_combo_hold_and_release():
    tr = ComboTracker("ctrl+alt")
    assert tr.press("ctrl_l") is None
    assert tr.press("alt_gr") == "down"
    assert tr.press("a") is None
    assert tr.release("alt_gr") == "up"
    assert tr.release("ctrl_l") is None


def test_combo_does_not_fire_twice_while_held():
    tr = ComboTracker("ctrl+alt")
    tr.press("ctrl")
    assert tr.press("alt") == "down"
    assert tr.press("alt") is None  # key repeat


def test_config_roundtrip(tmp_path):
    path = tmp_path / "c.json"
    cfg = Config(brain_model="qwen3:8b", fast_mode=True)
    save_config(cfg, path)
    loaded = load_config(path)
    assert loaded.brain_model == "qwen3:8b" and loaded.fast_mode is True
    path.write_text("{bad json")
    assert load_config(path).brain_model == Config().brain_model
