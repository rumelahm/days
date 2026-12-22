from days.pointing import (Target, inside, normalize_target, parse_directives,
                                  parse_grounding)


def test_parse_point_tag_and_clean_text():
    text, ds = parse_directives("Click Save. [POINT:the blue Save button] Then close it.")
    assert text == "Click Save. Then close it."
    assert len(ds) == 1 and ds[0].kind == "point" and ds[0].label == "the blue Save button"


def test_parse_arrow_with_labels():
    text, ds = parse_directives("Drag it over. [ARROW:the file icon->the trash can]")
    assert text == "Drag it over."
    assert ds[0].kind == "arrow" and ds[0].label == "the file icon" and ds[0].label2 == "the trash can"


def test_parse_coordinate_forms():
    _, ds = parse_directives("[POINT:120,45:Save] [ARROW:10,20->300,400]")
    assert ds[0].xy == (120.0, 45.0) and ds[0].label == "Save"
    assert ds[1].xy == (10.0, 20.0) and ds[1].xy2 == (300.0, 400.0)


def test_case_and_spacing_tolerated():
    _, ds = parse_directives("ok [ point : Start menu ]")
    assert ds and ds[0].label == "Start menu"


def test_no_tags():
    text, ds = parse_directives("Just a normal answer.")
    assert text == "Just a normal answer." and ds == []


def test_grounding_point_json():
    t = parse_grounding('{"point_2d": [640, 360]}')
    assert (t.x, t.y) == (640, 360)


def test_grounding_fenced_and_list():
    t = parse_grounding('```json\n[{"point_2d": [10, 20], "label": "x"}]\n```')
    assert (t.x, t.y) == (10, 20)


def test_grounding_bbox_centre():
    t = parse_grounding('{"bbox_2d": [100, 200, 300, 400]}')
    assert (t.x, t.y) == (200, 300) and t.box == (100, 200, 300, 400)


def test_grounding_prose_and_tuple():
    assert parse_grounding("It is at (512, 300) on screen.").x == 512
    assert parse_grounding("click(x=44, y=55)").y == 55


def test_grounding_tags_and_think():
    t = parse_grounding("<think>hmm (1,2)</think><point>30 40</point>")
    assert (t.x, t.y) == (30, 40)


def test_grounding_null_and_garbage():
    assert parse_grounding('{"point_2d": null}') is None
    assert parse_grounding("I can't find it") is None
    assert parse_grounding("") is None


def test_normalized1000_and_inside():
    t = normalize_target(Target(500, 500), 1288, 728, "normalized1000")
    assert (round(t.x), round(t.y)) == (644, 364)
    assert inside(Target(10, 10), 100, 100)
    assert not inside(Target(500, 10), 100, 100)
