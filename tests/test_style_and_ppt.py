"""The way of talking follows closeness; the slide layouts can be rendered."""
from aichar.emotion.service import REL_STYLE, rel_style


def test_relationship_style_tiers_are_distinct():
    assert rel_style(True, 0.1, 0.1) == REL_STYLE["owner"] and "whine" in REL_STYLE["owner"]
    assert rel_style(False, 0.7, 0.9) == REL_STYLE["close"]
    assert rel_style(False, 0.4, 0.6) == REL_STYLE["familiar"]
    assert rel_style(False, 0.1, 0.3) == REL_STYLE["acquaint"] and "more reserved" in REL_STYLE["acquaint"]
    assert rel_style(False, 0.0, 0.0) == REL_STYLE["stranger"]


def test_new_ppt_layouts_render(tmp_path):
    from pptx import Presentation

    from aichar.work.make import loads_loose, make_pptx
    spec = {"title": "Test", "subtitle": "Sub", "theme": "green", "ending": "Thanks", "slides": [
        {"layout": "bullets", "title": "Points", "bullets": ["A: one", "B: two"], "highlight": "Key"},
        {"layout": "cards", "title": "Cards", "items": [{"title": "\u2460 First", "text": "note"}, {"title": "Second", "text": "note"}]},
        {"layout": "timeline", "title": "Steps", "steps": [{"label": "Week 1", "text": "do"}, {"label": "Week 2", "text": "do"}]},
        {"layout": "table", "title": "Table", "table": {"headers": ["a", "b"], "rows": [["1", "2"]]}},
        {"layout": "stats", "title": "Numbers", "stats": [{"value": "80 people", "label": "Size"}]},
        {"layout": "two_column", "title": "Compare", "left": {"title": "Now", "bullets": ["x"]}, "right": {"title": "Goal", "bullets": ["y"]}},
        {"layout": "quote", "title": "Source", "quote": "one sentence"},
        {"layout": "cards", "title": "empty cards fall back to bullets", "bullets": ["z"]},
    ]}
    out = make_pptx(spec, tmp_path / "a.pptx")
    prs = Presentation(str(out))
    assert len(prs.slides) == 10 and prs.slide_width > prs.slide_height  # cover + 8 slides + closing slide, 16:9
    texts = " ".join(sh.text_frame.text for s in prs.slides for sh in s.shapes if sh.has_text_frame)
    assert "\u2460 First" not in texts and "First" in texts  # the circled number is removed from card titles (there is a numbered circle on the left)
    assert loads_loose('{"a": "they said "fine" and left", "b": [1,],}') == {"a": 'they said "fine" and left', "b": [1]}
