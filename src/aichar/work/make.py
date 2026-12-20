"""Render model-authored JSON content into PPT (python-pptx) or Word (python-docx) files.

The model only outputs JSON content; deterministic code builds the files, keeping shell and filesystem access away from the model."""
from __future__ import annotations

from pathlib import Path

# Per-slide layout rendering (see ppt_render.py)
PPT_SPEC = ('{"title": "title", "subtitle": "subtitle (may be empty)", "theme": "one of blue/green/orange/purple/red/warm/dark that fits",'
' "slides": [one object per slide, choose layout by content: '
'{"layout": "bullets", "title": "", "bullets": ["a point, may be written as “keyword: explanation”"], "highlight": "the one sentence to remember from this slide (may be empty)"} or'
' {"layout": "cards", "title": "", "items": [{"title": "short heading", "text": "one or two sentences"}]} (2 to 6 parallel things) or'
' {"layout": "timeline", "title": "", "steps": [{"label": "Week 1 / name of the phase", "text": "what happens"}]} (a sequence, 3 to 6 steps) or'
' {"layout": "table", "title": "", "table": {"headers": ["column"], "rows": [["cell"]]}} (responsibilities, budgets, comparisons) or'
' {"layout": "stats", "title": "", "stats": [{"value": "80-120", "label": "what it means"}], "highlight": "one sentence of interpretation (may be empty)"}'
' (2 to 4 key figures) or'
' {"layout": "two_column", "title": "", "left": {"title": "", "bullets": []}, "right": {"title": "", "bullets": []}}'
' (contrasts, pros and cons, now and later) or'
' {"layout": "quote", "title": "source or short heading", "quote": "a sentence that carries weight"} (to open or to sum up); '
'every slide may also have "notes": "spoken text"], "ending": "a line for the closing slide (such as “Thank you”)"}')
IMAGE_SPEC = ('{"title": "name of the picture (at most 6 words)", "prompt": "the picture description for the drawing tool (the more concrete the better)", '
'"shape": "portrait / landscape / square", "caption": "one sentence saying what can be seen in the picture, at most 25 words, so that you remember later what you drew"}')
DOC_SPEC = ('{"title": "title", "sections": [{"heading": "heading", "paragraphs": ["a paragraph", "..."], '
'"bullets": ["list item (may be empty)"]}]}')


def loads_loose(raw: str) -> dict:
    """Parse model-generated JSON, falling back to repairing common issues (unescaped double quotes in strings and trailing commas)."""
    import json
    import re

    text = raw[raw.index("{"): raw.rindex("}") + 1]
    try:
        return json.loads(text)
    except ValueError:
        pass
    out, inside, i = [], False, 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and inside:
            out.append(text[i:i + 2])
            i += 2
            continue
        if ch == '"':
            if not inside:
                inside = True
            else:
                nxt = text[i + 1:].lstrip()[:1]
                if nxt in (",", "}", "]", ":", ""):
                    inside = False
                else:
                    out.append('\\"')  # Escape unescaped double quotes inside string literals
                    i += 1
                    continue
        if inside and ch == "\n":
            ch = "\\n"
        out.append(ch)
        i += 1
    fixed = re.sub(r",\s*([}\]])", r"\1", "".join(out))
    return json.loads(fixed)


def make_pptx(spec: dict, path: Path) -> Path:
    from .ppt_render import make_pptx as render
    return render(spec, path)


def make_docx(spec: dict, path: Path) -> Path:
    import docx

    d = docx.Document()
    d.add_heading(str(spec.get("title") or "Untitled"), level=0)
    for sec in spec.get("sections") or []:
        if sec.get("heading"):
            d.add_heading(str(sec["heading"]), level=1)
        for para in sec.get("paragraphs") or []:
            if str(para).strip():
                d.add_paragraph(str(para))
        for b in sec.get("bullets") or []:
            if str(b).strip():
                d.add_paragraph(str(b), style="List Bullet")
    d.save(str(path))
    return path


def valid(kind: str, spec: object) -> bool:
    """Check whether the model's structured content is valid for file generation."""
    if not isinstance(spec, dict) or not spec.get("title"):
        return False
    if kind == "image":
        return bool(str(spec.get("prompt") or "").strip())
    if kind == "ppt":
        slides = spec.get("slides")
        return isinstance(slides, list) and any(isinstance(s, dict) and s.get("title") for s in slides)
    sections = spec.get("sections")
    return isinstance(sections, list) and any(isinstance(s, dict) and (s.get("paragraphs") or s.get("bullets"))
                                              for s in sections)
