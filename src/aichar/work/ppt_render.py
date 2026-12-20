"""PPT rendering.

16:9 slides with themed palettes and per-slide layout selection:
bullets (with optional callout), cards, timeline, table, big numbers, two-column comparison, quote; dedicated cover and closing slides with footer page numbers.
The model supplies JSON content only; layout is handled deterministically here."""
from __future__ import annotations

import re
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

FONT = "Calibri"
LATIN = 1.9  # widths below are counted in full-width characters; Latin letters take about half of one
THEMES = {  # Primary, accent, light background, dark text, muted text
    "blue": ("1F4E79", "F2A93B", "EEF3F9", "1E2A38", "7A8699"),
    "green": ("2E7D5B", "F2B134", "EEF6F1", "1F2D27", "7C8B84"),
    "orange": ("D9622B", "2B6CB0", "FDF1EA", "2D2420", "8A7B73"),
    "purple": ("5B3F8C", "F0A202", "F3F0F8", "251E33", "857C93"),
    "red": ("B03A2E", "2E86AB", "FBEFED", "2E2120", "8C7F7D"),
    "warm": ("8C5A3C", "4F8A8B", "F8F2EC", "2F2621", "8F8177"),
    "dark": ("22303C", "36B9CC", "EDF1F4", "1B232B", "7D8790"),
}
W, H = Inches(13.333), Inches(7.5)
LAYOUTS = ("bullets", "cards", "timeline", "table", "stats", "two_column", "quote")
_NUM_PREFIX = re.compile(r"^\s*(?:[\u2460-\u2473\u2776-\u277f]|\d{1,2}\s*[.)])\s*")


def _rgb(hexs: str) -> RGBColor:
    return RGBColor.from_string(hexs)


class Deck:
    def __init__(self, spec: dict) -> None:
        self.spec = spec
        theme = THEMES.get(str(spec.get("theme") or "").lower(), THEMES["blue"])
        self.main, self.accent, self.light, self.ink, self.gray = theme
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = W, H
        self.blank = self.prs.slide_layouts[6]
        self.page = 0

    # ------------------------------------------------------------------ Helpers
    def box(self, slide, x, y, w, h, fill: str | None = None, shape=MSO_SHAPE.RECTANGLE, line: str | None = None):
        s = slide.shapes.add_shape(shape, x, y, w, h)
        if fill:
            s.fill.solid()
            s.fill.fore_color.rgb = _rgb(fill)
        else:
            s.fill.background()
        if line:
            s.line.color.rgb = _rgb(line)
            s.line.width = Pt(1)
        else:
            s.line.fill.background()
        s.shadow.inherit = False
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            s.adjustments[0] = 0.08
        return s

    def text(self, slide, x, y, w, h, text: str, size: float, color: str | None = None, bold=False,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, shape=None):
        tb = shape if shape is not None else slide.shapes.add_textbox(x, y, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anchor
        for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, side, Inches(0.08))
        lines = str(text or "").split("\n")
        for i, ln in enumerate(lines):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            r = p.add_run()
            r.text = ln
            self.font(r, size, color or self.ink, bold)
        return tb

    @staticmethod
    def font(run, size: float, color: str, bold: bool = False) -> None:
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = _rgb(color)
        run.font.name = FONT
        rpr = run._r.get_or_add_rPr()
        for tag in ("a:ea", "a:cs"):
            el = rpr.find(qn(tag))
            if el is None:
                el = rpr.makeelement(qn(tag), {})
                rpr.append(el)
            el.set("typeface", FONT)

    @staticmethod
    def fit(texts: list[str], base: float, width_chars: float, lines_avail: float, low: float = 11,
            each: bool = False) -> float:
        """Estimate font size so text fits within the target line count. When each=True, each item gets its own box (cards, timeline) and sizing uses the longest item;
        otherwise all items share one box (bullet slides) and sizing uses their combined length."""
        size = base
        while size > low:
            per_line = max(1.0, width_chars * LATIN * base / size)
            counts = [max(1, -(-len(t) // int(per_line))) for t in texts] or [1]
            need = max(counts) if each else sum(counts)
            if need <= lines_avail * base / size:
                break
            size -= 1
        return size

    def new(self, notes: str = ""):
        slide = self.prs.slides.add_slide(self.blank)
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = _rgb("FFFFFF")
        if notes:
            slide.notes_slide.notes_text_frame.text = str(notes)
        return slide

    def header(self, slide, title: str) -> None:
        self.page += 1
        self.box(slide, Inches(0.6), Inches(0.55), Inches(0.12), Inches(0.62), self.main)
        self.text(slide, Inches(0.85), Inches(0.42), Inches(11.6), Inches(0.9), title, 28, self.ink, bold=True,
                  anchor=MSO_ANCHOR.MIDDLE)
        self.box(slide, Inches(0.6), Inches(1.32), Inches(12.13), Emu(12000), "E3E7EC")
        deck = str(self.spec.get("title") or "")
        self.text(slide, Inches(0.6), Inches(6.95), Inches(8), Inches(0.4), deck, 10, self.gray)
        self.text(slide, Inches(11.7), Inches(6.95), Inches(1.03), Inches(0.4), f"{self.page + 1:02d}", 10, self.gray,
                  align=PP_ALIGN.RIGHT)

    # ------------------------------------------------------------------ Cover and closing slides
    def cover(self) -> None:
        slide = self.new()
        self.box(slide, 0, 0, W, H, self.main)
        self.box(slide, Inches(0.9), Inches(2.35), Inches(0.16), Inches(1.5), self.accent)
        self.text(slide, Inches(1.3), Inches(2.1), Inches(10.8), Inches(1.4), str(self.spec.get("title") or "Untitled"),
                  44, "FFFFFF", bold=True, anchor=MSO_ANCHOR.MIDDLE)
        if self.spec.get("subtitle"):
            self.text(slide, Inches(1.3), Inches(3.5), Inches(10.8), Inches(0.9), str(self.spec["subtitle"]), 20,
                      "E8EEF5", anchor=MSO_ANCHOR.TOP)
        self.box(slide, Inches(10.6), Inches(5.6), Inches(3.2), Inches(3.2), self.accent, MSO_SHAPE.OVAL)
        self.box(slide, Inches(9.7), Inches(6.3), Inches(1.6), Inches(1.6), "FFFFFF", MSO_SHAPE.OVAL).fill \
            .fore_color.rgb = _rgb(self.light)

    def ending(self) -> None:
        slide = self.new()
        self.box(slide, 0, 0, W, H, self.main)
        self.text(slide, Inches(1), Inches(2.6), Inches(11.3), Inches(1.4), str(self.spec.get("ending") or "Thank you"),
                  36, "FFFFFF", bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        self.box(slide, Inches(6.17), Inches(4.15), Inches(1), Inches(0.08), self.accent)

    # ------------------------------------------------------------------ Slide layouts
    def bullets(self, s: dict) -> None:
        slide = self.new(s.get("notes", ""))
        self.header(slide, s.get("title", ""))
        items = [str(b) for b in (s.get("bullets") or []) if str(b).strip()][:7]
        hl = str(s.get("highlight") or "").strip()
        width = Inches(7.6) if hl else Inches(12)
        size = self.fit(items, 20, (7.6 if hl else 12) * 4.2, 10)
        y, gap = Inches(1.75), (Inches(4.9) / max(1, len(items)))
        for i, b in enumerate(items):
            head, _, rest = b.partition(": ")
            self.box(slide, Inches(0.7), y + Inches(0.12), Inches(0.14), Inches(0.14), self.main if i % 2 == 0 else self.accent,
                     MSO_SHAPE.OVAL)
            tb = self.text(slide, Inches(1.0), y, width, gap, "", size)
            p = tb.text_frame.paragraphs[0]
            if rest and len(head) <= 30:
                r = p.add_run()
                r.text = head + ": "
                self.font(r, size, self.main, True)
                r = p.add_run()
                r.text = rest
                self.font(r, size, self.ink)
            else:
                r = p.add_run()
                r.text = b
                self.font(r, size, self.ink)
            y += gap
        if hl:
            card = self.box(slide, Inches(9.0), Inches(1.8), Inches(3.73), Inches(4.7), self.light, MSO_SHAPE.ROUNDED_RECTANGLE)
            self.box(slide, Inches(9.0), Inches(1.8), Inches(3.73), Inches(0.12), self.accent)
            self.text(slide, Inches(9.25), Inches(2.1), Inches(3.3), Inches(0.5), "Key point", 14, self.accent, bold=True)
            self.text(slide, Inches(9.25), Inches(2.6), Inches(3.3), Inches(3.7), hl,
                      self.fit([hl], 20, 3.3 * 4.2, 8), self.main, bold=True)
            del card

    def cards(self, s: dict) -> None:
        slide = self.new(s.get("notes", ""))
        self.header(slide, s.get("title", ""))
        items = [i for i in (s.get("items") or []) if isinstance(i, dict)][:6]
        n = max(1, len(items))
        cols = n if n <= 4 else 3
        rows = 1 if n <= 4 else 2
        gw, gh = Inches(12.13), Inches(4.95)
        cw, ch = (gw - Inches(0.3) * (cols - 1)) / cols, (gh - Inches(0.3) * (rows - 1)) / rows
        texts = [str(i.get("text") or "") for i in items]
        base = 20 if rows == 1 else 17
        size = self.fit(texts, base, (cw / Inches(1) - 0.5) * 72 / base, (ch / Inches(1) - 1.3) * 72 / (base * 1.25),
                        12, each=True)
        for k, it in enumerate(items):
            r, c = divmod(k, cols)
            x, y = Inches(0.6) + (cw + Inches(0.3)) * c, Inches(1.7) + (ch + Inches(0.3)) * r
            self.box(slide, x, y, cw, ch, self.light, MSO_SHAPE.ROUNDED_RECTANGLE)
            self.box(slide, x, y, cw, Inches(0.1), self.main if k % 2 == 0 else self.accent)
            num = self.box(slide, x + Inches(0.25), y + Inches(0.35), Inches(0.55), Inches(0.55), self.main, MSO_SHAPE.OVAL)
            self.text(slide, 0, 0, 0, 0, f"{k + 1}", 16, "FFFFFF", bold=True, align=PP_ALIGN.CENTER,
                      anchor=MSO_ANCHOR.MIDDLE, shape=num)
            title = _NUM_PREFIX.sub("", str(it.get("title") or ""))  # Strip leading numbering from titles since a numbered circle is drawn on the left
            self.text(slide, x + Inches(0.95), y + Inches(0.3), cw - Inches(1.1), Inches(0.65), title,
                      self.fit([title], 19, (cw / Inches(1) - 1.1) * 72 / 19, 1, 14), self.ink, bold=True,
                      anchor=MSO_ANCHOR.MIDDLE)
            self.text(slide, x + Inches(0.25), y + Inches(1.1), cw - Inches(0.5), ch - Inches(1.25), str(it.get("text") or ""),
                      size, self.ink)

    def timeline(self, s: dict) -> None:
        slide = self.new(s.get("notes", ""))
        self.header(slide, s.get("title", ""))
        steps = [i for i in (s.get("steps") or []) if isinstance(i, dict)][:6]
        n = max(1, len(steps))
        x0, x1, ly = Inches(0.9), Inches(12.4), Inches(3.15)
        self.box(slide, x0, ly, x1 - x0, Inches(0.06), "D5DCE4")
        step_w = (x1 - x0) / n
        base = 17 if n <= 4 else 15
        texts = [str(i.get("text") or "") for i in steps]
        size = self.fit(texts, base, (step_w / Inches(1) - 0.4) * 72 / base, 2.4 * 72 / (base * 1.25), 11, each=True)
        per_line = max(1, int((step_w / Inches(1) - 0.4) * 72 / size))
        most = max((-(-len(t) // per_line) for t in texts), default=1)
        box_h = min(Inches(2.6), Inches(0.45) + Emu(int(Pt(size) * 1.3 * most)))  # Shrink box width to fit text length
        for k, st in enumerate(steps):
            cx = x0 + step_w * k + step_w / 2
            dot = self.box(slide, cx - Inches(0.32), ly - Inches(0.29), Inches(0.64), Inches(0.64),
                           self.main if k % 2 == 0 else self.accent, MSO_SHAPE.OVAL)
            self.text(slide, 0, 0, 0, 0, f"{k + 1}", 16, "FFFFFF", bold=True, align=PP_ALIGN.CENTER,
                      anchor=MSO_ANCHOR.MIDDLE, shape=dot)
            self.text(slide, cx - step_w / 2 + Inches(0.1), Inches(1.95), step_w - Inches(0.2), Inches(0.9),
                      str(st.get("label") or ""), 17, self.main, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.BOTTOM)
            self.box(slide, cx - step_w / 2 + Inches(0.1), Inches(3.75), step_w - Inches(0.2), box_h, self.light,
                     MSO_SHAPE.ROUNDED_RECTANGLE)
            self.text(slide, cx - step_w / 2 + Inches(0.2), Inches(3.9), step_w - Inches(0.4), box_h - Inches(0.2),
                      str(st.get("text") or ""), size, self.ink)

    def table(self, s: dict) -> None:
        slide = self.new(s.get("notes", ""))
        self.header(slide, s.get("title", ""))
        t = s.get("table") if isinstance(s.get("table"), dict) else {}
        heads = [str(h) for h in (t.get("headers") or [])][:6]
        rows = [[str(c) for c in r][:len(heads) or 6] for r in (t.get("rows") or []) if isinstance(r, list)][:9]
        if not heads and rows:
            heads, rows = rows[0], rows[1:]
        if not heads:
            return
        nrow = len(rows) + 1
        height = min(Inches(4.9), Inches(0.6) * nrow)
        shape = slide.shapes.add_table(nrow, len(heads), Inches(0.6), Inches(1.75), Inches(12.13), height)
        tbl = shape.table
        size = 16 if nrow <= 6 else 14 if nrow <= 8 else 12
        for c, h in enumerate(heads):
            cell = tbl.cell(0, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = _rgb(self.main)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            self.text(slide, 0, 0, 0, 0, h, size + 1, "FFFFFF", bold=True, shape=cell)
        for r, row in enumerate(rows, 1):
            for c in range(len(heads)):
                cell = tbl.cell(r, c)
                cell.fill.solid()
                cell.fill.fore_color.rgb = _rgb(self.light if r % 2 == 0 else "FFFFFF")
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                self.text(slide, 0, 0, 0, 0, row[c] if c < len(row) else "", size, self.ink, bold=c == 0, shape=cell)

    def stats(self, s: dict) -> None:
        slide = self.new(s.get("notes", ""))
        self.header(slide, s.get("title", ""))
        items = [i for i in (s.get("stats") or []) if isinstance(i, dict)][:4]
        n = max(1, len(items))
        cw = (Inches(12.13) - Inches(0.35) * (n - 1)) / n
        for k, it in enumerate(items):
            x = Inches(0.6) + (cw + Inches(0.35)) * k
            self.box(slide, x, Inches(1.95), cw, Inches(3.2), self.light, MSO_SHAPE.ROUNDED_RECTANGLE)
            self.text(slide, x, Inches(2.25), cw, Inches(1.5), str(it.get("value") or ""), 40 if n <= 3 else 34,
                      self.main if k % 2 == 0 else self.accent, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
            self.text(slide, x + Inches(0.2), Inches(3.8), cw - Inches(0.4), Inches(1.2), str(it.get("label") or ""), 16,
                      self.ink, align=PP_ALIGN.CENTER)
        note = str(s.get("highlight") or "").strip()
        if note:
            self.text(slide, Inches(0.6), Inches(5.55), Inches(12.13), Inches(1.0), note, 16, self.gray,
                      align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    def two_column(self, s: dict) -> None:
        slide = self.new(s.get("notes", ""))
        self.header(slide, s.get("title", ""))
        for k, side in enumerate(("left", "right")):
            part = s.get(side) if isinstance(s.get(side), dict) else {}
            x = Inches(0.6) + Inches(6.215) * k
            color = self.main if k == 0 else self.accent
            self.box(slide, x, Inches(1.7), Inches(5.915), Inches(4.95), self.light, MSO_SHAPE.ROUNDED_RECTANGLE)
            self.box(slide, x, Inches(1.7), Inches(5.915), Inches(0.75), color, MSO_SHAPE.ROUNDED_RECTANGLE)
            self.text(slide, x + Inches(0.3), Inches(1.7), Inches(5.3), Inches(0.75), str(part.get("title") or ""), 20,
                      "FFFFFF", bold=True, anchor=MSO_ANCHOR.MIDDLE)
            items = [str(b) for b in (part.get("bullets") or []) if str(b).strip()][:6]
            size = self.fit(items, 17, 5.3 * 4.3, 9)
            self.text(slide, x + Inches(0.3), Inches(2.65), Inches(5.3), Inches(3.9), "\n".join("• " + b for b in items),
                      size, self.ink)

    def quote(self, s: dict) -> None:
        slide = self.new(s.get("notes", ""))
        self.page += 1
        self.box(slide, 0, 0, W, H, self.light)
        self.box(slide, Inches(0.9), Inches(2.0), Inches(0.14), Inches(3.0), self.main)
        q = str(s.get("quote") or s.get("title") or "")
        self.text(slide, Inches(1.4), Inches(1.9), Inches(10.8), Inches(2.6), q, self.fit([q], 34, 10.8 * 2.6, 4, 20),
                  self.main, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        if s.get("title") and s.get("quote"):
            self.text(slide, Inches(1.4), Inches(4.6), Inches(10.8), Inches(0.7), str(s["title"]), 18, self.gray)

    def render(self, path: Path) -> Path:
        self.cover()
        for s in self.spec.get("slides") or []:
            if not isinstance(s, dict):
                continue
            kind = str(s.get("layout") or "bullets")
            kind = kind if kind in LAYOUTS else "bullets"
            # Fall back to bullet layout if a layout lacks its required payload, avoiding blank slides
            if kind == "cards" and not s.get("items") or kind == "timeline" and not s.get("steps") \
                    or kind == "table" and not s.get("table") or kind == "stats" and not s.get("stats") \
                    or kind == "two_column" and not (s.get("left") or s.get("right")) \
                    or kind == "quote" and not (s.get("quote") or s.get("title")):
                kind = "bullets"
            getattr(self, kind)(s)
        if self.spec.get("ending") is not False:
            self.ending()
        self.prs.save(str(path))
        return path


def make_pptx(spec: dict, path: Path) -> Path:
    return Deck(spec).render(path)
