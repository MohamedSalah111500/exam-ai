import io
import logging
import math
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

logger = logging.getLogger(__name__)

SLIDE_W = 13.333
SLIDE_H = 7.5
MARGIN = 0.7
FONT = "Arial"
DEFAULT_ACCENT = "556EE6"
LOGO_MIN_CONTRAST = 2.5
LOGO_PLATE_PAD = 0.12
MAX_LOGO_PIXELS = 40_000_000

THEMES = {
    "classic": {"bg": "FFFFFF", "text": "1F2937", "muted": "6B7280", "surface": "F3F4F6", "line": "E5E7EB", "band": False, "round": False},
    "modern": {"bg": "F8FAFC", "text": "0F172A", "muted": "64748B", "surface": "FFFFFF", "line": "E2E8F0", "band": True, "round": False},
    "dark": {"bg": "111827", "text": "F9FAFB", "muted": "9CA3AF", "surface": "1F2937", "line": "374151", "band": False, "round": False},
    "playful": {"bg": "FFFBEB", "text": "292524", "muted": "78716C", "surface": "FFFFFF", "line": "FDE68A", "band": False, "round": True},
}
THEME_KEYS = tuple(THEMES)

LABELS = {
    "ar": {"options": "أبجد", "answer": "الإجابة الصحيحة", "slide": "شريحة"},
    "en": {"options": "ABCD", "answer": "Correct answer", "slide": "Slide"},
}

LINE_HEIGHT = 1.32
_WIDTHS = {char: width for chars, width in (
    ("ijl", 0.23), (" !,./:;I[]\\ft'|", 0.28), ("()-r`{}\"", 0.34), ("*", 0.39), ("^", 0.47),
    ("Jckvxyzs", 0.5), ("0123456789abdeghnopqu?$#_L", 0.56), ("+<=>~", 0.59), ("FTZ", 0.62),
    ("ABEKPSVXY&", 0.67), ("CDHNRUw", 0.73), ("GOQ", 0.78), ("Mm", 0.84), ("%", 0.89), ("W", 0.95), ("@", 1.02),
) for char in chars}
_HEX = re.compile(r"^#?([0-9a-fA-F]{6})$")
_RTL_CHARS = "\u0590-\u08FF\uFB1D-\uFDFF\uFE70-\uFEFF"
_STRONG = "A-Za-z0-9\u00C0-\u024F\u0370-\u03FF\u2070-\u209F\u00B2\u00B3\u00B9"
_LTR = re.compile(rf"[-\u2212+(\[{{]*[{_STRONG}](?:[^{_RTL_CHARS}\n]*[{_STRONG})\]}}%°′″!])?[-+\u207A\u207B]*")


def _segments(text: str):
    segments, position = [], 0
    for match in _LTR.finditer(text):
        start, end = match.span()
        if start > position:
            segments.append((text[position:start], False))
        segments.append((text[start:end], True))
        position = end
    if position < len(text):
        segments.append((text[position:], False))
    return segments or [(text, False)]


def _hex(value: Optional[str], fallback: str) -> str:
    match = _HEX.match((value or "").strip())
    return match.group(1).upper() if match else fallback


def _rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def _luminance(value: str) -> float:
    channels = [int(value[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _mix(value: str, other: str, ratio: float) -> str:
    a = [int(value[i:i + 2], 16) for i in (0, 2, 4)]
    b = [int(other[i:i + 2], 16) for i in (0, 2, 4)]
    return "".join(f"{round(x + (y - x) * ratio):02X}" for x, y in zip(a, b))


def _contrast(first: str, second: str) -> float:
    light, dark = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def _readable(color: str, backgrounds: List[str], ratio: float) -> str:
    target = "000000" if _luminance(backgrounds[0]) > 0.5 else "FFFFFF"
    for _ in range(12):
        if min(_contrast(color, bg) for bg in backgrounds) >= ratio:
            break
        color = _mix(color, target, 0.2)
    return color


def _contrast_text(color: str) -> str:
    return max(("FFFFFF", "111827"), key=lambda text: _contrast(text, color))


def _logo_png(data: Optional[bytes]) -> Optional[bytes]:
    if not data:
        return None
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.width * image.height > MAX_LOGO_PIXELS:
                raise ValueError("LOGO_TOO_LARGE")
            image.thumbnail((800, 800))
            buffer = io.BytesIO()
            image.convert("RGBA").save(buffer, "PNG")
            return buffer.getvalue()
    except Exception as exc:
        logger.info("Logo skipped: %r", exc)
        return None


def _logo_plate(png: Optional[bytes], background: str) -> Optional[str]:
    if not png:
        return None
    with Image.open(io.BytesIO(png)) as image:
        pixels = [p for p in image.convert("RGBA").resize((64, 64)).getdata() if p[3] > 128]
    if not pixels:
        return None
    tone = "".join(f"{sum(p[i] for p in pixels) // len(pixels):02X}" for i in range(3))
    if _contrast(tone, background) >= LOGO_MIN_CONTRAST:
        return None
    return max(("FFFFFF", "111827"), key=lambda plate: _contrast(tone, plate))


class Deck:
    def __init__(self, deck: Dict[str, Any], theme: str, brand_name: str, brand_color: Optional[str], logo: Optional[bytes]):
        self.deck = deck
        self.rtl = deck.get("language") == "ar"
        self.labels = LABELS["ar" if self.rtl else "en"]
        self.theme = dict(THEMES.get(theme, THEMES["classic"]))
        self.accent = _readable(_hex(brand_color, DEFAULT_ACCENT), [self.theme["bg"]], 3)
        self.on_accent = _contrast_text(self.accent)
        self.soft = _mix(self.accent, self.theme["surface"] if theme != "dark" else "111827", 0.85)
        self.accent_text = _readable(self.accent, [self.theme["bg"], self.theme["surface"], self.soft], 4.5)
        self.brand_name = (brand_name or "").strip()[:60]
        self.logo = _logo_png(logo)
        self.logo_plate = _logo_plate(self.logo, self.theme["bg"])
        self.prs = Presentation()
        self.prs.slide_width = Inches(SLIDE_W)
        self.prs.slide_height = Inches(SLIDE_H)
        self.blank = self.prs.slide_layouts[6]

    def x(self, left: float, width: float) -> float:
        return SLIDE_W - left - width if self.rtl else left

    def render(self) -> bytes:
        total = len(self.deck["slides"])
        for index, data in enumerate(self.deck["slides"], start=1):
            slide = self.prs.slides.add_slide(self.blank)
            self._background(slide)
            builder = getattr(self, f"_{data['layout']}", self._bullets)
            builder(slide, data)
            if data["layout"] != "title":
                self._footer(slide, index, total)
            self._notes(slide, data)
        buffer = io.BytesIO()
        self.prs.save(buffer)
        return buffer.getvalue()

    def _background(self, slide) -> None:
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = _rgb(self.theme["bg"])
        if self.theme["band"]:
            self._rect(slide, self.x(0, 0.22), 0, 0.22, SLIDE_H, self.accent)

    def _rect(self, slide, left, top, width, height, color, rounded=False, line=None):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                                       Inches(left), Inches(top), Inches(width), Inches(height))
        if rounded:
            shape.adjustments[0] = 0.12
        shape.fill.solid()
        shape.fill.fore_color.rgb = _rgb(color)
        if line:
            shape.line.color.rgb = _rgb(line)
            shape.line.width = Pt(1)
        else:
            shape.line.fill.background()
        shape.shadow.inherit = False
        shape.text_frame.text = ""
        return shape

    def _card(self, slide, left, top, width, height, color=None):
        return self._rect(slide, left, top, width, height, color or self.theme["surface"], rounded=True, line=self.theme["line"])

    def _box(self, slide, left, top, width, height, anchor=MSO_ANCHOR.TOP):
        box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        frame = box.text_frame
        frame.word_wrap = True
        frame.auto_size = MSO_AUTO_SIZE.NONE
        frame.vertical_anchor = anchor
        frame.margin_left = frame.margin_right = Inches(0.05)
        frame.margin_top = frame.margin_bottom = Inches(0.03)
        return frame

    def _paragraph(self, frame, text, size, color, bold=False, align=None, first=False, space_after=0.0, bullet=None, indent=0.0):
        paragraph = frame.paragraphs[0] if first else frame.add_paragraph()
        paragraph.alignment = align if align is not None else (PP_ALIGN.RIGHT if self.rtl else PP_ALIGN.LEFT)
        paragraph.space_after = Pt(space_after)
        paragraph.line_spacing = 1.1
        props = paragraph._p.get_or_add_pPr()
        if self.rtl:
            props.set("rtl", "1")
        if bullet:
            props.set("marL", str(Emu(Inches(indent))))
            props.set("indent", str(-Emu(Inches(indent))))
            color_el = etree.SubElement(props, qn("a:buClr"))
            etree.SubElement(color_el, qn("a:srgbClr")).set("val", self.accent)
            etree.SubElement(props, qn("a:buFont")).set("typeface", FONT)
            etree.SubElement(props, qn("a:buChar")).set("char", bullet)
        for segment, left_to_right in _segments(text) if self.rtl else [(text, True)]:
            self._run(paragraph, segment, size, color, bold, left_to_right)
        return paragraph

    def _run(self, paragraph, text, size, color, bold, left_to_right):
        run = paragraph.add_run()
        run.text = text
        font = run.font
        font.size = Pt(size)
        font.bold = bold
        font.color.rgb = _rgb(color)
        font.name = FONT
        props = run._r.get_or_add_rPr()
        props.set("lang", "en-US" if left_to_right else "ar-EG")
        complex_script = etree.Element(qn("a:cs"))
        complex_script.set("typeface", FONT)
        props.find(qn("a:latin")).addnext(complex_script)
        if self.rtl and left_to_right:
            etree.SubElement(props, qn("a:rtl")).set("val", "0")

    def _title_text(self, slide, text, top=0.45, height=1.0, size=None):
        width = SLIDE_W - 2 * MARGIN
        size = size or fit_size([text], width, height, 36, 24, gap=0, bold=True)
        frame = self._box(slide, self.x(MARGIN, width), top, width, height, MSO_ANCHOR.BOTTOM)
        self._paragraph(frame, text, size, self.theme["text"], bold=True, first=True)
        self._rect(slide, self.x(MARGIN, 1.3), top + height + 0.12, 1.3, 0.07, self.accent)
        return top + height + 0.45

    def _footer(self, slide, index, total):
        width = 5.5
        frame = self._box(slide, self.x(MARGIN, width), SLIDE_H - 0.55, width, 0.35, MSO_ANCHOR.MIDDLE)
        self._paragraph(frame, self.brand_name, 12, self.theme["muted"], first=True)
        frame = self._box(slide, self.x(SLIDE_W - MARGIN - 1.5, 1.5), SLIDE_H - 0.55, 1.5, 0.35, MSO_ANCHOR.MIDDLE)
        self._paragraph(frame, f"{index} / {total}", 12, self.theme["muted"], first=True,
                        align=PP_ALIGN.LEFT if self.rtl else PP_ALIGN.RIGHT)

    def _notes(self, slide, data):
        notes = data.get("notes") or ""
        quiz = data.get("quiz")
        if quiz:
            letter = self.labels["options"][quiz["answerIndex"]]
            answer = f"{self.labels['answer']}: {letter}) {quiz['options'][quiz['answerIndex']]}"
            notes = f"{answer}\n{notes}".strip()
        if notes:
            slide.notes_slide.notes_text_frame.text = notes

    def _logo(self, slide, left, top, height, max_width):
        if not self.logo:
            return
        try:
            picture = slide.shapes.add_picture(io.BytesIO(self.logo), Inches(left), Inches(top), height=Inches(height))
        except Exception:
            self.logo = None
            return
        if picture.width > Inches(max_width):
            ratio = Inches(max_width) / picture.width
            picture.width = Inches(max_width)
            picture.height = int(picture.height * ratio)
        if self.rtl:
            picture.left = Inches(SLIDE_W) - Inches(left) - picture.width
        if self.logo_plate:
            pad = Inches(LOGO_PLATE_PAD)
            plate = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, picture.left - pad, picture.top - pad,
                                           picture.width + 2 * pad, picture.height + 2 * pad)
            plate.fill.solid()
            plate.fill.fore_color.rgb = RGBColor.from_string(self.logo_plate)
            plate.line.fill.background()
            plate.shadow.inherit = False
            slide.shapes._spTree.remove(plate._element)
            picture._element.addprevious(plate._element)

    def _title(self, slide, data):
        title = data.get("title") or self.deck["title"]
        subtitle = data.get("text") or self.deck.get("subtitle") or ""
        self._rect(slide, 0, SLIDE_H - 0.35, SLIDE_W, 0.35, self.accent)
        self._rect(slide, self.x(MARGIN, 0.12), 2.1, 0.12, 2.6, self.accent)
        self._logo(slide, MARGIN, 0.6, 0.9, 2.6)
        width = SLIDE_W - 2 * MARGIN - 0.5
        left = self.x(MARGIN + 0.4, width)
        frame = self._box(slide, left, 2.0, width, 1.9, MSO_ANCHOR.BOTTOM)
        self._paragraph(frame, title, fit_size([title], width, 1.9, 48, 24, gap=0, bold=True), self.theme["text"], bold=True, first=True)
        if subtitle:
            frame = self._box(slide, left, 4.0, width, 1.0)
            self._paragraph(frame, subtitle, fit_size([subtitle], width, 1.0, 24, 16, gap=0), self.theme["muted"], first=True)
        if self.brand_name:
            frame = self._box(slide, left, 5.6, width, 0.5, MSO_ANCHOR.MIDDLE)
            self._paragraph(frame, self.brand_name, 18, self.accent_text, bold=True, first=True)

    def _list(self, slide, items, left, top, width, height, marker, max_pt=26, min_pt=14, color=None):
        indent = 0.45
        size = fit_size(items, width - indent, height, max_pt, min_pt)
        frame = self._box(slide, left, top, width, height)
        for i, item in enumerate(items):
            self._paragraph(frame, item, size, color or self.theme["text"], first=i == 0, space_after=size * 0.6,
                            bullet=marker, indent=indent)

    def _bullets(self, slide, data):
        top = self._title_text(slide, data["title"])
        self._list(slide, data["bullets"], MARGIN, top, SLIDE_W - 2 * MARGIN, SLIDE_H - top - 0.8, "●")

    def _summary(self, slide, data):
        top = self._title_text(slide, data["title"])
        height = SLIDE_H - top - 0.8
        self._card(slide, MARGIN, top - 0.1, SLIDE_W - 2 * MARGIN, height + 0.1, self.soft)
        self._list(slide, data["bullets"], MARGIN + 0.4, top + 0.15, SLIDE_W - 2 * MARGIN - 0.8, height - 0.4, "✓")

    def _steps(self, slide, data):
        top = self._title_text(slide, data["title"])
        steps = data["bullets"]
        area = SLIDE_H - top - 0.8
        row = min(area / len(steps), 1.15)
        circle = min(0.62, row - 0.15)
        text_width = SLIDE_W - 2 * MARGIN - circle - 0.3
        size = min(fit_size([step], text_width, row - 0.05, 24, 12, gap=0) for step in steps)
        for i, step in enumerate(steps):
            y = top + i * row
            dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(self.x(MARGIN, circle)), Inches(y + (row - circle) / 2 - 0.05),
                                         Inches(circle), Inches(circle))
            dot.fill.solid()
            dot.fill.fore_color.rgb = _rgb(self.accent)
            dot.line.fill.background()
            dot.shadow.inherit = False
            frame = dot.text_frame
            frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
            frame.vertical_anchor = MSO_ANCHOR.MIDDLE
            self._paragraph(frame, str(i + 1), max(14, int(circle * 30)), self.on_accent, bold=True, first=True, align=PP_ALIGN.CENTER)
            frame = self._box(slide, self.x(MARGIN + circle + 0.3, text_width), y, text_width, row - 0.05, MSO_ANCHOR.MIDDLE)
            self._paragraph(frame, step, size, self.theme["text"], first=True)

    def _columns(self, slide, data, filled):
        top = self._title_text(slide, data["title"])
        gap, indent = 0.4, 0.4
        width = (SLIDE_W - 2 * MARGIN - gap) / 2
        height = SLIDE_H - top - 0.8
        columns = [data["left"], data["right"]]
        has_heading = any(c["heading"] for c in columns)
        body_top = top + (0.85 if has_heading else 0.15)
        body_height = top + height - body_top - 0.15
        size = min(fit_size(c["bullets"], width - 0.6 - indent, body_height, 22, 12, gap=0.5) for c in columns)
        heading_size = min(fit_size([c["heading"]], width - 0.8, 0.7, 20, 12, gap=0, bold=True) for c in columns)
        colors = [self.accent, _mix(self.accent, "111827" if _luminance(self.theme["bg"]) > 0.5 else "FFFFFF", 0.35)]
        for i, column in enumerate(columns):
            left = self.x(MARGIN + i * (width + gap), width)
            self._card(slide, left, top - 0.1, width, height + 0.1)
            if has_heading:
                if filled:
                    head = self._rect(slide, left, top - 0.1, width, 0.75, colors[i], rounded=self.theme["round"])
                    frame = head.text_frame
                    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
                    frame.margin_left = frame.margin_right = Inches(0.3)
                    frame.margin_top = frame.margin_bottom = Inches(0.02)
                    self._paragraph(frame, column["heading"], heading_size, _contrast_text(colors[i]), bold=True, first=True, align=PP_ALIGN.CENTER)
                else:
                    frame = self._box(slide, left + 0.3, top - 0.05, width - 0.6, 0.8, MSO_ANCHOR.MIDDLE)
                    self._paragraph(frame, column["heading"], heading_size, self.accent_text, bold=True, first=True)
            frame = self._box(slide, left + 0.3, body_top, width - 0.6, body_height)
            for j, item in enumerate(column["bullets"]):
                self._paragraph(frame, item, size, self.theme["text"], first=j == 0, space_after=size * 0.5, bullet="●", indent=indent)

    def _twoColumns(self, slide, data):
        self._columns(slide, data, filled=False)

    def _comparison(self, slide, data):
        self._columns(slide, data, filled=True)

    def _definition(self, slide, data):
        top = self._title_text(slide, data["title"])
        width = SLIDE_W - 2 * MARGIN
        examples = data.get("bullets") or []
        card_height = 2.3 if examples else SLIDE_H - top - 0.9
        self._card(slide, MARGIN, top, width, card_height, self.soft)
        self._rect(slide, self.x(MARGIN, 0.12), top, 0.12, card_height, self.accent)
        frame = self._box(slide, self.x(MARGIN + 0.5, width - 0.9), top + 0.2, width - 0.9, card_height - 0.4, MSO_ANCHOR.MIDDLE)
        self._paragraph(frame, data["text"], fit_size([data["text"]], width - 0.9, card_height - 0.4, 30, 14, gap=0), self.theme["text"], first=True)
        if examples:
            y = top + card_height + 0.3
            self._list(slide, examples, MARGIN, y, width, SLIDE_H - y - 0.8, "◆", max_pt=22)

    def _table(self, slide, data):
        top = self._title_text(slide, data["title"])
        table_data = data["table"]
        headers = list(table_data["headers"])
        rows = [list(r) for r in table_data["rows"]]
        cols, count = len(headers), len(rows) + 1
        width = SLIDE_W - 2 * MARGIN
        height = SLIDE_H - top - 0.8
        size, heights = _table_layout([headers] + rows, width / cols - 0.24, height)
        height = sum(heights)
        shape = slide.shapes.add_table(count, cols, Inches(MARGIN), Inches(top), Inches(width), Inches(height))
        table = shape.table
        props = shape._element.graphic.graphicData.tbl.tblPr
        if self.rtl:
            props.set("rtl", "1")
        props.set("bandRow", "1")
        style = props.find(qn("a:tableStyleId"))
        if style is not None:
            props.remove(style)
        for c in range(cols):
            table.columns[c].width = Inches(width / cols)
        for r in range(count):
            table.rows[r].height = Inches(heights[r])
            for c in range(cols):
                cell = table.cell(r, c)
                cell.fill.solid()
                if r == 0:
                    cell.fill.fore_color.rgb = _rgb(self.accent)
                else:
                    cell.fill.fore_color.rgb = _rgb(self.theme["surface"] if r % 2 else self.theme["bg"])
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.margin_left = cell.margin_right = Inches(0.12)
                cell.margin_top = cell.margin_bottom = Inches(0.04)
                frame = cell.text_frame
                frame.word_wrap = True
                text = headers[c] if r == 0 else rows[r - 1][c]
                self._paragraph(frame, text, size, self.on_accent if r == 0 else self.theme["text"], bold=r == 0, first=True)
                _cell_border(cell, self.theme["line"])

    def _quiz(self, slide, data):
        top = self._title_text(slide, data["title"])
        quiz = data["quiz"]
        width = SLIDE_W - 2 * MARGIN
        frame = self._box(slide, self.x(MARGIN, width), top - 0.1, width, 1.45, MSO_ANCHOR.MIDDLE)
        self._paragraph(frame, quiz["question"], fit_size([quiz["question"]], width, 1.45, 28, 14, gap=0, bold=True), self.theme["text"], bold=True, first=True)
        options = quiz["options"]
        gap = 0.3
        option_width = (width - gap) / 2
        rows = math.ceil(len(options) / 2)
        area_top = top + 1.55
        option_height = min(1.25, (SLIDE_H - area_top - 0.8 - gap * (rows - 1)) / rows)
        badge = 0.55
        size = min(fit_size([o], option_width - badge - 0.75, option_height - 0.2, 22, 12, gap=0) for o in options)
        letters = self.labels["options"]
        for i, option in enumerate(options):
            col, row = i % 2, i // 2
            left = self.x(MARGIN + col * (option_width + gap), option_width)
            y = area_top + row * (option_height + gap)
            self._card(slide, left, y, option_width, option_height)
            dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(self.x(MARGIN + col * (option_width + gap) + 0.25, badge)),
                                         Inches(y + (option_height - badge) / 2), Inches(badge), Inches(badge))
            dot.fill.solid()
            dot.fill.fore_color.rgb = _rgb(self.accent)
            dot.line.fill.background()
            dot.shadow.inherit = False
            frame = dot.text_frame
            frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
            frame.vertical_anchor = MSO_ANCHOR.MIDDLE
            self._paragraph(frame, letters[i], 18, self.on_accent, bold=True, first=True, align=PP_ALIGN.CENTER)
            text_left = self.x(MARGIN + col * (option_width + gap) + 0.25 + badge + 0.25, option_width - badge - 0.75)
            frame = self._box(slide, text_left, y + 0.1, option_width - badge - 0.75, option_height - 0.2, MSO_ANCHOR.MIDDLE)
            self._paragraph(frame, option, size, self.theme["text"], first=True)


def _cell_border(cell, color: str) -> None:
    props = cell._tc.get_or_add_tcPr()
    for position, edge in enumerate(("a:lnL", "a:lnR", "a:lnT", "a:lnB")):
        existing = props.find(qn(edge))
        if existing is not None:
            props.remove(existing)
        line = etree.Element(qn(edge), w="9525")
        fill = etree.SubElement(line, qn("a:solidFill"))
        etree.SubElement(fill, qn("a:srgbClr")).set("val", color)
        props.insert(position, line)


def _char_width(char: str) -> float:
    if char in _WIDTHS:
        return _WIDTHS[char]
    if "\u0600" <= char <= "\u06FF" or "\uFB50" <= char <= "\uFEFF":
        return 0.55
    return 0.6


def _text_lines(text: str, width_pt: float, size: float, bold: bool) -> int:
    scale = size * (1.1 if bold else 1.0)
    room = width_pt / scale
    space = _char_width(" ")
    lines, current = 1, 0.0
    for word in text.split():
        length = sum(_char_width(c) for c in word)
        if current and current + space + length > room:
            lines += 1
            current = 0.0
        current += (space if current else 0.0) + length
        while current > room:
            lines += 1
            current -= room
    return lines


def text_height(texts: List[str], width_in: float, size: float, gap: float = 0.6, bold: bool = False) -> float:
    width_pt = max(1.0, (width_in - 0.1) * 72 * 0.96)
    lines = sum(_text_lines(text, width_pt, size, bold) for text in texts)
    return lines * size * LINE_HEIGHT + (len(texts) - 1) * size * gap + 0.06 * 72


def fit_size(texts: List[str], width_in: float, height_in: float, max_pt: int, min_pt: int,
             gap: float = 0.6, bold: bool = False) -> int:
    texts = [t for t in texts if t] or [""]
    for size in range(max_pt, min_pt - 1, -1):
        if text_height(texts, width_in, size, gap, bold) <= height_in * 72:
            return size
    return min_pt


def _table_layout(rows: List[List[str]], cell_width: float, available: float):
    minimum = min(0.6, available / len(rows))
    for size in range(20, 9, -1):
        heights = [max(minimum, (max(text_height([c], cell_width, size, 0, r == 0) for c in row) + 0.08 * 72) / 72)
                   for r, row in enumerate(rows)]
        if sum(heights) <= available:
            return size, heights
    return 10, heights


def render_deck(deck: Dict[str, Any], theme: str = "classic", brand_name: str = "", brand_color: Optional[str] = None,
                logo: Optional[bytes] = None) -> bytes:
    return Deck(deepcopy(deck), theme, brand_name, brand_color, logo).render()
