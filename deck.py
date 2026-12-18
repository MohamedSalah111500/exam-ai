import re
from typing import Any, Dict, List, Optional

MIN_SLIDES = 3
MAX_SLIDES = 20
MAX_TITLE_CHARS = 80
MAX_SUBTITLE_CHARS = 160
MAX_BULLETS = 6
MAX_BULLET_CHARS = 140
MAX_COLUMN_BULLETS = 5
MAX_COLUMN_BULLET_CHARS = 100
MAX_HEADING_CHARS = 60
MAX_TEXT_CHARS = 300
MAX_EXAMPLES = 3
MAX_EXAMPLE_CHARS = 140
MAX_TABLE_COLUMNS = 5
MAX_TABLE_ROWS = 6
MAX_CELL_CHARS = 50
MAX_QUESTION_CHARS = 200
MAX_OPTIONS = 4
MAX_OPTION_CHARS = 100
MAX_NOTES_CHARS = 600

LAYOUTS = ("title", "bullets", "twoColumns", "comparison", "steps", "definition", "table", "quiz", "summary")
LANGUAGES = ("ar", "en")

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffe\uffff]")
_MARKDOWN = re.compile(r"^\s*(?:[-*•▪●◦]+|#+|\d+[.)])\s+")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ANSWER_LETTERS = ("abcd", "أبجد")
BLANK_HEADER = "—"


def clean_text(value: Any, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    text = _BOLD.sub(r"\1", _CONTROL.sub("", value)).replace("**", "")
    text = re.sub(r"\s+", " ", _MARKDOWN.sub("", text)).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit - 1].rstrip()
    space = cut.rfind(" ")
    return ((cut[:space] if space > limit * 0.6 else cut).rstrip(" ,،;؛:") or cut) + "…"


def clean_list(value: Any, count: int, limit: int) -> List[str]:
    if not isinstance(value, list):
        return []
    items = [clean_text(item, limit) for item in value[:count * 4]]
    return [item for item in items if item][:count]


def _column(value: Any) -> Dict[str, Any]:
    value = value if isinstance(value, dict) else {}
    return {
        "heading": clean_text(value.get("heading"), MAX_HEADING_CHARS),
        "bullets": clean_list(value.get("bullets"), MAX_COLUMN_BULLETS, MAX_COLUMN_BULLET_CHARS),
    }


def _cell(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return ""
    return clean_text(value if isinstance(value, str) else str(value) if isinstance(value, (int, float)) else "", MAX_CELL_CHARS)


def _table(value: Any) -> Optional[Dict[str, Any]]:
    value = value if isinstance(value, dict) else {}
    raw_headers = value.get("headers") if isinstance(value.get("headers"), list) else []
    raw_rows = value.get("rows") if isinstance(value.get("rows"), list) else []
    headers = [_cell(h) for h in raw_headers[:MAX_TABLE_COLUMNS * 3]]
    width = len(headers)
    rows = [([_cell(c) for c in row[:width]] + [""] * width)[:width] for row in raw_rows[:100] if isinstance(row, list)]
    used = [c for c in range(width) if headers[c] or any(row[c] for row in rows)][:MAX_TABLE_COLUMNS]
    rows = [cells for cells in ([row[c] for c in used] for row in rows) if any(cells)][:MAX_TABLE_ROWS]
    if len(used) < 2 or not rows:
        return None
    return {"headers": [headers[c] or BLANK_HEADER for c in used], "rows": rows}


def answer_index(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip().rstrip(").").strip().lower()
        if re.fullmatch(r"\d{1,2}", text):
            return int(text)
        for letters in _ANSWER_LETTERS:
            if len(text) == 1 and text in letters:
                return letters.index(text)
    return None


def _quiz(value: Any) -> Optional[Dict[str, Any]]:
    value = value if isinstance(value, dict) else {}
    question = clean_text(value.get("question"), MAX_QUESTION_CHARS)
    raw = value.get("options") if isinstance(value.get("options"), list) else []
    kept = [(i, clean_text(o, MAX_OPTION_CHARS)) for i, o in enumerate(raw[:20])]
    kept = [(i, o) for i, o in kept if o][:MAX_OPTIONS]
    positions = [i for i, _ in kept]
    answer = answer_index(value.get("answerIndex"))
    if not question or len(kept) < 2 or answer not in positions:
        return None
    return {"question": question, "options": [o for _, o in kept], "answerIndex": positions.index(answer)}


def normalize_slide(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    layout = raw.get("layout") if raw.get("layout") in LAYOUTS else "bullets"
    slide: Dict[str, Any] = {
        "layout": layout,
        "title": clean_text(raw.get("title"), MAX_TITLE_CHARS),
        "notes": clean_text(raw.get("notes"), MAX_NOTES_CHARS),
    }

    if layout == "title":
        slide["text"] = clean_text(raw.get("text"), MAX_SUBTITLE_CHARS)
    elif layout in ("twoColumns", "comparison"):
        slide["left"], slide["right"] = _column(raw.get("left")), _column(raw.get("right"))
        if not slide["left"]["bullets"] or not slide["right"]["bullets"]:
            return _as_bullets(slide, raw)
    elif layout == "definition":
        slide["text"] = clean_text(raw.get("text"), MAX_TEXT_CHARS)
        slide["bullets"] = clean_list(raw.get("bullets"), MAX_EXAMPLES, MAX_EXAMPLE_CHARS)
        if not slide["text"]:
            return _as_bullets(slide, raw)
    elif layout == "table":
        slide["table"] = _table(raw.get("table"))
        if slide["table"] is None:
            return _as_bullets(slide, raw)
    elif layout == "quiz":
        slide["quiz"] = _quiz(raw.get("quiz"))
        if slide["quiz"] is None:
            return _as_bullets(slide, raw)
    else:
        slide["bullets"] = clean_list(raw.get("bullets"), MAX_BULLETS, MAX_BULLET_CHARS)

    if layout in ("bullets", "steps", "summary") and not slide["bullets"]:
        return None
    return slide


def _as_bullets(slide: Dict[str, Any], raw: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    bullets = clean_list(raw.get("bullets"), MAX_BULLETS, MAX_BULLET_CHARS)
    if not bullets:
        return None
    return {"layout": "bullets", "title": slide["title"], "bullets": bullets, "notes": slide["notes"]}


def normalize_deck(raw: Any, language: str, max_slides: int = MAX_SLIDES, strict: bool = False) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict) or not isinstance(raw.get("slides"), list):
        return None
    items = raw["slides"]
    if strict and not MIN_SLIDES <= len(items) <= max_slides:
        return None
    slides = [normalize_slide(item) for item in items[:max_slides * 3]]
    if strict and None in slides:
        return None
    slides = [slide for slide in slides if slide][:max_slides]
    title = clean_text(raw.get("title"), MAX_TITLE_CHARS) or next((s["title"] for s in slides if s["title"]), "")
    if len(slides) < MIN_SLIDES or not title:
        return None
    for slide in slides:
        slide["title"] = slide["title"] or title
    return {
        "title": title,
        "subtitle": clean_text(raw.get("subtitle"), MAX_SUBTITLE_CHARS),
        "language": language if language in LANGUAGES else "ar",
        "slides": slides,
    }
