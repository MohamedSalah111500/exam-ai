"""
Homework grading API: its own routes, prompts, model clients and file reading, separate from exam generation
(main.py). Called server-to-server by PlatX (.NET); PlatX authenticates the user, enforces the academy's AI credit
and sends the homework, the questions still to grade and the student's files.

Routes
- POST /homework/grade      current API (per-question reading of every page, batches, page budget)
- POST /grade-homework-v2   same handler, kept while PlatX servers still call the old path
- POST /grade-homework      first version (one overall score), kept for PlatX servers not yet updated
"""
import base64
import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from typing import List, Optional
from urllib.parse import urlparse

import docx2txt
import PyPDF2
import pymupdf
from fastapi import APIRouter, HTTPException
from openai import OpenAI
from pydantic import BaseModel

from config import DEEPSEEK_MODEL
from office_reader import describe_office, office_kind
from safe_files import MAX_PDF_PAGES, UnsafeFileError, check_office_zip, download, page_render_dpi

router = APIRouter()

# Shared vision defaults; HOMEWORK_VISION_* below can override the key and endpoint. Every call uses DEEPSEEK_MODEL.
VISION_API_KEY = os.environ.get('VISION_API_KEY') or os.environ.get('DEEPSEEK_API_KEY')
VISION_BASE_URL = os.environ.get('VISION_BASE_URL', 'https://api.deepseek.com')

# Homework grading has its own key and endpoint; every setting falls back to the shared DeepSeek / vision ones.
HOMEWORK_API_KEY = os.environ.get('HOMEWORK_API_KEY') or os.environ.get('DEEPSEEK_API_KEY')
HOMEWORK_CALL_TIMEOUT = float(os.environ.get('HOMEWORK_CALL_TIMEOUT', '150'))
homework_text_client = OpenAI(
    api_key=HOMEWORK_API_KEY,
    base_url=os.environ.get('HOMEWORK_BASE_URL', 'https://api.deepseek.com'),
    timeout=HOMEWORK_CALL_TIMEOUT,
    max_retries=1,
) if HOMEWORK_API_KEY else None
HOMEWORK_VISION_API_KEY = os.environ.get('HOMEWORK_VISION_API_KEY') or os.environ.get('HOMEWORK_API_KEY') or VISION_API_KEY
homework_vision_client = OpenAI(
    api_key=HOMEWORK_VISION_API_KEY,
    base_url=os.environ.get('HOMEWORK_VISION_BASE_URL') or VISION_BASE_URL,
    timeout=HOMEWORK_CALL_TIMEOUT,
    max_retries=1,
) if HOMEWORK_VISION_API_KEY else None


# ----------------------------------------------------------------------
# Homework AI grading
# Called server-to-server by PlatX (.NET) after a student submits homework when the
# grading mode is "AI suggestion" or "AI only". PlatX authenticates the user, enforces
# the tenant's AI-credit limit, and sends the rubric + the student's work here.
# Text files (PDF / Word) are extracted and graded by DeepSeek; image files are read by
# DeepSeek's multimodal model (see VISION_* env vars to use another provider).
# ----------------------------------------------------------------------


class GradeHomeworkRequest(BaseModel):
    homework_name: str
    total_score: float
    # Rubric + the student's answers, already flattened to text by PlatX.
    rubric: str
    # URLs of the student's uploaded files (PlatX-hosted).
    file_urls: List[str] = []
    language: str = "auto"


IMAGE_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
MAX_GRADED_IMAGES = 6
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def _log_skipped_file(error: Exception) -> None:
    print(f"[homework] file skipped: {type(error).__name__} {getattr(error, 'code', '')}", flush=True)


def _render_page(page, jpg_quality: int) -> str:
    pix = page.get_pixmap(dpi=page_render_dpi(page, PDF_PAGE_DPI), annots=True)
    return "data:image/jpeg;base64," + base64.b64encode(pix.tobytes("jpeg", jpg_quality=jpg_quality)).decode("ascii")


def _url_ext(url: str) -> str:
    return os.path.splitext(urlparse(url).path.lower())[1]


def _image_data_url(url: str) -> Optional[str]:
    """Download a student image and inline it as a data URL, so the model never has to reach PlatX storage."""
    try:
        data, content_type = download(url, timeout=20, max_bytes=MAX_IMAGE_BYTES)
        if not data:
            return None
        ctype = content_type.split(";")[0].strip().lower()
        mime = ctype if ctype in IMAGE_MIME_BY_EXT.values() else IMAGE_MIME_BY_EXT.get(_url_ext(url))
        if not mime:
            return None
        return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"
    except Exception as e:
        _log_skipped_file(e)
        return None


def _parse_grade(raw: str, total_score: float) -> dict:
    match = re.search(r"\{.*\}", raw or "", re.S)
    data = json.loads(match.group(0) if match else raw)
    score = float(data.get("score", 0) or 0)
    return {"score": max(0.0, min(score, float(total_score))), "feedback": data.get("feedback", "")}


PDF_PAGE_DPI = 150


def _read_document(url: str, max_page_images: int = 0):
    """Download a PDF/Word file and return (text, page images as data URLs).

    PDF pages are also rendered as images, annotations included, so handwriting, drawings and
    marks added on top of the printed sheet reach the vision model; text extraction alone misses them.
    """
    try:
        data, content_type = download(url, timeout=20)
    except Exception as e:
        _log_skipped_file(e)
        return "", []

    ctype = content_type.lower()
    ext = _url_ext(url)
    if data[:4] == b"%PDF" or ext == ".pdf" or "pdf" in ctype:
        text = ""
        try:
            reader = PyPDF2.PdfReader(io.BytesIO(data))
            text = "".join(page.extract_text() or "" for page in islice(reader.pages, MAX_PDF_PAGES))
        except Exception:
            pass
        images = []
        if max_page_images > 0:
            try:
                with pymupdf.open(stream=data, filetype="pdf") as doc:
                    for page in doc:
                        if len(images) >= max_page_images:
                            break
                        images.append(_render_page(page, 85))
            except Exception:
                images = []
        return text, images
    if office_kind(data):
        return _office_text(data), []
    return "", []


def _office_text(data: bytes) -> str:
    try:
        check_office_zip(data)
    except UnsafeFileError as e:
        _log_skipped_file(e)
        return ""
    report = describe_office(data)
    if report or office_kind(data) != "docx":
        return report
    try:
        return docx2txt.process(io.BytesIO(data)) or ""
    except Exception:
        return ""


def _extract_file_text(url: str) -> str:
    """Download a PDF/Word file and return its text (best-effort)."""
    return _read_document(url)[0]


@router.post("/grade-homework", include_in_schema=False)
def grade_homework(req: GradeHomeworkRequest):
    if not req.rubric or not req.rubric.strip():
        raise HTTPException(status_code=400, detail="Missing rubric / student work to grade.")

    image_urls = [u for u in (req.file_urls or []) if _url_ext(u) in IMAGE_MIME_BY_EXT]
    doc_urls = [u for u in (req.file_urls or []) if _url_ext(u) not in IMAGE_MIME_BY_EXT]

    # 1) Collect any text from uploaded documents.
    extracted = ""
    for u in doc_urls:
        text = _extract_file_text(u)
        if text.strip():
            extracted += f"\n\n[Attached document]\n{text[:4000]}"

    base_instruction = (
        f"You are grading a homework titled \"{req.homework_name}\" worth {req.total_score} points.\n"
        f"Grade the student's work against the rubric. Be fair and encouraging.\n"
        f"Return ONLY a JSON object: {{\"score\": <number 0..{req.total_score}>, \"feedback\": \"<short feedback>\"}}.\n\n"
        f"=== RUBRIC & STUDENT WORK ===\n{req.rubric}\n{extracted}\n=== END ==="
    )

    images = []
    if homework_vision_client is not None:
        images = [d for d in (_image_data_url(u) for u in image_urls[:MAX_GRADED_IMAGES]) if d]

    try:
        if images:
            image_hint = "\n\nThe student's handwritten or photographed work is in the attached images; read it carefully."
            content = [{"type": "text", "text": base_instruction + image_hint}]
            content += [{"type": "image_url", "image_url": {"url": d}} for d in images]
            response = homework_vision_client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": "You are a professional teacher. Return valid JSON only."},
                    {"role": "user", "content": content},
                ],
                temperature=0.2,
            )
        else:
            note = ""
            if image_urls:
                note = "\n\nNote: the student uploaded image files that could not be read automatically; grade what is available and mention that images need teacher review."
            response = homework_text_client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": "You are a professional teacher. Return valid JSON only."},
                    {"role": "user", "content": base_instruction + note},
                ],
                response_format={"type": "json_object"},
                temperature=0.2,
            )

        return _parse_grade(response.choices[0].message.content.strip(), req.total_score)
    except Exception as e:
        print(f"[homework] grading failed: {e!r}", flush=True)
        raise HTTPException(status_code=500, detail="GRADING_FAILED")


class HomeworkOption(BaseModel):
    number: int
    letter_ar: str = ""
    letter_en: str = ""
    text: str = ""


class HomeworkQuestion(BaseModel):
    id: int
    number: int
    # single | multi | truefalse | essay
    type: str
    body: str = ""
    max_score: float = 1
    options: List[HomeworkOption] = []
    read_from_images: bool = False
    student_text: Optional[str] = None
    answer_by_upload: bool = False
    model_answer: Optional[str] = None
    model_answer_image_url: Optional[str] = None
    # Files the student attached to this question only.
    file_urls: List[str] = []


class GradeHomeworkV2Request(BaseModel):
    homework_name: str
    total_score: float
    instructions: Optional[str] = None
    # How the teacher wants the work marked (e.g. "give marks for the steps"); never shown to the student.
    grading_instructions: Optional[str] = None
    questions: List[HomeworkQuestion] = []
    file_urls: List[str] = []
    # Pages (PDF pages or photos) the academy's AI credit pays for; set by PlatX.
    max_pages: int = 50
    # The student's chosen language (e.g. "ar", "en"); every feedback text is written in it.
    language: Optional[str] = None


CHOICE_TYPES = {"single", "multi", "truefalse"}
CONFIDENCE_LEVELS = {"high", "medium", "low"}
CONFIDENCE_RANK = {"low": 1, "medium": 2, "high": 3}
MAX_MODEL_ANSWER_IMAGES = 4
# Every page of the student's work is read; pages are sent in small batches so the model looks at each one carefully.
MAX_STUDENT_PAGES = int(os.environ.get("HOMEWORK_MAX_PAGES", "50"))
PAGES_PER_BATCH = int(os.environ.get("HOMEWORK_PAGES_PER_BATCH", "6"))
BATCH_WORKERS = int(os.environ.get("HOMEWORK_BATCH_WORKERS", "6"))
MAX_PAGE_TEXT = 2500

HOMEWORK_V2_RULES = (
    "You are a careful teacher grading one student's homework.\n"
    "The platform questions are listed below with their id. The student's paper may use its OWN numbering or sections "
    "(numbering can restart per section, and questions may be in a different order). Identify each question by its TEXT "
    "and OPTIONS, never by its number alone, and always report it with the platform id.\n"
    "Options are labelled with Arabic letters (أ ب ج د ...) or English letters (A B C D ...); both labels refer to the same option number.\n\n"
    "- single / multi / truefalse: report which option(s) the student marked (circled, ticked, underlined, highlighted, shaded, "
    "struck through next to a letter, or a written letter such as '3- ب' / an answer table). Return them as option numbers "
    "in selected_options. Do NOT judge whether the choice is correct and set score to null.\n"
    "- essay: grade the student's answer (typed text and/or what is written or drawn) from 0 to max_score. Use the model "
    "answer when one is given. For drawings judge the drawing itself: correct shape, labels, measurements and steps. "
    "Give partial credit for partially correct work.\n\n"
    "answer_found: true when you can actually see the student's answer to that question, false when the question is there "
    "but the student's answer is not.\n"
    "confidence: 'high' only when the answer is clearly visible and unambiguous; 'medium' when probable; 'low' when guessing.\n"
    "Never invent an answer that is not visible.\n"
    "Feedback is read by the student: write it ONLY in the feedback language given in the request, as plain sentences "
    "(no markdown, lists, emojis or line breaks), short and useful, with no greetings, no empty praise and without "
    "repeating the question or the score.\n"
    "- question feedback: at most 15 words. essay: on full marks leave it empty; otherwise name exactly what is missing "
    "or wrong and the correct idea. single / multi / truefalse: leave it empty unless the mark is unclear, then say "
    "what is unclear (e.g. two options marked).\n"
    "- strengths: one short sentence on what the student did well (empty if nothing).\n"
    "- to_review: one short sentence on the one thing to review most, naming its question numbers (empty if nothing).\n\n"
    "Return ONLY a JSON object: "
    "{\"questions\": [{\"id\": <platform question id>, \"answer_found\": true|false, \"selected_options\": [<option numbers>], "
    "\"confidence\": \"high|medium|low\", \"score\": <number or null>, \"feedback\": \"...\"}], "
    "\"strengths\": \"...\", \"to_review\": \"...\"}"
)

OFFICE_FILE_RULES = (
    "Student Word, Excel and PowerPoint files are given as an inspection report of what is really inside the file: the text "
    "with the formatting applied to it in {..}, paragraph styles, alignment and lists, tables, pictures, each cell's value or "
    "formula ('=...' is a formula, a plain number was typed by hand), cell formatting, borders, merged cells, charts, page "
    "setup, and every slide with its layout and shapes. When an exercise asks the student to DO something in the program "
    "(format text, apply a style, build a list or table, write a formula or function, format cells, sort, add a chart, "
    "design slides), give credit only when the report shows it was done in the file: explaining in words how to do it is "
    "not doing it, and a result typed by hand where a formula or function was asked is not a formula. If the report cannot "
    "show a detail (for example the exact chart style or an animation's type), do not mark the work wrong for that detail "
    "alone; lower the confidence instead. If the exercise only asks for written answers, grade the written content.\n"
)

HOMEWORK_PAGE_RULES = HOMEWORK_V2_RULES + (
    "\n\nThe attached images are some of the student's pages (photos or PDF pages). Look at EVERY attached page from top to "
    "bottom; a page may hold several questions, and an answer table may hold the answers of many questions. Report only the "
    "questions that appear on THESE pages (their text, or the student's answer to them, e.g. in an answer table); leave out "
    "questions that do not appear on them.\n\n" + OFFICE_FILE_RULES
)

HOMEWORK_TYPED_RULES = HOMEWORK_V2_RULES + (
    "\n\nThere are no images: grade EVERY listed question from the student's typed answer and the student's files, "
    "and report all of them.\n\n" + OFFICE_FILE_RULES
)

HOMEWORK_UPLOAD_ONLY_RULES = (
    "You are a careful teacher grading one student's homework that was submitted as uploaded files.\n"
    "Go through EVERY attached page and every student file from top to bottom and list EVERY question or exercise you find, "
    "without skipping any. When a file holds both the exercise list and the student's work (for example a question table "
    "next to the data in a workbook), list each exercise and grade it from the work in the file.\n"
    "List a question only on the page where its question text starts; if a question started on a page that is not attached, "
    "do not list it.\n"
    "For each item: label = how it is identified on the paper (include the section if numbering restarts, e.g. 'Type 2 - 3'); "
    "page = the page number given in the page caption; student_answer = what the student marked or wrote (e.g. 'B' or a short "
    "summary); correct = true / false after you solve the question yourself (false when the student left it unanswered or did "
    "not do it), or null only when you cannot decide; credit = the share of this item's marks the student earned, from 0 to 1 (1 when fully correct, 0 when "
    "wrong or blank, in between for partly correct work such as right steps with a wrong final answer); marks = how many "
    "marks the item is worth when the paper or the teacher's grading instructions say so, otherwise null; confidence = 'high' "
    "only when both the student's mark and the correct answer are clear, otherwise 'medium' or 'low'.\n"
    "Follow the teacher's instructions and grading instructions when they give an answer key or marking rules.\n"
    + OFFICE_FILE_RULES +
    "Return ONLY a JSON object: {\"items\": [{\"label\": \"...\", \"page\": <number>, \"student_answer\": \"...\", "
    "\"correct\": true|false|null, \"credit\": <0 to 1>, \"marks\": <number or null>, \"confidence\": \"high|medium|low\"}], "
    "\"strengths\": \"...\", \"to_review\": \"...\"}\n"
    "strengths and to_review are read by the student: write them ONLY in the feedback language given in the request, as one "
    "short plain sentence each (no markdown, lists, emojis or line breaks, no greetings or empty praise): what the student "
    "did well, and the one thing to review most, naming its question labels. Leave one empty if there is nothing to say."
)

LANGUAGE_NAMES = {
    "ar": "Arabic", "en": "English", "fr": "French", "de": "German", "es": "Spanish", "it": "Italian",
    "tr": "Turkish", "ur": "Urdu", "fa": "Persian", "id": "Indonesian", "ms": "Malay", "ru": "Russian",
    "pt": "Portuguese", "zh": "Chinese", "hi": "Hindi", "bn": "Bengali", "nl": "Dutch",
}

FEEDBACK_LABELS = {
    "ar": {"strengths": "نقاط القوة", "to_review": "للمراجعة", "correct": "الإجابات الصحيحة", "of": "من",
           "wrong": "الإجابات الخاطئة", "unsure": "تحتاج إلى مراجعة المعلم", "sep": "، "},
    "en": {"strengths": "Strengths", "to_review": "To review", "correct": "Correct answers", "of": "of",
           "wrong": "Wrong answers", "unsure": "Needs the teacher's review", "sep": ", "},
}


def _language_code(language: Optional[str]) -> str:
    return (language or "").strip().lower().replace("_", "-").split("-")[0]


MAX_GRADING_INSTRUCTIONS = 2000


def _homework_header(req: GradeHomeworkV2Request) -> str:
    header = (f"Homework: {req.homework_name}\nTotal score: {req.total_score}\n"
              f"Teacher instructions: {req.instructions or '-'}\n")
    grading = (req.grading_instructions or "").strip()[:MAX_GRADING_INSTRUCTIONS]
    if grading:
        header += ("=== TEACHER'S GRADING INSTRUCTIONS ===\n" + grading + "\n=== END GRADING INSTRUCTIONS ===\n"
                   "Apply the teacher's grading instructions when deciding scores, partial credit and feedback. They never "
                   "change the JSON format, the score limits or the rule against inventing answers that are not visible.\n")
    return header + _language_instruction(req.language)


def _language_instruction(language: Optional[str]) -> str:
    code = _language_code(language)
    name = LANGUAGE_NAMES.get(code) or code
    if not name:
        return "Feedback language: the language of the questions.\n"
    return f"Feedback language: {name}. Write every feedback text in {name}, even when the homework is in another language.\n"


def _labels(language: Optional[str]) -> dict:
    return FEEDBACK_LABELS.get(_language_code(language), FEEDBACK_LABELS["en"])


def _clean_text(value, limit: int) -> str:
    """One plain line: no markdown, bullets or line breaks, cut at a word boundary."""
    text = re.sub(r"\*\*|__|`", "", str(value or ""))
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^(?:#+|>|[-•–*])\s+", "", text).strip("\"' ")
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip(",،;:") + "…"
    return text


def _summary_lines(reports, language: Optional[str]) -> list:
    """'Strengths: ...' and 'To review: ...' lines from the batches (old replies with only 'feedback' still work)."""
    labels = _labels(language)
    strengths = [t for t in dict.fromkeys(_clean_text(r.get("strengths"), 220) for r in reports) if t]
    to_review = [t for t in dict.fromkeys(_clean_text(r.get("to_review"), 220) for r in reports) if t]
    lines = []
    if strengths:
        lines.append(f"{labels['strengths']}: {strengths[0]}")
    if to_review:
        lines.append(f"{labels['to_review']}: {' '.join(to_review[:2])}")
    if not lines:
        lines += [t for t in dict.fromkeys(_clean_text(r.get("feedback"), 300) for r in reports) if t][:2]
    return lines


def _student_pages(url: str, limit: int):
    """Download one student file and return (pages, document text). Each page is {"image": data URL, "text": printed text}.

    PDF pages are rendered with their annotations, so handwriting, highlights and drawings added on top of a
    printed or digital sheet reach the vision model; the printed text of each page is kept next to its image.
    """
    if _url_ext(url) in IMAGE_MIME_BY_EXT:
        d = _image_data_url(url) if limit > 0 else None
        return [{"image": d, "text": ""}], ""

    try:
        data, content_type = download(url, timeout=30)
    except Exception as e:
        _log_skipped_file(e)
        return [{"image": None, "text": ""}], ""

    ctype = content_type.lower()
    if data[:4] == b"%PDF" or _url_ext(url) == ".pdf" or "pdf" in ctype:
        pages = []
        try:
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                for page in islice(doc, MAX_PDF_PAGES):
                    text = (page.get_text() or "").strip()[:MAX_PAGE_TEXT]
                    image = None
                    if len(pages) < limit:
                        image = _render_page(page, 80)
                    pages.append({"image": image, "text": text})
        except Exception:
            return [{"image": None, "text": ""}], ""
        return pages or [{"image": None, "text": ""}], ""
    if office_kind(data):
        text = _office_text(data)
        return ([], text) if text.strip() else ([{"image": None, "text": ""}], "")
    mime = content_type.split(";")[0].strip().lower()
    if mime in IMAGE_MIME_BY_EXT.values() and limit > 0 and len(data) <= MAX_IMAGE_BYTES:
        return [{"image": f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}", "text": ""}], ""
    return [{"image": None, "text": ""}], ""


def _describe_homework_question(q: HomeworkQuestion, has_model_image: bool = False) -> str:
    lines = [f"Question id={q.id} (platform number {q.number}, type={q.type}, max_score={q.max_score}): {q.body}"]
    for o in q.options:
        lines.append(f"  option {o.number} [{o.letter_ar} / {o.letter_en}]: {o.text}")
    if q.student_text:
        lines.append(f"  Student typed answer: {q.student_text}")
    if q.model_answer:
        lines.append(f"  Model answer: {q.model_answer}")
    if has_model_image:
        lines.append("  A model answer image for this question is attached and labelled.")
    return "\n".join(lines)


def _clean_question_result(item: dict, q: HomeworkQuestion) -> dict:
    valid_numbers = {o.number for o in q.options}
    selected = []
    for n in item.get("selected_options") or []:
        try:
            n = int(n)
        except (TypeError, ValueError):
            continue
        if n in valid_numbers and n not in selected:
            selected.append(n)
    confidence = str(item.get("confidence") or "low").strip().lower()
    if confidence not in CONFIDENCE_LEVELS:
        confidence = "low"
    score = None
    if q.type not in CHOICE_TYPES:
        try:
            score = max(0.0, min(float(item.get("score")), float(q.max_score)))
        except (TypeError, ValueError):
            score, confidence = 0.0, "low"
    found = item.get("answer_found")
    if not isinstance(found, bool):
        found = bool(selected) if q.type in CHOICE_TYPES else bool(score)
    return {
        "id": q.id,
        "answer_found": found,
        "selected_options": selected if q.type in CHOICE_TYPES else [],
        "confidence": confidence,
        "score": score,
        "feedback": _clean_text(item.get("feedback"), 200),
    }


def _merge_question_results(reports, questions) -> list:
    """Each question may be reported by several batches; keep the most confident reading and flag disagreements."""
    by_id = {q.id: q for q in questions}
    found = {}
    for data in reports:
        for item in data.get("questions") or []:
            try:
                q = by_id.get(int(item.get("id")))
            except (TypeError, ValueError):
                q = None
            if q is not None:
                found.setdefault(q.id, []).append(_clean_question_result(item, q))

    merged = []
    for q in questions:
        results = found.get(q.id)
        if not results:
            merged.append({"id": q.id, "selected_options": [], "confidence": "low",
                           "score": None if q.type in CHOICE_TYPES else 0.0, "feedback": ""})
            continue
        answered = [r for r in results if r["answer_found"]]
        pool = answered or results
        best = dict(max(pool, key=lambda r: CONFIDENCE_RANK[r["confidence"]]))
        if q.type in CHOICE_TYPES:
            readings = {tuple(sorted(r["selected_options"])) for r in answered}
        else:
            readings = {r["score"] for r in answered}
            if answered:
                best["score"] = max(r["score"] or 0.0 for r in answered)
        if len(readings) > 1:
            best["confidence"] = "medium" if best["confidence"] == "high" else best["confidence"]
        best.pop("answer_found", None)
        merged.append(best)
    return merged


def _ask_model(rules: str, prompt: str, images) -> dict:
    """images: list of (caption, data URL). Uses the vision model when there are images, otherwise DeepSeek chat."""
    if images:
        content = [{"type": "text", "text": prompt}]
        for caption, d in images:
            content.append({"type": "text", "text": caption})
            content.append({"type": "image_url", "image_url": {"url": d}})
        response = homework_vision_client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "system", "content": rules}, {"role": "user", "content": content}],
            temperature=0.1,
        )
    else:
        response = homework_text_client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "system", "content": rules}, {"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
    raw = response.choices[0].message.content or ""
    match = re.search(r"\{.*\}", raw, re.S)
    return json.loads(match.group(0) if match else raw)


def _run_all(jobs):
    """jobs: list of (rules, prompt, images). Runs them in parallel and returns one result per job (None when it failed).
    A failed batch only leaves its questions for the teacher; if every batch fails the grading fails."""
    def run(job):
        try:
            return _ask_model(*job)
        except Exception:
            return None

    if len(jobs) == 1:
        results = [run(jobs[0])]
    else:
        with ThreadPoolExecutor(max_workers=max(1, BATCH_WORKERS)) as pool:
            results = list(pool.map(run, jobs))
    results = [r if isinstance(r, dict) else None for r in results]
    if jobs and all(r is None for r in results):
        raise RuntimeError("every grading request to the AI model failed")
    return results


def _page_batches(pages):
    return [pages[i:i + PAGES_PER_BATCH] for i in range(0, len(pages), PAGES_PER_BATCH)]


def _page_caption(page) -> str:
    caption = f"Student page {page['number']} of {page['total']}"
    if page.get("question"):
        caption = f"Answer for platform question number {page['question']} (attached by the student to that question)"
    if page["text"]:
        caption += f". Printed text on this page: {page['text']}"
    return caption + ":"


def _collect_pages(req: GradeHomeworkV2Request):
    """All student pages in order (whole-homework files, then per-question files), the documents' text and skipped pages."""
    sheet, question_pages, documents, skipped = [], [], "", 0
    budget = max(0, min(MAX_STUDENT_PAGES, req.max_pages)) if homework_vision_client is not None else 0

    def take(url, question_number=None):
        nonlocal documents, skipped
        room = budget - len(sheet) - len(question_pages)
        pages, text = _student_pages(url, max(0, room))
        if text.strip():
            label = f"question {question_number}" if question_number else "the homework"
            documents += f"\n\n[Student document for {label}]\n{text}"
        for p in pages:
            if p["image"] is None:
                skipped += 1
            elif question_number:
                question_pages.append({**p, "question": question_number})
            else:
                sheet.append(p)

    for u in req.file_urls or []:
        take(u)
    for q in req.questions:
        for u in q.file_urls:
            take(u, q.number)

    for i, p in enumerate(sheet, start=1):
        p.update(number=i, total=len(sheet))
    for p in question_pages:
        p.update(number=0, total=0)
    unreadable = bool(req.file_urls or any(q.file_urls for q in req.questions)) and not (sheet or question_pages or documents)
    return sheet, question_pages, documents, skipped, unreadable


def _grade_questions(req: GradeHomeworkV2Request, sheet, question_pages, documents, skipped, unreadable) -> dict:
    model_images = []
    if homework_vision_client is not None:
        for q in req.questions:
            if q.model_answer_image_url and len(model_images) < MAX_MODEL_ANSWER_IMAGES:
                d = _image_data_url(q.model_answer_image_url)
                if d:
                    model_images.append((q.number, d))
    with_model_image = {number for number, _ in model_images}
    model_captions = [(f"Model answer image for platform question number {n} (teacher's reference, not the student's work):", d)
                      for n, d in model_images]

    header = _homework_header(req)

    def listing(questions):
        return "\n\n".join(_describe_homework_question(q, q.number in with_model_image) for q in questions)

    reads_paper = [q for q in req.questions if q.read_from_images]
    typed_only = [q for q in req.questions if not q.read_from_images]

    jobs, job_pages = [], []
    if typed_only:
        jobs.append((HOMEWORK_TYPED_RULES,
                     header + "\n=== QUESTIONS ===\n" + listing(typed_only) + "\n=== END QUESTIONS ===", []))
        job_pages.append(0)

    pages = sheet + question_pages
    if reads_paper and pages:
        batches = _page_batches(pages)
        for index, batch in enumerate(batches, start=1):
            note = (f"\nThese are batch {index} of {len(batches)} of the student's pages. Report only the questions "
                    f"whose answers appear on THESE pages.\n")
            prompt = header + note + "\n=== QUESTIONS ===\n" + listing(reads_paper) + "\n=== END QUESTIONS ===" + documents
            jobs.append((HOMEWORK_PAGE_RULES, prompt, [(_page_caption(p), p["image"]) for p in batch] + model_captions))
            job_pages.append(len(batch))
    elif reads_paper:
        note = ("\nNote: the student's files could not be read; use confidence 'low' for answers that would be in them.\n"
                if unreadable else "\n")
        jobs.append((HOMEWORK_PAGE_RULES if model_captions else HOMEWORK_TYPED_RULES,
                     header + note + "\n=== QUESTIONS ===\n" + listing(reads_paper) + "\n=== END QUESTIONS ===" + documents,
                     model_captions))
        job_pages.append(0)

    results = _run_all(jobs) if jobs else []
    reports = [r for r in results if r is not None]
    failed = len(results) - len(reports)
    pages_read = sum(n for r, n in zip(results, job_pages) if r is not None)
    return {
        "questions": _merge_question_results(reports, req.questions),
        "score": None,
        "feedback": "\n".join(_summary_lines(reports, req.language)),
        "needs_review": skipped > 0 or unreadable or failed > 0,
        "pages_read": pages_read,
        "pages_skipped": skipped,
    }


def _item_credit(credit, correct) -> float:
    if isinstance(credit, (int, float)) and not isinstance(credit, bool):
        return min(max(float(credit), 0.0), 1.0)
    return 1.0 if correct is True else 0.0


def _item_marks(value) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    return None


def _weighted_share(items) -> float:
    """Share of the homework earned: each item weighs its stated marks; items without marks weigh the average stated
    mark (or 1 when no item states marks)."""
    stated = [i["marks"] for i in items if i["marks"] is not None]
    fallback = sum(stated) / len(stated) if stated else 1.0
    weights = [i["marks"] if i["marks"] is not None else fallback for i in items]
    return sum(i["credit"] * w for i, w in zip(items, weights)) / sum(weights)


def _grade_upload_only(req: GradeHomeworkV2Request, sheet, question_pages, documents, skipped, unreadable) -> dict:
    header = _homework_header(req)
    pages = sheet + question_pages
    batches = _page_batches(pages) if pages else []
    jobs = [(HOMEWORK_UPLOAD_ONLY_RULES,
             header + f"\nThese are batch {i} of {len(batches)} of the student's pages; list every question on them.\n",
             [(_page_caption(p), p["image"]) for p in batch])
            for i, batch in enumerate(batches, start=1)]
    if documents or not pages:
        jobs.append((HOMEWORK_UPLOAD_ONLY_RULES,
                     header + "\nThe student's files (list every question or exercise in them):" + (documents or "\n(nothing readable)"), []))

    results = _run_all(jobs)
    reports = [r for r in results if r is not None]
    failed = len(results) - len(reports)
    pages_read = sum(len(b) for r, b in zip(results, batches) if r is not None)
    items, seen = [], set()
    for data in reports:
        for item in data.get("items") or []:
            label = _clean_text(item.get("label"), 60)
            page = item.get("page")
            key = (label.lower(), str(page))
            if not label or key in seen:
                continue
            seen.add(key)
            confidence = str(item.get("confidence") or "low").strip().lower()
            correct = item.get("correct")
            items.append({
                "label": label,
                "page": item.get("page"),
                "student_answer": str(item.get("student_answer") or "")[:200],
                "correct": correct if isinstance(correct, bool) else None,
                "credit": _item_credit(item.get("credit"), correct),
                "marks": _item_marks(item.get("marks")),
                "confidence": confidence if confidence in CONFIDENCE_LEVELS else "low",
            })

    right = sum(1 for i in items if i["correct"] is True)
    complete = items and not skipped and not failed
    score = round(float(req.total_score) * _weighted_share(items), 2) if complete else None
    unsure = [i["label"] for i in items if i["correct"] is None or i["confidence"] != "high"]
    wrong = [i["label"] for i in items if i["correct"] is False and i["confidence"] == "high"]
    labels = _labels(req.language)

    def listed(names):
        shown = labels["sep"].join(names[:15])
        return shown + (f"{labels['sep']}…" if len(names) > 15 else "")

    lines = []
    if items:
        lines.append(f"{labels['correct']}: {right} {labels['of']} {len(items)}")
    if wrong:
        lines.append(f"{labels['wrong']}: {listed(wrong)}")
    if unsure:
        lines.append(f"{labels['unsure']}: {listed(unsure)}")
    lines += _summary_lines(reports, req.language)
    return {
        "questions": [],
        "items": items,
        "score": score,
        "feedback": "\n".join(lines),
        "needs_review": not items or bool(unsure) or skipped > 0 or unreadable or failed > 0,
        "pages_read": pages_read,
        "pages_skipped": skipped,
    }


@router.post("/homework/grade")
@router.post("/grade-homework-v2", include_in_schema=False)
def grade_homework_v2(req: GradeHomeworkV2Request):
    # Plain def: FastAPI runs it in its threadpool, so the slow downloads and model calls never block other endpoints.
    try:
        sheet, question_pages, documents, skipped, unreadable = _collect_pages(req)
        if req.questions:
            return _grade_questions(req, sheet, question_pages, documents, skipped, unreadable)
        return _grade_upload_only(req, sheet, question_pages, documents, skipped, unreadable)
    except Exception as e:
        print(f"[homework] grading failed: {e!r}", flush=True)
        raise HTTPException(status_code=500, detail="GRADING_FAILED")
