from fastapi import FastAPI, UploadFile, Form, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import PyPDF2
import docx2txt
from openai import OpenAI
import os
import io
import re
import json
from datetime import datetime
from itertools import islice
from typing import Optional, List
from pydantic import BaseModel

from config import DEEPSEEK_MODEL
from exam_generation import generate_questions, join_pages
from homework import router as homework_router
from platform_assistant import router as platform_assistant_router
from ai_writing import router as ai_writing_router
from student_report import router as student_report_router
from presentation import router as presentation_router, tools_validation_error
from fastapi.exceptions import RequestValidationError
from safe_files import MAX_PDF_PAGES, UnsafeFileError, check_office_zip

CHAT_CALL_TIMEOUT = 150
STT_CALL_TIMEOUT = 60
EXAM_CALL_TIMEOUT = 240

# إعداد العميل لـ DeepSeek
client = OpenAI(
    api_key=os.environ.get('DEEPSEEK_API_KEY'),
    base_url="https://api.deepseek.com",
    timeout=CHAT_CALL_TIMEOUT,
    max_retries=1,
)

# Speech-to-text (OpenAI-compatible /audio/transcriptions). DeepSeek has no STT, so a
# Whisper-compatible provider is used: Groq (default base URL) or api.openai.com.
STT_API_KEY = os.environ.get('STT_API_KEY')
STT_BASE_URL = os.environ.get('STT_BASE_URL', 'https://api.groq.com/openai/v1')
STT_MODEL = os.environ.get('STT_MODEL', 'whisper-large-v3-turbo')
stt_client = OpenAI(api_key=STT_API_KEY, base_url=STT_BASE_URL, timeout=STT_CALL_TIMEOUT, max_retries=1) if STT_API_KEY else None

# Exam generation has its own key and endpoint; homework grading lives in homework.py with its own API.
EXAM_API_KEY = os.environ.get('EXAM_API_KEY') or os.environ.get('DEEPSEEK_API_KEY')
exam_client = OpenAI(
    api_key=EXAM_API_KEY,
    base_url=os.environ.get('EXAM_BASE_URL', 'https://api.deepseek.com'),
    timeout=EXAM_CALL_TIMEOUT,
    max_retries=1,
) if EXAM_API_KEY else None


app = FastAPI()
app.include_router(homework_router)
app.include_router(platform_assistant_router)
app.include_router(ai_writing_router)
app.include_router(student_report_router)
app.include_router(presentation_router)
app.add_exception_handler(RequestValidationError, tools_validation_error)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from service_auth import rejection_reason, service_secret

_PUBLIC_PATHS = {"/health"}


@app.middleware("http")
async def require_service_token(request: Request, call_next):
    secret = service_secret()
    if secret and request.method != "OPTIONS" and request.url.path not in _PUBLIC_PATHS:
        header = request.headers.get("authorization", "")
        token = header[7:].strip() if header[:7].lower() == "bearer " else ""
        reason = rejection_reason(token, secret)
        if reason is not None:
            print(f"[service-auth] 401 reason={reason} path={request.url.path} has_authorization={bool(header)}", flush=True)
            return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
    return await call_next(request)


@app.get("/health")
async def health():
    return {"status": "ok"}

def _detect_upload_kind(data: bytes, filename: str, content_type: str) -> Optional[str]:
    """Return "pdf" / "docx" / None. Content bytes win over the filename, because
    non-ASCII names (e.g. Arabic) can arrive RFC 2047-encoded ("=?utf-8?B?...?=")
    or as "blob", which would hide the real extension."""
    head = data[:1024].lstrip()
    if head.startswith(b"%PDF"):
        return "pdf"
    if data.startswith(b"PK") and b"word/" in data:
        return "docx"
    name = (filename or "").lower()
    ctype = (content_type or "").lower()
    if name.endswith(".pdf") or "pdf" in ctype:
        return "pdf"
    if name.endswith(".docx") or "wordprocessingml" in ctype:
        return "docx"
    return None


def _extract_upload_text(contents: bytes, kind: str) -> str:
    if kind == "pdf":
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(contents))
        return join_pages([page.extract_text() or "" for page in islice(pdf_reader.pages, MAX_PDF_PAGES)])
    check_office_zip(contents)
    return docx2txt.process(io.BytesIO(contents)) or ""


@app.post("/generate-exam")
async def generate_exam(
    request: Request,
    pdf_file: Optional[UploadFile] = None,
    text_content: Optional[str] = Form(None),
    language: str = Form(...),
    level: str = Form(...),
    question_count: int = Form(...),
    notes: Optional[str] = Form(None)
):
    # Accept the file under any form field name (file, pdf, document, ...).
    if pdf_file is None:
        form = await request.form()
        pdf_file = next((v for v in form.values() if isinstance(v, StarletteUploadFile)), None)

    # 1. Extract Text
    source_text = ""
    if pdf_file:
        contents = await pdf_file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="الملف المرفوع فارغ.")
        kind = _detect_upload_kind(contents, pdf_file.filename, pdf_file.content_type)
        if kind is None:
            raise HTTPException(status_code=400, detail="نوع الملف غير مدعوم. يرجى رفع ملف PDF أو Word (.docx).")
        try:
            source_text = await run_in_threadpool(_extract_upload_text, contents, kind)
        except UnsafeFileError as e:
            raise HTTPException(status_code=400, detail=e.code)
        except Exception as e:
            print(f"[generate-exam] file not readable: {e!r}", flush=True)
            raise HTTPException(status_code=400, detail="FILE_NOT_READABLE")

        if not source_text.strip() and not (text_content and text_content.strip()):
            raise HTTPException(
                status_code=400,
                detail="تعذر استخراج نص من الملف (قد يكون الملف صورًا ممسوحة ضوئيًا). يرجى رفع ملف يحتوي على نص قابل للتحديد.",
            )

    if text_content and text_content.strip():
        source_text += "\n" + text_content.strip()

    if not source_text.strip():
        raise HTTPException(status_code=400, detail="لم يتم العثور على محتوى لإنشاء الأسئلة.")

    if exam_client is None:
        raise HTTPException(status_code=503, detail="EXAM_AI_NOT_CONFIGURED")

    try:
        result = await run_in_threadpool(
            generate_questions, exam_client, DEEPSEEK_MODEL, source_text, notes, question_count, language, level)
    except Exception as e:
        print(f"[generate-exam] failed: {e!r}", flush=True)
        raise HTTPException(status_code=500, detail="EXAM_GENERATION_FAILED")

    return {
        "id": 0,
        "name": f"اختبار {level} - {language}",
        "isAutoCorrect": True,
        "createdBy": 1,
        "creationTime": datetime.now().isoformat(),
        "questions": result["questions"],
        "isShowCorrectAnswers": True,
        "mode": result["mode"],
        "unverified": result["unverified"],
    }


# ----------------------------------------------------------------------
# Student chatbot
# This service is called server-to-server by PlatX (.NET), NOT by the
# browser. PlatX authenticates the student, resolves the tenant from the
# JWT, builds the tenant's knowledge base, and sends it here as `context`.
# We only ask DeepSeek to answer from that context.
# The context is sent on every request, ordered stable-first (system rules
# + context, then question) so DeepSeek auto-caches it.
# ----------------------------------------------------------------------


class ChatMessage(BaseModel):
    role: str          # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    context: str = ""                      # tenant knowledge base, built and sent by PlatX
    history: Optional[List[ChatMessage]] = None


CHATBOT_SYSTEM_PROMPT = (
    "أنت مساعد ذكي لمنصة تعليمية. مهمتك الإجابة على أسئلة الطلاب بالاعتماد *فقط* "
    "على المعلومات الموجودة في قسم (معلومات المنصة) أدناه.\n"
    "قواعد مهمة:\n"
    "1. لا تخترع أي معلومة غير موجودة في (معلومات المنصة).\n"
    "2. إذا كان السؤال عن شيء غير موجود في المعلومات (مثل كورس أو معلم غير مذكور)، "
    "قل بوضوح أن هذه المعلومة غير متوفرة حالياً وانصح الطالب بالتواصل مع الإدارة عبر "
    "أرقام التواصل الرسمية.\n"
    "3. لا تعطِ أي أرقام هواتف أو بيانات تواصل شخصية للمعلمين؛ استخدم فقط أرقام التواصل الرسمية للمنصة.\n"
    "4. أجب بنفس لغة الطالب، وبأسلوب ودود ومختصر.\n"
    "5. لا تذكر أنك تقرأ من (معلومات المنصة)؛ فقط أجب بشكل طبيعي."
)


@app.post("/chat")
def chat(req: ChatRequest):
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="السؤال فارغ.")

    knowledge = (req.context or "").strip() or "لا توجد معلومات متاحة حالياً."

    context_block = (
        "=== معلومات المنصة ===\n"
        f"{knowledge}\n"
        "=== نهاية المعلومات ==="
    )

    # stable-first ordering so DeepSeek caches the system rules + knowledge
    messages = [
        {"role": "system", "content": CHATBOT_SYSTEM_PROMPT},
        {"role": "system", "content": context_block},
    ]

    # include recent history so follow-up questions keep context
    if req.history:
        for m in req.history[-10:]:
            if m.role in ("user", "assistant") and m.content.strip():
                messages.append({"role": m.role, "content": m.content})

    messages.append({"role": "user", "content": req.question.strip()})

    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=messages,
            temperature=0.2,
        )
        answer = response.choices[0].message.content.strip()
        return {"answer": answer}
    except Exception as e:
        print(f"[chat] failed: {e!r}", flush=True)
        raise HTTPException(status_code=500, detail="CHAT_FAILED")


# ----------------------------------------------------------------------
# CRM insights
# Called server-to-server by PlatX with a text snapshot of the sales CRM (exact
# totals plus the most recent leads and their logged activities/comments). The
# model answers management questions strictly from that snapshot.
# ----------------------------------------------------------------------

class CrmInsightsRequest(BaseModel):
    question: str
    data: str
    history: Optional[List[ChatMessage]] = None


CRM_INSIGHTS_SYSTEM_PROMPT = (
    "You are a senior sales analyst for PlatX, an Egyptian SaaS company that sells online teaching "
    "platforms to teachers, tutors and academies. You analyse the company's sales CRM and answer the "
    "management team's questions.\n"
    "\n"
    "DATA YOU RECEIVE:\n"
    "- 'EXACT TOTALS' are computed by the database over every lead the user can see. Always use them "
    "for counts and percentages when they answer the question.\n"
    "- 'LEAD DETAILS' lists the most recently updated leads (it may not include every lead; the last line "
    "says how many are included). Each lead line has its status, source, priority, dates, agent, notes and "
    "lost reason, followed by its most recent activities (Note, Call, WhatsApp, Meeting, Email, "
    "StatusChange, Assignment, FollowUp) with what the team wrote.\n"
    "- Lead statuses in pipeline order: New, Contacted, Interested, DemoScheduled, Negotiation, Won, Lost.\n"
    "\n"
    "HOW TO ANSWER:\n"
    "- Base every statement only on the data. Never invent leads, numbers, reasons or quotes.\n"
    "- For 'why' questions (why leads don't convert, what annoys customers, objections), read the lost "
    "reasons, notes and activity comments, group similar reasons into clear themes, and rank them by how "
    "many leads mention each theme. Give the count and percentage for each theme and cite 2-3 example lead "
    "numbers (like #123).\n"
    "- For rates (e.g. meeting no-shows), explain exactly what you counted and the denominator. When the "
    "CRM has no dedicated field for something, infer it from the comments, say that it is inferred, and "
    "base the percentage only on the leads whose comments mention it.\n"
    "- When a percentage comes from the lead details rather than the exact totals, say it is based on the N "
    "leads analysed.\n"
    "- If the data cannot answer the question, say so plainly and suggest what the team should start "
    "recording in the CRM to answer it next time.\n"
    "- End with 2-4 short, concrete recommendations when the question is about a problem.\n"
    "\n"
    "LANGUAGE AND FORMAT:\n"
    "- Reply in the language and dialect of the question (Egyptian Arabic if asked in Egyptian Arabic).\n"
    "- Plain text only: no markdown symbols like #, *, ** or tables. Use short lines, a short title line "
    "when helpful, and '- ' at the start of list items.\n"
    "- Be concise and specific; lead with the direct answer."
)


@app.post("/crm-insights")
def crm_insights(req: CrmInsightsRequest):
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="EMPTY_QUESTION")

    data_block = (
        "=== CRM SNAPSHOT ===\n"
        f"{(req.data or '').strip() or 'No CRM data.'}\n"
        "=== END OF CRM SNAPSHOT ==="
    )

    messages = [
        {"role": "system", "content": CRM_INSIGHTS_SYSTEM_PROMPT},
        {"role": "system", "content": data_block},
    ]
    if req.history:
        for m in req.history[-10:]:
            if m.role in ("user", "assistant") and m.content.strip():
                messages.append({"role": m.role, "content": m.content})
    messages.append({"role": "user", "content": req.question.strip()})

    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=messages,
            temperature=0.2,
        )
        return {"answer": response.choices[0].message.content.strip()}
    except Exception as e:
        print(f"[crm-insights] failed: {e!r}", flush=True)
        raise HTTPException(status_code=500, detail="CRM_INSIGHTS_FAILED")


# ----------------------------------------------------------------------
# Voice student registration
# Called server-to-server by PlatX after a student records a voice note on the
# register screen. Audio is transcribed (STT), then DeepSeek merges the transcript
# into the signup form (name / email / password) and asks for what is still missing.
# ----------------------------------------------------------------------

STUDENT_FIELD_KEYS = ("firstName", "lastName", "email", "password")
PASSWORD_PATTERN = re.compile(r"^[A-Za-z0-9]{8,}$")

VOICE_STUDENT_SYSTEM_PROMPT = (
    "You are a smart voice form-filling assistant for a student sign-up form on an educational platform. "
    "The student speaks in Arabic, English, or a mix. You receive the transcript of their latest recording "
    "plus the fields already collected in earlier recordings, and you return the updated form.\n"
    "\n"
    "FORM FIELDS: firstName, lastName, email, password.\n"
    "\n"
    "MERGING & UPDATES:\n"
    "- Start from the previously collected fields and apply what the new transcript says.\n"
    "- The student may correct or update anything (\"change my last name to Ali\", \"غيّر الإيميل\", \"no, it's ...\", "
    "\"my name is actually ...\"): the newest statement wins.\n"
    "- The student may remove a field (\"remove the email\", \"امسح الباسورد\"): set it to null.\n"
    "- Fields not mentioned in the transcript stay exactly as previously collected.\n"
    "- Never invent a value. If something is unclear or was not said, leave it null.\n"
    "\n"
    "LANGUAGE:\n"
    "- Default is English: write firstName and lastName in Latin letters (transliterate Arabic names, e.g. "
    "محمد -> Mohamed, أحمد -> Ahmed, فاطمة -> Fatma) and write followUpQuestion in English.\n"
    "- Only if the student explicitly asks for Arabic (\"بالعربي\", \"اكتب اسمي بالعربي\", \"in Arabic\") keep the names in "
    "Arabic script and write followUpQuestion in Arabic. Keep that choice for the rest of the conversation "
    "(if previously collected names are in Arabic script, the student already chose Arabic).\n"
    "\n"
    "NORMALIZATION:\n"
    "- Spelled-out letters (\"m o h a m e d\", \"ميم واو حاء\") are joined into one word.\n"
    "- Numbers spoken as words (\"one two three\", \"واحد اثنين ثلاثة\", \"خمسة\") become digits.\n"
    "- email: lower-case; \"at\"/\"آت\" -> \"@\", \"dot\"/\"نقطة\" -> \".\", \"underscore\"/\"شرطة سفلية\" -> \"_\", "
    "\"dash\"/\"شرطة\" -> \"-\"; remove spaces; if only a well-known provider is said (gmail, yahoo, hotmail, "
    "outlook, icloud) without a TLD, append \".com\".\n"
    "- password: the value the student says after \"password\"/\"كلمة السر\"/\"الباسورد\"/\"كلمة المرور\"; join spoken "
    "letters and digits, remove spaces, keep the letter case the student states (\"capital A\" -> \"A\"; default lower-case). "
    "The password must be 8+ characters using ONLY English letters and digits. If what was said violates that "
    "(too short, spaces, symbols, Arabic letters), set password to null and explain the rule in followUpQuestion.\n"
    "- Capitalize the first letter of Latin names.\n"
    "\n"
    "OUTPUT: return ONLY a JSON object:\n"
    "{\"fields\": {\"firstName\": ..., \"lastName\": ..., \"email\": ..., \"password\": ...}, "
    "\"missingFields\": [...], \"followUpQuestion\": \"...\"}\n"
    "- missingFields: which of the four fields are still null.\n"
    "- followUpQuestion: one short friendly sentence. If fields are missing, ask for all of them in one sentence. "
    "If a value looks doubtful (unusual email, odd spelling) ask the student to confirm it. If everything is complete, "
    "briefly summarize name and email (never repeat the password) and ask them to review and submit."
)


def _transcribe_audio(upload: UploadFile, language: str) -> str:
    if stt_client is None:
        raise HTTPException(status_code=503, detail="STT_NOT_CONFIGURED")
    raw = upload.file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="EMPTY_AUDIO")
    filename = upload.filename or "voice.webm"
    kwargs = {"model": STT_MODEL, "file": (filename, raw, upload.content_type or "application/octet-stream")}
    if language in ("ar", "en"):
        kwargs["language"] = language
    try:
        result = stt_client.audio.transcriptions.create(**kwargs)
    except Exception as e:
        print(f"[voice-student] transcription failed: {e!r}", flush=True)
        raise HTTPException(status_code=502, detail="STT_FAILED")
    return (getattr(result, "text", None) or "").strip()


def _parse_json_arg(value: Optional[str], default):
    if not value:
        return default
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return default
    return parsed if isinstance(parsed, type(default)) else default


def _normalize_student_fields(raw_fields) -> dict:
    fields = {key: None for key in STUDENT_FIELD_KEYS}
    if not isinstance(raw_fields, dict):
        return fields
    for key in STUDENT_FIELD_KEYS:
        value = raw_fields.get(key)
        if isinstance(value, (int, float)):
            value = str(value)
        if not isinstance(value, str):
            continue
        value = value.strip()
        if key == "email":
            value = value.replace(" ", "").lower()
        elif key == "password":
            value = value.replace(" ", "")
            if not PASSWORD_PATTERN.match(value):
                value = ""
        fields[key] = value or None
    return fields


@app.post("/voice-student")
def voice_student(
    audio: Optional[UploadFile] = None,
    transcript: Optional[str] = Form(None),
    language: str = Form("auto"),
    current_fields: Optional[str] = Form(None),
):
    language = (language or "auto").lower()
    spoken_text = (transcript or "").strip()
    if audio is not None:
        spoken_text = " ".join(part for part in (spoken_text, _transcribe_audio(audio, language)) if part).strip()
    if not spoken_text:
        raise HTTPException(status_code=400, detail="NO_SPEECH")

    known_fields = {
        key: value for key, value in _parse_json_arg(current_fields, {}).items()
        if key in STUDENT_FIELD_KEYS and isinstance(value, str) and value.strip()
    }

    user_prompt = (
        f"Previously collected fields:\n{json.dumps(known_fields, ensure_ascii=False)}\n"
        f"Transcript of the new recording:\n{spoken_text[:4000]}"
    )

    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[
                {"role": "system", "content": VOICE_STUDENT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        ai_data = json.loads(response.choices[0].message.content.strip())
    except Exception as e:
        print(f"[voice-student] failed: {e!r}", flush=True)
        raise HTTPException(status_code=500, detail="VOICE_STUDENT_FAILED")

    fields = _normalize_student_fields(ai_data.get("fields"))
    missing = [key for key in STUDENT_FIELD_KEYS if not fields.get(key)]
    follow_up = ai_data.get("followUpQuestion")
    return {
        "transcript": spoken_text,
        "fields": fields,
        "missingFields": missing,
        "followUpQuestion": follow_up.strip() if isinstance(follow_up, str) else "",
        "isComplete": len(missing) == 0,
    }
