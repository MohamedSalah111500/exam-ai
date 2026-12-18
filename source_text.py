import io
import logging
import multiprocessing
import re
import zipfile
from typing import List

import pymupdf
from lxml import etree

from exam_generation import join_pages
from safe_files import MAX_PDF_PAGES, UnsafeFileError, check_office_zip

logger = logging.getLogger(__name__)

MAX_SOURCE_CHARS = 60000
MAX_SOURCE_XML_BYTES = 20 * 1024 * 1024
EXTRACT_SECONDS = 30
EXTRACT_MEMORY_BYTES = 1024 * 1024 * 1024

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_SLIDE = re.compile(r"^ppt/slides/slide(\d+)\.xml$")
_METHOD = "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
_CONTEXT = multiprocessing.get_context(_METHOD)


class _CappedReader(io.RawIOBase):
    def __init__(self, stream, budget: List[int]):
        self.stream = stream
        self.budget = budget

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        chunk = self.stream.read(min(len(buffer), 64 * 1024))
        self.budget[0] -= len(chunk)
        if self.budget[0] < 0:
            raise UnsafeFileError("SOURCE_TOO_LARGE")
        buffer[:len(chunk)] = chunk
        return len(chunk)


class _Collector:
    def __init__(self, limit: int = MAX_SOURCE_CHARS):
        self.parts: List[str] = []
        self.size = 0
        self.limit = limit

    @property
    def full(self) -> bool:
        return self.size > self.limit

    def add(self, text: str) -> None:
        if text and not self.full:
            self.parts.append(text)
            self.size += len(text)

    def text(self) -> str:
        return "".join(self.parts)[:self.limit + 1]


def _xml_text(stream, paragraph: str, text: str, breaks: dict, collector: _Collector) -> None:
    tags = {paragraph, text, *breaks}
    for _, element in etree.iterparse(stream, events=("end",), tag=tags, resolve_entities=False,
                                      no_network=True, load_dtd=False, huge_tree=False):
        if element.tag == text:
            collector.add(element.text or "")
        elif element.tag in breaks:
            collector.add(breaks[element.tag])
        else:
            collector.add("\n")
            element.clear(keep_tail=False)
        if collector.full:
            return


def _office_text(data: bytes) -> str:
    try:
        check_office_zip(data)
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (UnsafeFileError, zipfile.BadZipFile) as exc:
        code = getattr(exc, "code", "FILE_NOT_READABLE")
        raise UnsafeFileError("SOURCE_UNREADABLE" if code == "FILE_NOT_READABLE" else code)
    collector, budget = _Collector(), [MAX_SOURCE_XML_BYTES]
    with archive:
        names = archive.namelist()
        if "word/document.xml" in names:
            parts = ["word/document.xml"]
            tags = (f"{_W}p", f"{_W}t", {f"{_W}tab": "\t", f"{_W}br": "\n", f"{_W}cr": "\n"})
        elif "ppt/presentation.xml" in names:
            parts = sorted((n for n in names if _SLIDE.match(n)), key=lambda n: int(_SLIDE.match(n).group(1)))
            tags = (f"{_A}p", f"{_A}t", {f"{_A}br": "\n"})
        else:
            raise UnsafeFileError("SOURCE_TYPE_NOT_SUPPORTED")
        for name in parts:
            with archive.open(name) as raw:
                _xml_text(io.BufferedReader(_CappedReader(raw, budget)), *tags, collector)
            collector.add("\n")
            if collector.full:
                break
    return re.sub(r"\n{3,}", "\n\n", collector.text())


def _pdf_text(data: bytes) -> str:
    pages, size = [], 0
    with pymupdf.open(stream=data, filetype="pdf") as document:
        for index in range(min(document.page_count, MAX_PDF_PAGES)):
            pages.append(document[index].get_text())
            size += len(pages[-1])
            if size > MAX_SOURCE_CHARS:
                break
    return join_pages(pages)


def _decode(data: bytes) -> str:
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8", errors="replace")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("cp1256", errors="replace")


def extract_source(data: bytes, filename: str) -> str:
    if b"%PDF" in data[:1024]:
        return _pdf_text(data[data.find(b"%PDF"):])
    if data[:2] == b"PK":
        return _office_text(data)
    if (filename or "").lower().endswith(".txt"):
        return _decode(data[:MAX_SOURCE_CHARS * 4])
    raise UnsafeFileError("SOURCE_TYPE_NOT_SUPPORTED")


def _limit_memory() -> None:
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (EXTRACT_MEMORY_BYTES, EXTRACT_MEMORY_BYTES))
    except (ImportError, ValueError, OSError):
        pass


def _worker(connection, data: bytes, filename: str) -> None:
    _limit_memory()
    try:
        connection.send(("ok", extract_source(data, filename)))
    except UnsafeFileError as exc:
        connection.send(("unsafe", exc.code))
    except BaseException as exc:
        connection.send(("error", repr(exc)[:300]))
    finally:
        connection.close()


def extract_isolated(data: bytes, filename: str, seconds: float = EXTRACT_SECONDS) -> str:
    receiver, sender = _CONTEXT.Pipe(duplex=False)
    process = _CONTEXT.Process(target=_worker, args=(sender, data, filename), daemon=True)
    try:
        process.start()
        sender.close()
        if not receiver.poll(seconds):
            raise UnsafeFileError("SOURCE_UNREADABLE")
        status, value = receiver.recv()
    except EOFError:
        raise UnsafeFileError("SOURCE_UNREADABLE")
    finally:
        if process.is_alive():
            process.kill()
        process.join(5)
        receiver.close()
    if status == "unsafe":
        raise UnsafeFileError(value)
    if status == "error":
        logger.warning("Source file not readable: %s", value)
        raise UnsafeFileError("SOURCE_UNREADABLE")
    return value
