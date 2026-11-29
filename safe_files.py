import io
import ipaddress
import socket
import time
import zipfile
from urllib.parse import urljoin, urlparse

import requests

MAX_DOWNLOAD_BYTES = 55 * 1024 * 1024
MAX_DOWNLOAD_SECONDS = 90
MAX_REDIRECTS = 3
DOWNLOAD_CHUNK_BYTES = 64 * 1024

MAX_ZIP_ENTRIES = 5000
MAX_ZIP_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_ZIP_RATIO = 100
ZIP_RATIO_MIN_BYTES = 5 * 1024 * 1024

MAX_PDF_PAGES = 300
MAX_PAGE_PIXELS = 4000
PDF_POINTS_PER_INCH = 72


class UnsafeFileError(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def check_office_zip(data: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
    except zipfile.BadZipFile:
        raise UnsafeFileError("FILE_NOT_READABLE")
    if len(entries) > MAX_ZIP_ENTRIES:
        raise UnsafeFileError("FILE_TOO_MANY_PARTS")
    uncompressed = sum(entry.file_size for entry in entries)
    compressed = sum(entry.compress_size for entry in entries)
    if uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
        raise UnsafeFileError("FILE_TOO_LARGE")
    if uncompressed > ZIP_RATIO_MIN_BYTES and uncompressed > MAX_ZIP_RATIO * max(compressed, 1):
        raise UnsafeFileError("FILE_TOO_LARGE")


def _is_public_address(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%")[0])
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def check_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise UnsafeFileError("URL_NOT_ALLOWED")
    try:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        resolved = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    except (OSError, ValueError):
        raise UnsafeFileError("URL_NOT_RESOLVED")
    if not resolved or not all(_is_public_address(info[4][0]) for info in resolved):
        raise UnsafeFileError("URL_NOT_ALLOWED")


def download(url: str, timeout: float = 30, max_bytes: int = MAX_DOWNLOAD_BYTES):
    deadline = time.monotonic() + MAX_DOWNLOAD_SECONDS
    for _ in range(MAX_REDIRECTS + 1):
        check_public_url(url)
        with requests.get(url, stream=True, timeout=timeout, allow_redirects=False) as resp:
            if resp.is_redirect:
                url = urljoin(url, resp.headers["Location"])
                continue
            resp.raise_for_status()
            declared = resp.headers.get("Content-Length") or ""
            if declared.isdigit() and int(declared) > max_bytes:
                raise UnsafeFileError("FILE_TOO_LARGE")
            chunks, size = [], 0
            for chunk in resp.iter_content(DOWNLOAD_CHUNK_BYTES):
                size += len(chunk)
                if size > max_bytes:
                    raise UnsafeFileError("FILE_TOO_LARGE")
                if time.monotonic() > deadline:
                    raise UnsafeFileError("DOWNLOAD_TOO_SLOW")
                chunks.append(chunk)
            return b"".join(chunks), resp.headers.get("Content-Type") or ""
    raise UnsafeFileError("TOO_MANY_REDIRECTS")


def page_render_dpi(page, dpi: int) -> int:
    longest_inches = max(page.rect.width, page.rect.height) / PDF_POINTS_PER_INCH
    if longest_inches * dpi <= MAX_PAGE_PIXELS:
        return dpi
    return max(1, int(MAX_PAGE_PIXELS / longest_inches))
