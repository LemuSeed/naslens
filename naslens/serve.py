"""naslens 独立文件服务：让 HTML 相册能看原图、下载原文件。

为什么需要它：
  浏览器把 file:// 页面和 http:// 链接当成跨源，<a download> 会被忽略；
  而 HEIC 浏览器又解不了。所以由本机起一个小服务负责：
    GET /pvs-file/orig/<id>        原图（HEIC 自动转 JPEG，浏览器能看）
    GET /pvs-file/dl/<id>          原始字节（attachment，强制下载）
    GET /pvs-file/health           自检
  只读、只暴露索引库里的路径、且必须落在允许的根目录内。

用法：
  python -m naslens.serve                  # 默认 127.0.0.1:8765
  python -m naslens.serve --port 8800
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import mimetypes
import re
import sqlite3
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import naslens.config as config

FILE_ROUTE = "/pvs-file"
_HEIC_MIME = {"image/heic", "image/heif"}
_EXTRA_MIME = {
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".mov": "video/quicktime",
    ".m4v": "video/x-m4v",
    ".mkv": "video/x-matroska",
    ".3gp": "video/3gpp",
}
_mime_conf = {
    "access-control-allow-origin": "*",
    "access-control-allow-methods": "GET, HEAD, OPTIONS",
    "access-control-allow-headers": "accept, content-type, range",
    "access-control-expose-headers": "content-length, content-type, content-disposition",
}

_heic_cache = Path(tempfile.gettempdir()) / "naslens-heic-cache"
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    _HEIF_OK = True
except Exception:
    _HEIF_OK = False


def _ctype(path: str) -> str:
    ext = Path(path).suffix.lower()
    if ext in _EXTRA_MIME:
        return _EXTRA_MIME[ext]
    guess, _ = mimetypes.guess_type(path)
    return guess or "application/octet-stream"


def _under_root(p: Path, roots: list[str]) -> bool:
    try:
        rp = p.resolve()
    except Exception:
        rp = p
    s = str(rp).lower()
    for root in roots:
        if not root:
            continue
        r = str(Path(root).resolve()).lower().rstrip("\\/")
        if s == r or s.startswith(r + "\\") or s.startswith(r + "/"):
            return True
    return False


def _heic_to_jpeg(src: str, max_edge: int) -> bytes | None:
    """HEIC → JPEG（带磁盘缓存）。缺 pillow-heif 时返回 None 由调用方回退。"""
    if not _HEIF_OK:
        return None
    _heic_cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(f"{src}|{max_edge}".encode()).hexdigest()
    cached = _heic_cache / f"{key}.jpg"
    if cached.exists() and cached.stat().st_size > 0:
        return cached.read_bytes()
    try:
        from PIL import Image, ImageOps

        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_edge, max_edge))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=88, optimize=True)
        data = buf.getvalue()
        cached.write_bytes(data)
        return data
    except Exception:
        return None


class Handler(BaseHTTPRequestHandler):
    server_version = "naslens/1.0"

    def log_message(self, fmt, *args):  # 安静一点
        if self.server.verbose:
            sys.stderr.write("[serve] " + fmt % args + "\n")

    def _json(self, code: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        for k, v in _mime_conf.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _lookup(self, file_id: str):
        db = sqlite3.connect(f"file:{self.server.db_path}?mode=ro", uri=True)
        try:
            row = db.execute(
                "select path from files where id=? and deleted=0", (int(file_id),)
            ).fetchone()
            return row[0] if row else None
        finally:
            db.close()

    def do_OPTIONS(self):
        self.send_response(204)
        for k, v in _mime_conf.items():
            self.send_header(k, v)
        self.end_headers()

    def do_HEAD(self):
        self._handle()

    def do_GET(self):
        self._handle()

    def _handle(self):
        url = urlparse(self.path)
        path_only = url.path
        query = url.query
        m = re.match(rf"^{re.escape(FILE_ROUTE)}/(?P<rest>.*)$", path_only)
        if not m:
            self._json(404, {"ok": False, "error": "not found"})
            return
        rest = m.group("rest").strip("/")

        if rest in ("", "health"):
            try:
                db = sqlite3.connect(f"file:{self.server.db_path}?mode=ro", uri=True)
                n = db.execute("select count(*) from files where deleted=0").fetchone()[0]
                db.close()
                self._json(200, {"ok": True, "service": "naslens",
                                 "index": str(self.server.db_path),
                                 "roots": self.server.roots, "indexedFiles": n})
            except Exception as e:  # noqa: BLE001
                self._json(503, {"ok": False, "error": str(e)})
            return

        mm = re.match(r"^(orig|dl)/(\d+)$", rest)
        if not mm:
            self._json(404, {"ok": False, "error": f"unknown route: {rest}"})
            return
        mode, fid = mm.group(1), mm.group(2)

        try:
            path = self._lookup(fid)
        except Exception as e:  # noqa: BLE001
            self._json(503, {"ok": False, "error": str(e)})
            return
        if not path:
            self._json(404, {"ok": False, "error": f"file_id {fid} not in index"})
            return

        p = Path(path)
        if not _under_root(p, self.server.roots):
            self._json(403, {"ok": False, "error": "path outside allowed roots", "path": path})
            return
        if not p.is_file():
            self._json(404, {"ok": False, "error": "file missing (NAS offline?)", "path": path})
            return

        ext = p.suffix.lower()
        is_heic = ext in (".heic", ".heif")
        qs = parse_qs(query)
        want_jpeg = mode == "orig" and is_heic and qs.get("raw", ["0"])[0] != "1"

        if want_jpeg:
            try:
                mx = int(qs.get("w", ["2000"])[0])
            except ValueError:
                mx = 2000
            data = _heic_to_jpeg(str(p), max(256, min(mx, 6000)))
            if data:
                self.send_response(200)
                self.send_header("content-type", "image/jpeg")
                self.send_header("content-length", str(len(data)))
                self.send_header("cache-control", "private, max-age=3600")
                self.send_header("x-naslens-source", "heic-to-jpeg")
                for k, v in _mime_conf.items():
                    self.send_header(k, v)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
                return

        size = p.stat().st_size
        fname = p.name
        disp = "attachment" if (mode == "dl" or is_heic) else "inline"
        self.send_response(200)
        self.send_header("content-type", _ctype(str(p)))
        self.send_header("content-length", str(size))
        self.send_header("cache-control", "private, max-age=3600")
        self.send_header("accept-ranges", "bytes")
        self.send_header(
            "content-disposition",
            f"{disp}; filename*=UTF-8''{_q(fname)}",
        )
        for k, v in _mime_conf.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(p, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return


def _q(s: str) -> str:
    from urllib.parse import quote

    return quote(s, safe="")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="naslens.serve", description="本地原图服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--db", default=str(config.DB_PATH))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    roots = list(config.DEFAULT_ROOTS)
    if not roots:
        # 没配根目录时：允许索引里出现过的所有盘符/UNC 前缀
        try:
            db = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
            rows = db.execute("select path from files limit 5000").fetchall()
            db.close()
            seen = set()
            for (pth,) in rows:
                s = str(pth)
                if s.startswith("\\\\"):
                    seen.add("\\\\" + s[2:].split("\\")[0])
                elif len(s) > 1 and s[1] == ":":
                    seen.add(s[:2] + "\\")
            roots = sorted(seen)
        except Exception:
            roots = []

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.db_path = Path(args.db)
    httpd.roots = roots
    httpd.verbose = args.verbose
    print(f"naslens serve: http://{args.host}:{args.port}{FILE_ROUTE}/health")
    print(f"  索引: {args.db}")
    print(f"  允许的根: {roots or '（未限制，建议设置 NASLENS_ROOTS）'}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    return 0


if __name__ == "__main__":
    sys.exit(main())
