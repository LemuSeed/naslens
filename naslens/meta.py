#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""meta.py — 照片/视频元数据抽取 + 缩略图。

职责（只写本机索引库与缩略图，**绝不写 NAS**）：
  * 照片：Pillow(+pillow_heif) 读 EXIF
      - 拍摄时间优先级：DateTimeOriginal(36867) > DateTimeDigitized(36868) > DateTime(306)
      - 全都没有 → 退回文件 mtime，taken_src='file'
      - GPS → 十进制度（gps_lat/gps_lon），并带 src='exif_gps'
      - 相机 make/model、宽高（按方向 6/8 交换）
  * 视频：ffprobe
      - duration = format=duration
      - 时间优先级：Apple 的 format_tags=com.apple.quicktime.creationdate（**本地墙钟时间，EXIF 语义**）
        > creation_time（UTC，转本地时区）> 文件 mtime
      - 也顺手解析 com.apple.quicktime.location.ISO6709 / make / model
  * 缩略图：写 config.THUMB_DIR/{file_id}.jpg，长边 320，JPEG q80；视频取第 1.0 秒的帧
    （第 1 秒抽不到帧时依次退 0.0 / 中点 / 3.0 秒）

**同时保留两种时间**（用户强调"文件生成时间经常被复制工具打乱"）：
  files.mtime 由 scanner 记录（文件系统时间），files.taken_at / taken_src 是拍摄时间与其来源，
  两者都不覆盖，检索时按 taken_at，需要"文件时间"时用 mtime。

用法：
  python meta.py --limit 50                 # 处理 status='new' 的图片记录
  python meta.py --kind video --limit 5     # 只处理视频
  python meta.py --kind all
  python meta.py --redo                    # 连同已 done 的也重新抽（幂等）
  python meta.py --limit 5 --reindex       # 处理本库全部记录（测试用）
  python -m naslens.cli meta --db <path>    # 指定库（默认 config.DB_PATH）

单文件失败不会中断：写 files.err，继续下一个。
"""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import naslens.config as config  # noqa: E402
import naslens.db as db  # noqa: E402

from PIL import Image, ImageOps, ImageSequence  # noqa: E402

Image.MAX_IMAGE_PIXELS = None  # NAS 上偶有超大拼接图，别让 Pillow 抛 DecompressionBomb

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_OK = True
except Exception:  # pragma: no cover
    HEIF_OK = False

DEFAULT_LONG_EDGE = 320
JPEG_QUALITY = 80

# EXIF tag
TAG_MAKE = 271
TAG_MODEL = 272
TAG_ORIENTATION = 274
TAG_DATETIME = 306
TAG_EXIF_IFD = 34665
TAG_GPS_IFD = 34853
TAG_DTO = 36867        # DateTimeOriginal
TAG_DTD = 36868        # DateTimeDigitized
TAG_PIXEL_X = 40962
TAG_PIXEL_Y = 40963

# 这些"文件名"在 NAS 上其实是已上传/已备份状态，真实拍摄时间大多不可信
_UNTRUSTED_DATE_BITS = {"NOEXIF", "NO-MNT"}

CREATION_AFTER_MTIME_TOL = 3 * 86400  # creation 比 mtime 晚 3 天以上 → 认为是复制时间，丢弃


# ---------------------------------------------------------------- 小工具
def _now():
    return time.time()


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def _is_net_fs(path):
    """NAS / 网络盘：拿不到可靠的创建时间。"""
    s = str(path)
    return s.upper().startswith(("\\\\", "X:", "Z:", "Y:")) or "nas" in s.lower()


def _parse_exif_dt(v):
    """'2022:01:01 09:15:08' -> datetime；非法/全零返回 None。"""
    if not v:
        return None
    if isinstance(v, bytes):
        v = v.decode("ascii", "replace")
    v = str(v).strip().strip("\x00")
    if not v or v.startswith("0000") or len(v) < 19:
        return None
    try:
        dt = datetime.strptime(v[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None
    if dt.year < 1970:
        return None
    return dt


def _ts_to_iso(ts):
    if ts is None:
        return None
    try:
        return _iso(datetime.fromtimestamp(float(ts)))
    except (OverflowError, OSError, ValueError):
        return None


def _rational_deg(seq, ref):
    """EXIF GPS 的 ((d,1),(m,1),(s,100)) 或 (34.0, 1.0, 4.01) -> 十进制度。"""
    try:
        vals = [float(x) for x in seq]
    except (TypeError, ValueError):
        return None
    if len(vals) != 3:
        return None
    d, m, s = vals
    deg = d + m / 60.0 + s / 3600.0
    if isinstance(ref, bytes):
        ref = ref.decode("ascii", "replace")
    ref = (ref or "").strip().upper()[:1]
    if ref in ("S", "W"):
        deg = -deg
    if not (-180.0 <= deg <= 360.0):
        return None
    return round(deg, 6)


def _clean(v):
    if v is None:
        return None
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    v = str(v).strip().strip("\x00")
    return v or None


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f or f < 0:  # NaN / 负
        return None
    return int(round(f))


def _parse_iso6709(s):
    """'+40.3743-105.4970+2281.764/' -> (lat, lon)；也支持 '+40.3743+105.4970/'。"""
    s = _clean(s)
    if not s:
        return None
    body = s.rstrip("/").replace(" ", "")
    i = 0
    fields = []
    while i < len(body) and len(fields) < 2:
        sign = body[i]
        if sign not in "+-":
            return None
        i += 1
        j = i
        while j < len(body) and body[j] not in "+-/":
            j += 1
        try:
            fields.append(float(body[i:j]) * (-1 if sign == "-" else 1))
        except ValueError:
            return None
        i = j
    if len(fields) != 2:
        return None
    lat, lon = fields
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return round(lat, 6), round(lon, 6)


def _file_times(p):
    st = os.stat(p)
    return st.st_mtime, getattr(st, "st_ctime", None)


def walk_size(p):
    """文件大小（NAS 上 stat 可能慢，失败就返回 None）。"""
    try:
        return os.path.getsize(p)
    except OSError:
        return None


# ---------------------------------------------------------------- 元数据抽取
def read_image_meta(path):
    """返回 dict：taken_at/taken_src/gps_lat/gps_lon/camera_make/camera_model/width/height + 依据。"""
    path = str(path)
    out = {
        "taken_at": None, "taken_src": None,
        "gps_lat": None, "gps_lon": None,
        "camera_make": None, "camera_model": None,
        "width": None, "height": None,
        "exif_dto": None, "exif_dtd": None, "exif_dt": None,
        "exif_offset": None, "exif_orientation": None,
        "had_exif": False, "note": None,
    }
    exif = None
    warnings = []
    try:
        with Image.open(path) as im:
            im.load() if os.path.getsize(path) < 8 * 1024 * 1024 else None  # 小图顺带校验可解码
            try:
                exif = im.getexif()
            except Exception as e:  # 损坏的 EXIF 不该毁掉整条记录
                warnings.append("exif_read:%s" % type(e).__name__)
                exif = None
            w, h = im.size
            out["width"], out["height"] = w, h
            if exif:
                out["had_exif"] = bool(len(exif))
                exif_ifd = {}
                try:
                    exif_ifd = exif.get_ifd(TAG_EXIF_IFD) or {}
                except Exception:
                    exif_ifd = {}
                out["exif_dto"] = exif_ifd.get(TAG_DTO)
                out["exif_dtd"] = exif_ifd.get(TAG_DTD)
                out["exif_dt"] = exif.get(TAG_DATETIME)
                out["exif_offset"] = exif_ifd.get(36881)  # OffsetTimeOriginal
                orientation = exif.get(TAG_ORIENTATION)
                out["exif_orientation"] = orientation
                if orientation in (6, 8):
                    out["width"], out["height"] = h, w
                px = _num(exif_ifd.get(TAG_PIXEL_X)) or _num(im.info.get("OriginalHeight"))
                py = _num(exif_ifd.get(TAG_PIXEL_Y))
                if orientation in (6, 8) and px and py:
                    out["width"], out["height"] = py, px
                elif px and py and out["width"] is None:
                    out["width"], out["height"] = px, py
                out["camera_make"] = _clean(exif.get(TAG_MAKE)) or _clean(exif_ifd.get(271))
                out["camera_model"] = _clean(exif.get(TAG_MODEL)) or _clean(exif_ifd.get(272))
                try:
                    gps = exif.get_ifd(TAG_GPS_IFD) or {}
                except Exception:
                    gps = {}
                if gps:
                    lat = _rational_deg(gps.get(2), gps.get(1))
                    lon = _rational_deg(gps.get(4), gps.get(3))
                    if lat is not None and lon is not None:
                        out["gps_lat"], out["gps_lon"] = lat, lon
                    else:
                        warnings.append("gps_unparsed")
    except Exception as e:
        # 有的 NAS 文件 Pillow 打不开（HEIC 未注册/文件截断），但仍可用 ffprobe 兜底宽高
        warnings.append("pillow:%s:%s" % (type(e).__name__, str(e)[:80]))

    # ---- 拍摄时间
    dt = None
    for v in (out["exif_dto"], out["exif_dtd"], out["exif_dt"]):
        dt = _parse_exif_dt(v)
        if dt is not None:
            break
    if dt is not None:
        out["taken_at"] = _iso(dt)
        out["taken_src"] = "exif"
    else:
        mtime, _ctime = _file_times(path)
        out["taken_at"] = _ts_to_iso(mtime)
        out["taken_src"] = "file"

    if out["gps_lat"] is not None:
        out["taken_src"] = "exif_gps"
    if warnings:
        out["note"] = ";".join(warnings)
    return out


def _ffprobe_json(path, what):
    ffprobe = shutil.which("ffprobe") or config.MODEL_DIR.parent.joinpath("_no_ffprobe").as_posix()
    cmd = [
        ffprobe, "-v", "error", "-print_format", "json",
        "-show_entries", what, str(path),
    ]
    # 不用 shell；路径含中文/空格由参数列表天然支持
    r = subprocess.run(
        cmd, capture_output=True, timeout=120,
        encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if r.returncode != 0:
        raise RuntimeError("ffprobe_rc=%d %s" % (r.returncode, (r.stderr or "").strip()[:160]))
    txt = (r.stdout or "").strip()
    if not txt:
        return {}
    return json.loads(txt)


def read_video_meta(path):
    """视频元数据：ffprobe（format=duration, format_tags=creation_time + 更多有用 tags）。"""
    path = str(path)
    out = {
        "taken_at": None, "taken_src": None,
        "gps_lat": None, "gps_lon": None,
        "camera_make": None, "camera_model": None,
        "width": None, "height": None, "duration": None,
        "ts_raw": None, "ts_kind": None, "note": None,
    }
    warnings = []
    data = {}
    try:
        data = _ffprobe_json(
            path,
            "format=duration:format_tags=creation_time"
            ":stream=codec_type,width,height:stream_tags=rotate"
            ":format_tags=com.apple.quicktime.creationdate"
            ":format_tags=com.apple.quicktime.location.ISO6709"
            ":format_tags=com.apple.quicktime.make"
            ":format_tags=com.apple.quicktime.model",
        )
    except Exception as e:
        warnings.append("ffprobe:%s" % str(e)[:100])

    fmt = data.get("format") or {}
    tags = {str(k).lower(): v for k, v in (fmt.get("tags") or {}).items()}
    try:
        out["duration"] = round(float(fmt.get("duration")), 3)
    except (TypeError, ValueError):
        out["duration"] = None

    for s in data.get("streams") or []:
        if s.get("codec_type") == "video" and out["width"] is None:
            try:
                out["width"] = int(s.get("width"))
                out["height"] = int(s.get("height"))
            except (TypeError, ValueError):
                pass
            rot = None
            try:
                rot = int(float((s.get("tags") or {}).get("rotate") or 0))
            except (TypeError, ValueError):
                rot = 0
            if rot in (90, 270) and out["width"]:
                out["width"], out["height"] = out["height"], out["width"]

    if out["duration"] is None or out["width"] is None:
        if not warnings:
            warnings.append("ffprobe_no_video_stream")

    out["camera_make"] = _clean(tags.get("com.apple.quicktime.make"))
    out["camera_model"] = _clean(tags.get("com.apple.quicktime.model"))
    loc = _parse_iso6709(tags.get("com.apple.quicktime.location.iso6709"))
    if loc:
        out["gps_lat"], out["gps_lon"] = loc

    # ---- 拍摄时间：Apple creationdate(本地墙钟) > creation_time(UTC) > mtime
    mtime, ctime = _file_times(path)
    dt = None
    apple_date = tags.get("com.apple.quicktime.creationdate")
    if apple_date:
        parsed = _parse_iso8601(apple_date)
        if parsed is not None:
            dt = parsed[0]
            out["ts_raw"] = apple_date
            out["ts_kind"] = "apple_local"
    if dt is None:
        ct = tags.get("creation_time")
        if ct:
            parsed = _parse_iso8601(ct)
            if parsed is not None:
                dt, tz = parsed
                out["ts_raw"] = ct
                out["ts_kind"] = "utc"
                if tz is not None and tz.utcoffset() is not None:
                    dt = dt.astimezone()  # 带偏移 → 转本地墙钟
                else:
                    dt = datetime.fromtimestamp(dt.replace(tzinfo=timezone.utc).timestamp())
                warnings.append("creation_time_utc")
    if dt is not None:
        out["taken_at"] = _iso(dt)
        out["taken_src"] = "exif_gps" if out["gps_lat"] is not None else "exif"
        if ctime is not None and dt.timestamp() - float(ctime) > CREATION_AFTER_MTIME_TOL and not _is_net_fs(path):
            warnings.append("creation_much_later_than_filetime")
    else:
        out["taken_at"] = _ts_to_iso(mtime)
        out["taken_src"] = "file"
        out["ts_kind"] = "mtime"
        warnings.append("no_creation_time")
    if warnings:
        out["note"] = ";".join(warnings)
    return out


def _parse_iso8601(s):
    """'2022-06-14T15:23:30-0600' / '2022-11-12T07:10:08.000000Z' -> (datetime, tz)。"""
    s = _clean(s)
    if not s:
        return None
    t = s.replace("Z", "+00:00")
    if len(t) >= 5 and t[-5] in "+-" and t[-4:].isdigit():
        t = t[:-2] + ":" + t[-2:]  # -0600 -> -06:00
    try:
        from datetime import timezone as _tz
        import re

        m = re.search(r"([+-])(\d{2}):(\d{2})$", t)
        tz = None
        if m:
            sign = 1 if m.group(1) == "+" else -1
            off = sign * (int(m.group(2)) * 60 + int(m.group(3)))
            tz = _tz(_timedelta_minutes(off))
        dt = datetime.fromisoformat(t.replace(" ", "T"))
        return dt, tz
    except Exception:
        return None


def _timedelta_minutes(minutes):
    from datetime import timedelta

    return timedelta(minutes=minutes)


# ---------------------------------------------------------------- 缩略图
def make_thumb(path, file_id, long_edge=DEFAULT_LONG_EDGE, kind="image", duration=None):
    """生成 config.THUMB_DIR/{file_id}.jpg，返回 (输出路径, 源宽, 源高)。

    图片：Pillow（EXIF 方向归一）。视频：ffmpeg 取第 1.0 秒帧，失败依次退兜底时间点。
    """
    config.THUMB_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(config.THUMB_DIR) / ("%s.jpg" % file_id)
    tmp_path = out_path.with_suffix(".jpg.tmp")
    if kind == "video":
        _video_thumb(path, tmp_path, long_edge, duration)
    else:
        _image_thumb(path, tmp_path, long_edge)
    os.replace(tmp_path, out_path)
    with Image.open(out_path) as t:
        tw, th = t.size
    return str(out_path), tw, th


def _fit_long_edge(w, h, long_edge):
    scale = float(long_edge) / max(w, h)
    if scale > 1.0:
        scale = 1.0
    return max(1, int(round(w * scale))), max(1, int(round(h * scale)))


def _image_thumb(path, tmp_path, long_edge):
    with Image.open(str(path)) as im:
        im = ImageOps.exif_transpose(im)
        if getattr(im, "is_animated", False):
            im.seek(0)
        im = im.convert("RGB")
        nw, nh = _fit_long_edge(im.width, im.height, long_edge)
        im = im.resize((nw, nh), Image.LANCZOS)
        im.save(str(tmp_path), "JPEG", quality=JPEG_QUALITY, optimize=True)


def _ffmpeg_frame(src, dst, at_seconds, long_edge):
    ffmpeg = shutil.which("ffmpeg")
    cmd = [
        ffmpeg, "-v", "error", "-nostdin", "-y",
        "-ss", "%.3f" % at_seconds, "-i", str(src),
        "-frames:v", "1",
        "-vf", "scale='if(gt(iw,ih),%d,-2)':'if(gt(ih,iw),%d,-2)'" % (long_edge, long_edge),
        "-q:v", "3",
        "-an", "-sn", "-dn",
        str(dst),
    ]
    r = subprocess.run(
        cmd, capture_output=True, timeout=180,
        encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    ok = Path(dst).exists() and Path(dst).stat().st_size > 512
    if not ok:
        raise RuntimeError("ffmpeg_no_frame: %s" % ((r.stderr or "").strip().splitlines() or ["?"])[-1][:160])
    return True


def _video_thumb(path, tmp_path, long_edge, duration=None):
    """优先取第 1.0 秒的帧；抽不到再依次退 0.0 / 中点 / 3.0 / 片尾前 0.4 秒。

    ffmpeg 按输出扩展名选封装，所以中间文件必须叫 .jpg（调用方传 xxx.jpg.tmp 会自动改名）。
    """
    tmp_path = Path(tmp_path)
    frame_path = tmp_path.with_name("frame_%d.jpg" % os.getpid()) if tmp_path.suffix.lower() != ".jpg" else tmp_path
    cands = [1.0]
    if duration is not None:
        cands += [0.0, max(0.0, min(float(duration) / 2.0, 5.0)), 3.0, max(0.0, float(duration) - 0.4)]
    else:
        cands += [0.0, 3.0]
    seen = []
    last_err = None
    try:
        for t in cands:
            if t in seen:
                continue
            seen.append(t)
            try:
                _ffmpeg_frame(path, frame_path, t, long_edge)
                with Image.open(frame_path) as im:  # 统一重编码成规范 JPEG
                    im = im.convert("RGB")
                    im.save(str(tmp_path), "JPEG", quality=JPEG_QUALITY, optimize=True)
                return t
            except Exception as e:
                last_err = e
    finally:
        if frame_path != tmp_path and frame_path.exists():
            try:
                frame_path.unlink()
            except OSError:
                pass
    if Path(tmp_path).exists():
        try:
            Path(tmp_path).unlink()
        except OSError:
            pass
    raise RuntimeError(str(last_err)[:200])


# ---------------------------------------------------------------- 入库
def _row_get(row, key, default=None):
    try:
        return row[key]
    except (IndexError, KeyError):
        return default


def enrich_one(con, file_row, long_edge=DEFAULT_LONG_EDGE, thumbs=True, update_status=False):
    """抽一条 files 记录的全部元数据并写回；失败返回 False 且写 err（不抛）。"""
    fid = _row_get(file_row, "id")
    path = _row_get(file_row, "path")
    kind = (_row_get(file_row, "kind") or "image").lower()
    started = _now()
    try:
        if not path or not os.path.exists(path):
            raise RuntimeError("file_not_found")
        if kind == "video":
            m = read_video_meta(path)
        else:
            m = read_image_meta(path)
        thumb_err = None
        if thumbs:
            try:
                make_thumb(path, fid, long_edge=long_edge, kind=kind, duration=m.get("duration"))
            except Exception as e:
                thumb_err = "thumb:%s" % (str(e)[:160])
        note = ";".join(x for x in (m.get("note"), thumb_err) if x) or None
        sets = {
            "taken_at": m.get("taken_at"),
            "taken_src": m.get("taken_src"),
            "gps_lat": m.get("gps_lat"),
            "gps_lon": m.get("gps_lon"),
            "camera_make": m.get("camera_make"),
            "camera_model": m.get("camera_model"),
            "width": m.get("width"),
            "height": m.get("height"),
            "err": note,
            "updated_at": _now(),
        }
        if kind == "video":
            sets["duration"] = m.get("duration")
        cols = ", ".join("%s=?" % k for k in sets)
        con.execute("UPDATE files SET %s WHERE id=?" % cols, list(sets.values()) + [fid])
        if update_status:
            con.execute(
                "UPDATE files SET status=?, updated_at=? WHERE id=?",
                ("error" if thumb_err else "done", _now(), fid),
            )
        return thumb_err is None
    except Exception as e:
        err = ("meta:%s:%s" % (type(e).__name__, str(e)[:200]))[:400]
        try:
            con.execute("UPDATE files SET err=?, updated_at=? WHERE id=?", (err, _now(), fid))
            if update_status:
                con.execute("UPDATE files SET status='error' WHERE id=?", (fid,))
            con.commit()
        except Exception:
            pass
        return False
    finally:
        _ = started


def _select_con(args):
    """选库：--staffile 指定；--root 给了且不是 config.DEFAULT_ROOTS 时，用该 root 对应的库。"""
    db_path = args.dbfile
    if db_path is None and args.root:
        root_norm = args.root.rstrip("\\/").lower() + "\\"
        if all(root_norm != r.rstrip("\\/").lower() + "\\" for r in config.DEFAULT_ROOTS):
            db_path = None  # 主库
    if db_path is not None:
        return db.init(db_path)
    return db.init()


def process(args):
    con = _select_con(args)
    where = ["deleted=0"]
    params = []
    if args.kind and args.kind != "all":
        where.append("kind=?")
        params.append(args.kind)
    if args.root:
        where.append("path LIKE ?")
        params.append(args.root.rstrip("\\/") + "%")
    if not args.redo:
        # 待抽元数据：status='new' 或 还没抽过（taken_at 与 taken_src 都为空）。
        # 后者防止其它工序把 status 推进到 done 后元数据缺失就再也补不上。
        # 还要包含 status='done' 但 taken_at 为空/来源是 mtime 的记录：
        # scanner 会把"内容没变、只是 mtime 被改写"的文件判为 touched（不改 status），
        # 若这里不再重抽，taken_at 会永远停在那个被复制工具写坏的时间上。
        where.append("(status IN ('new','done') OR (taken_at IS NULL AND taken_src IS NULL))")
        # 但 done 的老记录只重抽 taken_at 来自 mtime 且**已经和当前 mtime 对不上**的那几条，
        # 否则每天定时任务都会把整库 EXIF+缩略图重做一遍（实测 898 条 / 354 秒 / NAS 全量读取）。
        # 注意 strftime('%s') 在 T0/UTC 环境下返回 TEXT，字符串比较会把时区偏移算成"不一致"。
        # 不用 CAST：那会让日期的 'T' 分隔符失效（'2023-11-14T14:13:20' 被 CAST 成 2023）。
        # 改用 datetime() 归一后逐字段比较（两个参数-修饰符形式都吃得下 ISO 的 T 写法）。
        where[-1] += (" AND (status<>'done' OR taken_src IS NULL"
                      " OR (taken_src='file'"
                      " AND datetime(COALESCE(mtime,0),'unixepoch','localtime')"
                      "     <> datetime(taken_at)))")
    sql = "SELECT * FROM files WHERE " + " AND ".join(where) + " ORDER BY id"
    if args.limit:
        sql += " LIMIT %d" % int(args.limit)
    rows = con.execute(sql, params).fetchall()
    total = len(rows)
    print("[meta] 库=%s  待处理=%d  (kind=%s, root=%s, redo=%s)"
          % (config.DB_PATH if con is not None else "?", total, args.kind, args.root or "*", args.redo),
          file=sys.stderr)
    ok = 0
    bad = 0
    t0 = _now()
    for i, row in enumerate(rows, 1):
        good = enrich_one(con, row, long_edge=args.long_edge, thumbs=not args.no_thumbs)
        if good:
            ok += 1
        else:
            bad += 1
        if i % 50 == 0 or i == total:
            con.commit()
            el = max(1e-6, _now() - t0)
            print("[meta] %d/%d  ok=%d fail=%d  %.1f/s"
                  % (i, total, ok, bad, i / el), file=sys.stderr)
    con.commit()
    print("[meta] 完成：ok=%d fail=%d  用时 %.1fs" % (ok, bad, _now() - t0), file=sys.stderr)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="照片/视频元数据抽取 + 缩略图（只读 NAS，写本机索引库）")
    ap.add_argument("--root", default=None, help="只处理该前缀下的记录（默认全部）")
    ap.add_argument("--limit", type=int, default=0, help="最多处理 N 条（0=不限）")
    ap.add_argument("--kind", choices=["image", "video", "all"], default="image")
    ap.add_argument("--redo", action="store_true", help="连 status != 'new' 的也重做（幂等）")
    ap.add_argument("--reindex", action="store_true", help="处理本库所有记录（忽略 status，测试用）")
    ap.add_argument("--dbfile", default=None, help="指定 sqlite 库（默认 config.DB_PATH）")
    ap.add_argument("--long-edge", type=int, default=DEFAULT_LONG_EDGE)
    ap.add_argument("--no-thumbs", action="store_true", help="只填元数据，不生成缩略图")
    args = ap.parse_args(argv)
    if args.reindex:
        args.redo = True
        args.kind = "all" if args.kind == "image" else args.kind
        args.root = None
    if args.kind == "all" and not args.reindex:
        args.kind = "all"
    return process(args)


if __name__ == "__main__":
    sys.exit(main())
