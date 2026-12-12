"""视频管线：镜头切分抽帧 → CLIP/人脸向量 → 音轨转写。

对外（给 search.py / index.ps1 用）：
    python video.py --probe                  只统计视频数/总时长/预计抽帧数，不落库
    python video.py --limit N                处理 N 个待处理视频
    python video.py --file-id ID             只处理指定文件
    python video.py --no-audio               跳过转写（只做画面）
    python video.py --redo                   已完成的也重做（幂等：先删旧向量/转写）

设计要点：
  * 向量不自己实现 —— 直接复用 embed.py（ArcFace 人脸 + CLIP 图像塔），
    用 embed.embed_array() 直接吃 numpy BGR 帧，省去落盘再读。
  * 抽帧：ffmpeg scene 检测（config.VIDEO_SCENE_THRESHOLD）取每个镜头的首帧，
           叠加每 VIDEO_SAMPLE_EVERY 秒 1 帧的间隔抽样；同一秒内去重；
           总数超过 config.VIDEO_MAX_FRAMES 时均匀截断。
  * 转写：ffmpeg 抽 16k mono wav → faster-whisper（本地缓存优先，CUDA 优先，
           OOM 降 CPU）。写 transcripts（整段）+ segments（带 start/end）。
  * 幂等：每个 file_id 先删 embeddings(kind='video') 与 frame_t 非空的 faces，
          再删该 file 的 transcripts/segments，然后整批写入。
          同一 --limit 重跑，行数不变。
  * 失败：单文件异常写 files.err + status='error'，继续下一个。
"""
from __future__ import annotations

import os
import sys

# ---- 必须在 import torch / cv2 / onnxruntime 之前设置 ----
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")

import argparse          # noqa: E402
import json              # noqa: E402
import shutil            # noqa: E402
import subprocess        # noqa: E402
import time              # noqa: E402
import traceback         # noqa: E402
from pathlib import Path  # noqa: E402

import cv2               # noqa: E402
import numpy as np        # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import naslens.config as config            # noqa: E402
import naslens.db as dbmod       # noqa: E402
import naslens.embed as embed             # noqa: E402

try:  # Windows 控制台中文
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

# 间隔抽样步长（秒）
SAMPLE_EVERY = 2.0
# 临时目录根：$env:TEMP\dsh-tmp\photoindex-video\<file_id>\
TMP_ROOT = Path(os.environ.get("TEMP", os.environ.get("TMP", "/tmp"))) / "dsh-tmp" / "photoindex-video"
# faster-whisper 默认走 CPU 的 int8（显存留给 ComfyUI）；CUDA 可用时试 float16
WHISPER_DEVICE_PREF = os.environ.get("PVS_WHISPER_DEVICE", "cuda")
WHISPER_COMPUTE = os.environ.get("PVS_WHISPER_COMPUTE", "float16")
WHISPER_CPU_COMPUTE = "int8"

_WHISPER = {"model": None, "device": None}


def _patch_av_open():
    """PyAV 兼容垫片。

    faster-whisper 1.2.x 的 decode_audio() 用 av.open(..., metadata_errors="ignore")，
    而本机 av 19.x 已移除该 kwarg（低版本 14/15 才有）→ TypeError。
    这里在模块层把 av.open 包一层吞掉这个 kwarg，其余参数原样透传，
    不改动任何 site-packages 文件。
    """
    try:
        import av

        raw = getattr(av, "open", None)
        if raw is None or getattr(raw, "_pvs_compat", False):
            return
        import functools
        import inspect

        sig = None
        try:
            sig = inspect.signature(raw)
        except (TypeError, ValueError):
            sig = None
        if sig is not None and "metadata_errors" in sig.parameters:
            return                                   # 旧版 av 原生支持，无需垫片

        @functools.wraps(raw)
        def _open_compat(*args, **kw):
            kw.pop("metadata_errors", None)
            return raw(*args, **kw)

        _open_compat._pvs_compat = True
        av.open = _open_compat
    except Exception as e:  # noqa: BLE001
        _log(f"av.open 兼容垫片安装失败（不影响其他功能）: {e}")


def _log(msg: str) -> None:
    print(f"[video] {msg}", file=sys.stderr, flush=True)


def _out(msg: str) -> None:
    print(msg, flush=True)


def _run(cmd, timeout=None):
    """跑外部命令，返回 (rc, stdout, stderr)。文本模式、UTF-8、兼容中文/空格路径。"""
    r = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return r.returncode, r.stdout or "", r.stderr or ""


# --------------------------------------------------------------------------- #
# ffprobe：时长 / 是否有音轨
# --------------------------------------------------------------------------- #
def probe_video(path: str) -> dict:
    """返回 {'duration', 'has_audio', 'width', 'height', 'vcodec'}；失败抛异常。"""
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_entries", "format=duration:stream=codec_type,codec_name,width,height,duration",
        str(path),
    ]
    rc, out, err = _run(cmd, timeout=120)
    if rc != 0:
        raise RuntimeError(f"ffprobe 失败 rc={rc}: {(err or out).strip()[:300]}")
    try:
        info = json.loads(out or "{}")
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"ffprobe 输出无法解析: {e}") from e

    duration = None
    try:
        duration = float(info.get("format", {}).get("duration"))
    except (TypeError, ValueError):
        duration = None
    has_audio = False
    width = height = None
    vcodec = None
    for s in info.get("streams", []) or []:
        ct = s.get("codec_type")
        if ct == "audio":
            has_audio = True
        elif ct == "video" and vcodec is None:
            vcodec = s.get("codec_name")
            width, height = s.get("width"), s.get("height")
            if duration is None:
                try:
                    duration = float(s.get("duration"))
                except (TypeError, ValueError):
                    pass
    if duration is None or duration <= 0:
        raise RuntimeError("ffprobe 拿不到有效时长")
    return {
        "duration": float(duration),
        "has_audio": has_audio,
        "width": width,
        "height": height,
        "vcodec": vcodec,
    }


# --------------------------------------------------------------------------- #
# 抽帧
# --------------------------------------------------------------------------- #
def detect_scene_times(path: str, duration: float, threshold: float) -> list:
    """ffmpeg scene 检测 -> 镜头切换时刻（秒，升序）。失败返回 []（不致命）。"""
    # 关键：select 表达式里的逗号在 filtergraph 中必须转义成 \, ，python 里写成 \\,
    vf = f"select=gt(scene\\,{threshold:g}),showinfo"
    cmd = [
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "info",
        "-i", str(path), "-an", "-vf", vf, "-fps_mode", "vfr", "-f", "null", "-",
    ]
    try:
        rc, _, err = _run(cmd, timeout=max(120, int(duration * 20)))
    except subprocess.TimeoutExpired:
        _log(f"scene 检测超时，跳过场景切分：{path}")
        return []
    times = []
    for line in err.splitlines():
        if "pts_time:" not in line:
            continue
        try:
            seg = line.split("pts_time:", 1)[1].strip().split()[0]
            t = float(seg)
        except Exception:  # noqa: BLE001
            continue
        if 0.0 <= t <= duration + 1.0:
            times.append(round(t, 3))
    if rc != 0 and not times:
        _log(f"scene 检测无结果（rc={rc}），仅用间隔抽样：{path}")
    return sorted(set(times))


def plan_frames(scene_times, duration: float, max_frames: int, every: float = SAMPLE_EVERY) -> list:
    """镜头首帧 + 每 every 秒抽样，同一秒去重，超上限均匀截断。"""
    cand = set()
    cand.add(0.0)                                   # 视频首帧永远要
    for t in scene_times:
        cand.add(round(float(t), 3))                # 每个镜头首帧
    t = every
    while t < duration:                             # 间隔抽样
        cand.add(round(float(t), 3))
        t += every
    # 同一秒去重：保留该秒内最小的 pts_time
    by_sec = {}
    for t in sorted(cand):
        sec = int(t)
        if sec not in by_sec:
            by_sec[sec] = t
    frames = [by_sec[k] for k in sorted(by_sec)]
    frames = [t for t in frames if t <= duration]
    if not frames:
        frames = [0.0]
    if max_frames and max_frames > 0 and len(frames) > max_frames:
        idx = np.linspace(0, len(frames) - 1, int(max_frames))
        kept = []
        last = None
        for i in idx:
            v = frames[int(round(i))]
            if v != last:
                kept.append(v)
                last = v
        frames = kept
    return frames


def extract_frame(path: str, t: float, out_path: str, long_edge: int) -> bool:
    """在 t 秒处解出单帧，长边缩到 long_edge 后存 jpg。"""
    vf = (
        f"scale='if(gt(iw,ih),{long_edge},-2)':'if(gt(iw,ih),-2,{long_edge})'"
    )
    cmd = [
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-ss", f"{max(0.0, t):.3f}", "-i", str(path),
        "-frames:v", "1", "-vf", vf, "-q:v", "2",
        "-an", "-sn", "-dn", str(out_path),
    ]
    try:
        rc, _, err = _run(cmd, timeout=120)
    except subprocess.TimeoutExpired:
        _log(f"抽帧超时 t={t:.2f}s：{path}")
        return False
    if rc != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        if rc != 0:
            _log(f"抽帧失败 t={t:.2f}s rc={rc} {(err or '').strip()[:160]}")
        return False
    return True


def read_image(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)        # 兼容中文/空格路径
    if data.size == 0:
        raise IOError(f"读不到帧: {path}")
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"无法解码帧: {path}")
    return img


def cleanup_dir(p: Path) -> None:
    try:
        shutil.rmtree(p, ignore_errors=True)
    except Exception:  # noqa: BLE001
        pass


# --------------------------------------------------------------------------- #
# 转写
# --------------------------------------------------------------------------- #
def extract_audio(path: str, wav_path: str, sr: int = config.AUDIO_SAMPLE_RATE) -> bool:
    cmd = [
        "ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
        "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-c:a", "pcm_s16le", wav_path,
    ]
    try:
        rc, _, err = _run(cmd, timeout=600)
    except subprocess.TimeoutExpired:
        _log(f"抽音轨超时：{path}")
        return False
    if rc != 0 or not os.path.exists(wav_path) or os.path.getsize(wav_path) <= 44:
        _log(f"抽音轨失败 rc={rc} {(err or '').strip()[:160]}")
        return False
    return True


def _load_whisper():
    """懒加载 faster-whisper。CUDA 优先，失败/无显存降 CPU。"""
    if _WHISPER["model"] is not None:
        return _WHISPER["model"]

    _patch_av_open()                              # 必须在 faster_whisper 用 av.open 之前
    from faster_whisper import WhisperModel

    attempts = []
    if WHISPER_DEVICE_PREF and WHISPER_DEVICE_PREF != "cpu":
        attempts.append((WHISPER_DEVICE_PREF, WHISPER_COMPUTE))
    attempts.append(("cpu", WHISPER_CPU_COMPUTE))
    last_err = None
    for dev, comp in attempts:
        if dev == "cuda":
            try:
                import torch

                if not torch.cuda.is_available():
                    continue
                free = torch.cuda.mem_get_info(0)[0]
                if free < 1.5 * 1024 ** 3:
                    _log(f"GPU 空闲显存仅 {free / 1024 ** 3:.2f}GB，whisper 走 CPU")
                    continue
            except Exception:  # noqa: BLE001
                pass
        try:
            t0 = time.time()
            model = WhisperModel(config.WHISPER_MODEL, device=dev, compute_type=comp)
            _log(f"whisper 就绪 model={config.WHISPER_MODEL} device={dev} compute={comp} 加载 {time.time() - t0:.1f}s")
            _WHISPER.update(model=model, device=dev)
            return model
        except Exception as e:  # noqa: BLE001
            last_err = e
            _log(f"whisper 初始化失败 device={dev} compute={comp}: {type(e).__name__}: {e}")
            continue
    raise RuntimeError(f"faster-whisper 初始化失败: {last_err}")


def _clean_text(t: str) -> str:
    """去掉 whisper 在静音/噪音上常见的复读符号噪音，判断是否是真文字。"""
    return (t or "").strip()


# whisper 在静音/噪音段落上反复出现的固定幻觉（实测本库出现 '字幕by索兰娅'）
_NOISE_PATTERNS = ("字幕by", "字幕 by", "明镜与点点", "下面请看", "感谢观看", "请不吝点赞")


def _is_noise_text(t: str) -> bool:
    """判断一段转写是不是"不是真实语音内容"。

    实测本库 iPhone 视频多为环境音/风声，whisper 会在静音段落上输出：
      * 复读符号   ' ༼ ༼ ༼ ༼' / 'ʕ ʕ ʔ'
      * 通用字幕幻觉 '字幕by索兰娅'
      * 短促套话幻觉 '就這樣' / 'Thank you.' / 'Okay.'
    判据：
      1) 空或去空白后唯一字符 <= 2  → 复读噪音
      2) 完全没有字母/数字/汉字    → 纯符号
      3) 短于 MIN_SPEECH_CHARS 的中文（<=4 字）或 <=2 个英文词 → 视为幻觉套话
    真实语音大多是一句话（>= 6 个汉字 或 >= 3 个英文词）。
    """
    s = _clean_text(t)
    if not s:
        return True
    low = s.lower()
    if any(p.lower() in low for p in _NOISE_PATTERNS):
        return True
    core = "".join(s.split())
    if len(set(core)) <= 2:
        return True
    has_cjk = any("\u4e00" <= c <= "\u9fff" for c in core)
    has_word = any(c.isalnum() or "\u4e00" <= c <= "\u9fff" for c in core)
    if not has_word:
        return True
    if has_cjk:
        n_cjk = sum(1 for c in core if "\u4e00" <= c <= "\u9fff")
        n_other = len(core) - n_cjk
        # 纯中文短句：<= 3 个汉字（"就这样"）是幻觉套话
        if n_cjk <= 3 and n_other == 0:
            return True
        if len(core) <= 2:
            return True
    else:
        words = [w for w in core.split(",") if w]
        n_words = len(s.replace("?", " ").replace(".", " ").replace("!", " ").split())
        if n_words <= 2:
            return True
    return False


def transcribe(wav_path: str, audio_sec: float = 0.0) -> dict:
    """转写一个 16k mono wav。

    返回 {'lang', 'text', 'segments', 'speech': bool, 'noise': bool}
      speech=False 且 noise=False → 整段没有可辨识语音（环境音/风声），写空文本。
      noise=True → 模型在无语音段落上输出了幻觉复读，已丢弃。

    注意：本库 31 个 iPhone 视频实测大多只有环境音；whisper 在"没人说话"的音频上
    容易吐复读符号（如 ' ༼ ༼ ༼'）。这里把这类结果判为噪音、写空，避免污染检索库。
    """
    model = _load_whisper()

    def _go(lang):
        segs, info = model.transcribe(
            wav_path,
            language=lang,          # 先 None 自动识别
            vad_filter=True,        # 静音/噪音过滤
            # iPhone 视频里人声常被环境声压住（mean -20~-30dB），默认 VAD 会把整段判成静音，
            # 这里放宽容差：主阈值 0.4、最短静音 300ms，宁可多切一点也不要漏掉说话。
            vad_parameters={"min_silence_duration_ms": 300, "threshold": 0.4},
            beam_size=5,
            condition_on_previous_text=False,
        )
        out = []
        for s in segs:
            txt = _clean_text(s.text)
            if not txt:
                continue
            out.append({"start": float(s.start), "end": float(s.end), "text": txt})
        return out, info

    def _run(lang):
        try:
            return _go(lang)
        except Exception as e:  # noqa: BLE001
            msg = f"{type(e).__name__}: {e}"
            if "out of memory" in msg.lower() or embed._is_oom(e):
                _log("whisper CUDA 显存不足，降级 CPU 重试")
                _WHISPER["model"] = None
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
                _WHISPER["model"] = _load_whisper_cpu()
                return _go(lang)
            raise

    segs, info = _run(None)
    det = getattr(info, "language", None)
    if not audio_sec:
        audio_sec = float(getattr(info, "duration", 0.0) or 0.0)
    # 自动识别落到冷门语言（nn/la/yo 等）时，这一行多半是对噪音的误判：
    # 用中/英各再试一次，取"像真文字"的结果。
    if not segs and det not in (None, "en", "zh"):
        for lang in ("zh", "en"):
            segs2, info2 = _run(lang)
            if segs2:
                segs, info, det = segs2, info2, lang
                break

    good = [s for s in segs if not _is_noise_text(s["text"])]
    noise = bool(segs) and not good
    text = " ".join(s["text"] for s in good).strip()

    # 极短音频（< 2 秒）的转写极不可靠：whisper 在 1 秒片段上会吐完整句子
    # （实测 #325 是 1.1 秒视频，吐出 'downtown is like really nice.'）。
    # 这类结果保留会给检索造成噪声，直接判为不可用。
    if good and audio_sec < 2.0:
        noise = True
        good = []
        text = ""

    return {
        "lang": det,
        "text": text,
        "segments": good,
        "speech": bool(good),
        "noise": noise,
    }


def _load_whisper_cpu():
    _patch_av_open()
    from faster_whisper import WhisperModel

    model = WhisperModel(config.WHISPER_MODEL, device="cpu", compute_type=WHISPER_CPU_COMPUTE)
    _WHISPER.update(model=model, device="cpu")
    _log(f"whisper 强制 CPU（{WHISPER_CPU_COMPUTE}）")
    return model


# --------------------------------------------------------------------------- #
# 单文件处理
# --------------------------------------------------------------------------- #
def clear_video_rows(con, file_id: int) -> None:
    """幂等前置清理：video 类 embeddings + 有 frame_t 的 faces + transcripts/segments。"""
    fid = int(file_id)
    con.execute("DELETE FROM embeddings WHERE file_id=? AND kind='video'", (fid,))
    con.execute("DELETE FROM faces WHERE file_id=? AND frame_t IS NOT NULL", (fid,))
    con.execute("DELETE FROM transcripts WHERE file_id=?", (fid,))
    con.execute("DELETE FROM segments WHERE file_id=?", (fid,))
    con.commit()


def process_video(con, row, do_audio: bool = True, keep_tmp: bool = False) -> dict:
    """处理一个视频。返回统计 dict；异常向上抛（调用方写 err）。"""
    fid = int(row["id"])
    path = str(row["path"])
    stats = {
        "id": fid, "path": path, "duration": 0.0,
        "frames": 0, "faces": 0, "clip": 0,
        "lang": None, "chars": 0, "segments": 0, "audio": False,
        "speech": False, "noise": False,
    }
    if not os.path.exists(path):
        raise FileNotFoundError(f"文件不存在（NAS 断开？）: {path}")

    info = probe_video(path)
    duration = info["duration"]
    stats["duration"] = duration

    tmp_dir = TMP_ROOT / str(fid)
    cleanup_dir(tmp_dir)                      # 上次中断残留
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        # ---- 1. 抽帧计划 ----
        scene_times = detect_scene_times(path, duration, config.VIDEO_SCENE_THRESHOLD)
        frames = plan_frames(scene_times, duration, config.VIDEO_MAX_FRAMES)
        stats["scenes"] = len(scene_times)
        stats["planned"] = len(frames)

        # ---- 2. 抽帧 + 向量（抽一张算一张，省内存） ----
        clear_video_rows(con, fid)
        n_frames = n_faces = n_clip = 0
        for i, t in enumerate(frames):
            fp = str(tmp_dir / f"f{i:04d}_{int(t * 1000):09d}.jpg")
            if not extract_frame(path, t, fp, config.VIDEO_FRAME_LONG_EDGE):
                continue
            try:
                img = read_image(fp)
                res = embed.embed_array(img, frame_t=round(float(t), 3), do_clip=True, do_faces=True)
                if res.get("clip") is not None:
                    embed.store_embedding(con, fid, "video", res["clip"], frame_t=round(float(t), 3))
                    n_clip += 1
                faces = res.get("faces") or []
                if faces:
                    n_faces += embed.store_faces(con, fid, faces, frame_t=round(float(t), 3))
                n_frames += 1
            finally:
                try:
                    os.remove(fp)                 # 每帧用完立刻删
                except OSError:
                    pass
            if (i + 1) % 50 == 0:
                con.commit()
        con.commit()
        stats.update(frames=n_frames, faces=n_faces, clip=n_clip)

        # ---- 3. 音轨转写 ----
        if do_audio and info["has_audio"]:
            wav = str(tmp_dir / "audio.wav")
            if extract_audio(path, wav, config.AUDIO_SAMPLE_RATE):
                tr = transcribe(wav, audio_sec=duration)
                stats.update(lang=tr.get("lang"), chars=len(tr.get("text") or ""),
                             segments=len(tr.get("segments") or []), audio=True,
                             speech=bool(tr.get("speech")), noise=bool(tr.get("noise")))
                # speech=False（只有环境音/风声）时不写 transcripts —— 免得 search.py audio
                # 命中的是一行空文本；空转写＝"这个视频没人说话"，检索时自然不出现。
                if tr.get("text"):
                    con.execute(
                        "INSERT INTO transcripts(file_id, lang, text) VALUES (?,?,?)",
                        (fid, tr.get("lang"), tr.get("text")),
                    )
                if tr.get("segments"):
                    con.executemany(
                        "INSERT INTO segments(file_id, start_t, end_t, text) VALUES (?,?,?,?)",
                        [(fid, s["start"], s["end"], s["text"]) for s in tr["segments"]],
                    )
                con.commit()
                try:
                    os.remove(wav)
                except OSError:
                    pass
            else:
                _log(f"音轨抽取失败，跳过转写：{path}")
        elif do_audio:
            stats["no_audio"] = True

        return stats
    finally:
        if not keep_tmp:
            cleanup_dir(tmp_dir)


# --------------------------------------------------------------------------- #
# 选记录 / 库同步
# --------------------------------------------------------------------------- #
def select_pending(con, limit=0, file_id=None, redo=False):
    sql = "SELECT * FROM files WHERE kind='video' AND deleted=0"
    args = []
    if file_id:
        sql += " AND id=?"
        args.append(int(file_id))
    elif not redo:
        # error 的处理次数有限的放前面：坏视频（moov atom not found 之类）永远修不好，
        # 若一直排在 id 最小的位置，--limit N 每天都会被它占满，新视频永远轮不到。
        sql += (" AND (status IN ('new','error') OR indexed_at IS NULL)"
                " AND COALESCE(err_retry,0) < 3")
    sql += " ORDER BY CASE WHEN status='error' THEN 1 ELSE 0 END, id"
    if limit and limit > 0:
        sql += f" LIMIT {int(limit)}"
    return con.execute(sql, args).fetchall()


def _sync_meta(con, fid: int, info: dict, stats: dict) -> None:
    """把 ffprobe 拿到的时长/尺寸写回 files（meta.py 可能没覆盖到的视频）。"""
    try:
        con.execute(
            "UPDATE files SET duration=COALESCE(duration, ?), width=COALESCE(width, ?), "
            "height=COALESCE(height, ?), updated_at=? WHERE id=?",
            (info["duration"], info.get("width"), info.get("height"), dbmod.now(), int(fid)),
        )
    except Exception:  # noqa: BLE001
        pass


def do_probe(con, args) -> int:
    rows = select_pending(con, limit=0, file_id=args.file_id, redo=True)
    if not rows:
        _out("库里没有 kind='video' 的记录")
        return 0
    _out(f"{'ID':>6}  {'时长':>8}  {'大小MB':>8}  {'预计帧':>6}  状态      路径")
    total_dur = total_frames = total_bytes = 0.0
    n_ok = n_bad = 0
    for r in rows:
        fid, path = int(r["id"]), str(r["path"])
        dur = r["duration"]
        size_mb = (r["size"] or 0) / 1024 / 1024
        try:
            if os.path.exists(path):
                info = probe_video(path)
                dur = info["duration"]
            if dur is None:
                raise RuntimeError("无时长")
            frames = len(plan_frames([], float(dur), config.VIDEO_MAX_FRAMES))
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            frames = 0
            n_bad += 1
            _log(f"预检失败 {path}: {type(e).__name__}: {e}")
            dur = float(dur or 0)
        total_dur += float(dur or 0)
        total_frames += frames
        total_bytes += size_mb
        _out(f"{fid:>6}  {float(dur or 0):>7.1f}s  {size_mb:>7.1f}  {frames:>6}  {str(r['status']):<8}  {path}")
    h, rem = divmod(int(round(total_dur)), 3600)
    m, s = divmod(rem, 60)
    _out("")
    _out(f"视频数 {len(rows)}  可读 {n_ok}  失败 {n_bad}")
    _out(f"总时长 {h}:{m:02d}:{s:02d}（{total_dur:.1f} 秒）  总大小 {total_bytes:.1f} MB")
    _out(
        f"预计抽帧 {int(total_frames)} 帧"
        f"（每视频上限 {config.VIDEO_MAX_FRAMES}，场景阈值 {config.VIDEO_SCENE_THRESHOLD}，"
        f"间隔 {SAMPLE_EVERY:.0f}s）"
    )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="视频抽帧 + CLIP/人脸向量 + 音轨转写")
    ap.add_argument("--probe", action="store_true", help="只统计视频数/总时长/预计抽帧数，不落库")
    ap.add_argument("--limit", type=int, default=0, help="最多处理 N 个视频（0=全部待处理）")
    ap.add_argument("--file-id", type=int, default=None, help="只处理指定 file id")
    ap.add_argument("--no-audio", action="store_true", help="跳过音轨转写")
    ap.add_argument("--redo", action="store_true", help="已完成的也重做")
    ap.add_argument("--keep-tmp", action="store_true", help="保留临时抽帧目录（排查用）")
    ap.add_argument("--max-frames", type=int, default=None, help=f"覆盖 config.VIDEO_MAX_FRAMES")
    args = ap.parse_args(argv)

    if args.max_frames:
        config.VIDEO_MAX_FRAMES = int(args.max_frames)

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    con = dbmod.init()
    try:
        if args.probe:
            return do_probe(con, args)

        rows = select_pending(con, limit=args.limit, file_id=args.file_id, redo=args.redo)
        if not rows:
            _log("没有待处理的视频（幂等：已完成的会被跳过；要重做请加 --redo）")
            n = con.execute("SELECT count(*) FROM files WHERE kind='video' AND deleted=0").fetchone()[0]
            _log(f"库中视频记录 {n} 条")
            return 0
        _log(f"待处理 {len(rows)} 个视频（audio={'off' if args.no_audio else 'on'}）")

        t_all = time.time()
        n_ok = n_err = 0
        tot_frames = tot_faces = tot_seg = 0
        _out(f"{'ID':>6} {'时长':>8} {'帧':>4} {'人脸':>4} {'字幕段':>6} {'耗时s':>7}  文件")
        for row in rows:
            fid = int(row["id"])
            t0 = time.time()
            try:
                info = probe_video(str(row["path"]))
                st = process_video(con, row, do_audio=not args.no_audio, keep_tmp=args.keep_tmp)
                el = time.time() - t0
                _sync_meta(con, fid, info, st)
                con.execute(
                    "UPDATE files SET status='done', indexed_at=?, err=NULL, updated_at=? WHERE id=?",
                    (dbmod.now(), dbmod.now(), fid),
                )
                con.commit()
                n_ok += 1
                tot_frames += st["frames"]
                tot_faces += st["faces"]
                tot_seg += st["segments"]
                _out(
                    f"{fid:>6} {st['duration']:>7.1f}s {st['frames']:>4} {st['faces']:>4} "
                    f"{st['segments']:>6} {el:>7.1f}  {st['path']}"
                )
                _log(
                    f"  #{fid} 完成：计划 {st.get('planned', 0)} 帧（场景 {st.get('scenes', 0)} 个），"
                    f"成功 {st['frames']} 帧 / CLIP {st['clip']} / 人脸 {st['faces']}；"
                    f"转写 lang={st['lang']} {st['chars']} 字 {st['segments']} 段"
                    f"{'' if st['speech'] else '（无语音）'}"
                    f"{'（已滤幻觉复读）' if st['noise'] else ''}；耗时 {el:.1f}s"
                )
            except Exception as e:  # noqa: BLE001
                el = time.time() - t0
                n_err += 1
                msg = f"{type(e).__name__}: {e}"
                _log(f"失败 #{fid} {row['path']}（{el:.1f}s）: {msg}")
                traceback.print_exc(file=sys.stderr)
                try:
                    con.execute(
                        "UPDATE files SET status='error', err=?, err_retry=COALESCE(err_retry,0)+1,"
                        " updated_at=? WHERE id=?",
                        (msg[:500], dbmod.now(), fid),
                    )
                    con.commit()
                except Exception:  # noqa: BLE001
                    pass
                cleanup_dir(TMP_ROOT / str(fid))

        el = time.time() - t_all
        _out("")
        _out(
            f"完成：成功 {n_ok} 失败 {n_err}；帧向量 {tot_frames}，人脸 {tot_faces}，"
            f"字幕段 {tot_seg}；总耗时 {el:.1f}s"
        )
        _log(
            "库内合计："
            + " ".join(
                f"{t}={con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]}"
                for t in ("embeddings", "faces", "transcripts", "segments")
            )
            + f"；device={embed.active_device()} whisper={_WHISPER.get('device') or 'n/a'}"
        )
        return 0 if n_err == 0 else 2
    finally:
        con.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        _log("中断")
        sys.exit(130)
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
