#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""photo-video-search 检索器（系统"脸面"）。

设计原则（用户最在意）：
  1. 人脸是**硬过滤**，不是打分。combine = 先用 ArcFace 余弦 >= FACE_SAME_PERSON
     挑出"确实是这个人"的照片，**再**用 CLIP 给这批照片按描述排序。
     两路信号分开，绝不混成一个分数——避免 AI 认错人的时候还"看起来像"。
  2. 人名由用户点选确认（label.py），本文件不猜名字，只按用户给的标签查。
  3. 视频结果给到**时间点**：/nas/photos/2022/06/IMG_4910.MOV @ 00:12

子命令：
  text     <描述>                    CLIP 文本 -> 全部图像/视频帧向量
  face     <参考照片>                 ArcFace 最大脸 -> faces 表（同一个人）
  combine  <参考照片> <描述>         人脸硬过滤 ∩ CLIP 排序
  person   --name 名字               已命名人物（或簇号 --cluster / --face-id）的照片
  audio    <关键词>                  transcripts / segments 子串匹配
  stats                              库内容概览

依赖：config.py / db.py（已就绪）。**不 import embed.py**，CLIP/InsightFace 各自懒加载。
数据库路径走 config.DB_PATH（PVS_INDEX_DIR 环境变量可覆盖）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Windows 控制台中文：必须在任何输出前设置
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import naslens.config as config  # noqa: E402
import naslens.db as db  # noqa: E402

CLIP_TAG = config.CLIP_MODEL_TAG
CLIP_BACKEND = config.clip_backend()


def clip_where(col="e.model"):
    """**型型隔离**：只比对当前型型的向量（旧型型向量维度/空间都不同，绝不能混算）。"""
    return f"{col} = ?"


def clip_args():
    return [CLIP_TAG]


# SigLIP2 的 cos 分布与 CLIP 完全不同（so400m 相关图 cos≈0.05~0.15，
# 而 ViT-B-32 同图 cos≈0.3）。用户的 --min-score 是照着老型型写的，
# 这里做一次口径换算：老阈值 -> openclip 的百分位 -> siglip2 同百分位的 cos。
# 只有传了 --min-score 才换算，且不打"相似度百分比"的旗号——只是排序后的截断线。
_MIN_SCORE_MAP_OPENCLIP = [0.20, 0.22, 0.24, 0.25, 0.26, 0.28, 0.30, 0.32]
_MIN_SCORE_MAP_SIGLIP2 = [0.00, 0.02, 0.04, 0.055, 0.065, 0.085, 0.105, 0.13]


def clamp_min_score(score):
    """把 --min-score 换算成当前后端的 cos 截断线。None 原样返回。"""
    if score is None:
        return None
    v = float(score)
    if config.clip_backend() == "openclip":
        return v
    # 分段线性映射（单调），超出范围时按边界外推
    xs, ys = _MIN_SCORE_MAP_OPENCLIP, _MIN_SCORE_MAP_SIGLIP2
    if v <= xs[0]:
        return ys[0]
    if v >= xs[-1]:
        return ys[-1] + (v - xs[-1]) * 1.2
    for i in range(1, len(xs)):
        if v <= xs[i]:
            t = (v - xs[i - 1]) / (xs[i] - xs[i - 1])
            return ys[i - 1] + t * (ys[i] - ys[i - 1])
    return ys[-1]


# ============================================================ 向量解码
def decode_emb(b):
    """BLOB(float32, 已 L2 归一化) -> 1D float32 ndarray。点积即余弦。"""
    if b is None:
        return None
    v = np.frombuffer(b, dtype=np.float32)
    if v.size == 0:
        return None
    return v


def l2norm(v):
    v = np.asarray(v, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    if n > 0:
        v = v / n
    return v


def fmt_t(sec):
    """秒 -> mm:ss（超过 1 小时 hh:mm:ss）。"""
    if sec is None:
        return ""
    s = int(round(float(sec)))
    h, rem = divmod(s, 3600)
    m, s2 = divmod(rem, 60)
    if h:
        return f"{h:02d}:{m:02d}:{s2:02d}"
    return f"{m:02d}:{s2:02d}"


def fmt_ts(taken_at):
    if not taken_at:
        return "拍摄时间未知"
    return str(taken_at).replace("T", " ")[:19]


def loc_of(path, frame_t):
    """'/nas/a/b.MOV @ 00:12' / '/nas/a/b.jpg'"""
    p = path or "(路径未知)"
    if frame_t is not None:
        return f"{p} @ {fmt_t(frame_t)}"
    return p


def thumb_of(file_id):
    """缩略图存在就返回路径（给 GUI/预览用），否则 None。"""
    try:
        p = config.THUMB_DIR / f"{file_id}.jpg"
        return str(p) if p.exists() else None
    except Exception:
        return None


def die(msg, code=2):
    print(f"[错误] {msg}", file=sys.stderr)
    sys.exit(code)


def _hint_other_models(con):
    """当前型型没有向量时，告诉用户库里其实有别的型型的向量（最常见原因：刚切后端没重算）。"""
    try:
        rows = con.execute(
            "SELECT COALESCE(model,'<null>'), kind, count(*) FROM embeddings "
            "GROUP BY 1,2 ORDER BY 3 DESC").fetchall()
    except Exception:  # noqa: BLE001
        return
    others = [tuple(r) for r in rows if r[0] != CLIP_TAG]
    if not others:
        print("  提示：先跑 scanner.py → meta.py → embed.py / video.py")
        return
    print(f"  ⚠️ 库里有**其它型型**的向量，但当前型型 {CLIP_TAG} 没有：{others}")
    print(f"     新旧型型的向量不能混用（维度/空间都不同）。请重算：")
    print(f"       python embed.py --redo            # 图片")
    print(f"       python video.py --redo            # 视频帧")
    print(f"     或者回退到旧型型：设环境变量 PVS_CLIP_BACKEND=openclip")


def get_con(db_path=None):
    from pathlib import Path
    p = Path(db_path or config.DB_PATH)
    if not p.exists():
        die(f"索引库不存在：{p}（先跑 scanner.py / meta.py / embed.py 建库）")
    con = db.connect(db_path or config.DB_PATH)
    return con


# ============================================================ 懒加载型型
_CLIP = {}


def get_clip(device_pref=None):
    """懒加载文本塔（open_clip 或 SigLIP2）。GPU 不够/出错自动降级 CPU。只做文本编码。

    · openclip：open_clip.create_model_and_transforms（不同版本返回 2 或 3 个值，按类型识别）。
    · siglip2 ：transformers AutoModel/AutoProcessor，**文本必须 padding='max_length'**。
    两个后端的文本向量**不在同一空间**，检索时必须只看当前型型的图像向量（见 clip_where）。
    """
    if _CLIP.get("model") is not None:
        return _CLIP["model"], _CLIP["tok"], _CLIP["device"]
    import torch

    want = device_pref or "cuda"
    if config.clip_backend() == "siglip2":
        return _get_clip_siglip2(want)

    import open_clip

    try:
        out = open_clip.create_model_and_transforms(
            config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED
        )
    except Exception as e:  # 例如型型没下载全
        die(
            f"CLIP 型型加载失败：{e}\n"
            f"  需要 {CLIP_TAG}，缓存在 {config.HF_CACHE}"
        )
    model, tokenizer = None, None
    for item in out:
        tname = type(item).__name__
        if tname in ("Compose", "Transform"):   # torchvision 图像预处理，跳过
            continue
        if hasattr(item, "encode_text"):
            model = item
        elif callable(item):
            tokenizer = item
    if model is None:
        model = out[0]
    if tokenizer is None:
        tokenizer = open_clip.get_tokenizer(config.CLIP_MODEL)
    model.eval()
    device = "cpu"
    if want == "cuda" and torch.cuda.is_available():
        try:
            model = model.to("cuda")
            with torch.no_grad():
                model.encode_text(tokenizer(["warmup"]).to("cuda"))
            device = "cuda"
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        except Exception as e:
            print(f"[提示] CUDA 文本编码不可用，降级 CPU：{type(e).__name__}: {e}", file=sys.stderr)
            try:
                model = model.to("cpu")
                torch.cuda.empty_cache()
            except Exception:
                pass
            device = "cpu"
    _CLIP.update(model=model, tok=tokenizer, device=device, backend="openclip")
    return model, tokenizer, device


def _get_clip_siglip2(want="cuda"):
    """SigLIP2 文本塔（transformers）。与 embed.py 同一加载策略：OOM 降级型号/CPU。"""
    import torch

    from transformers import AutoModel, AutoProcessor

    cands = [config.clip_model_id()] + [m for m in config.SIGLIP2_MODELS
                                        if m != config.clip_model_id()]
    last_err = None
    for mid in cands:
        try:
            proc = AutoProcessor.from_pretrained(mid)
            model = AutoModel.from_pretrained(mid)
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"[提示] {mid} 加载失败（{type(e).__name__}: {e}），试下一个", file=sys.stderr)
            continue

        def tok(texts):
            """SigLIP 文本塔必须 padding='max_length'，否则同一句话的结果会随 batch 变化。"""
            return proc(text=list(texts), padding="max_length", truncation=True, return_tensors="pt")

        model.eval()
        device = "cpu"
        for dev in (["cuda", "cpu"] if (want == "cuda" and torch.cuda.is_available()) else ["cpu"]):
            try:
                tmodel = model.to(dev).half() if dev == "cuda" else model.to(dev)
                with torch.no_grad():
                    tmodel.get_text_features(**{k: v.to(dev) for k, v in tok(["warmup"]).items()})
                model, device = tmodel, dev
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                print(f"[提示] {mid} 在 {dev} 上编码失败（{type(e).__name__}: {e}），换下一个设备",
                      file=sys.stderr)
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                model = model.to("cpu").float()
                device = "cpu"
        else:
            continue
        _CLIP.update(model=model, tok=tok, device=device, backend="siglip2", model_id=mid)
        print(f"[提示] 文本塔 {mid} backend=siglip2 device={device}", file=sys.stderr)
        return model, tok, device
    die(f"SigLIP2 加载失败（{last_err}）；可设 PVS_CLIP_BACKEND=openclip 回退")


def encode_texts(texts):
    """文本 -> (N, D) float32，L2 归一化。"""
    import torch

    model, tok, device = get_clip()
    out = []
    is_siglip2 = _CLIP.get("backend") == "siglip2"
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = tok(list(texts[i:i + 32]))
            batch = {k: v.to(device) for k, v in batch.items()} if is_siglip2 else batch.to(device)
            f = model.get_text_features(**batch) if is_siglip2 else model.encode_text(batch)
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            out.append(f.float().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def clip_cos_to_sigmoid(cos):
    """**只用于展示/校准**：SigLIP2 的相似度是 sigmoid(logit_scale*cos + logit_bias)。

    排序用 cos 就够（sigmoid 单调），**不要把 sigmoid 值当"相似度百分比"展示**——
    它不是概率，也没有跨查询可比性。当前只用于 --min-score 的口径换算说明。
    """
    import math

    ls = _CLIP.get("logit_scale")
    lb = _CLIP.get("logit_bias")
    if ls is None or lb is None:
        try:
            model, _t, _d = get_clip()
            ls = float(model.logit_scale.item())
            lb = float(model.logit_bias.item())
            _CLIP["logit_scale"], _CLIP["logit_bias"] = ls, lb
        except Exception:  # noqa: BLE001
            return None
    return 1.0 / (1.0 + math.exp(-(ls * float(cos) + lb)))


_APP = {}


def get_insightface():
    """懒加载 InsightFace buffalo_l（只用于参考照片抽脸）。

    模型目录固定用**正式** config.MODEL_DIR（索引目录下的 models/）：
    buffalo_l 是全局型型缓存，不该因为 PVS_INDEX_DIR 换了就重新下 280MB。
    第一次运行会自动下载 buffalo_l.zip（放 MODEL_DIR/models/ 下）。
    GPU 缺失/onnxruntime CUDA 库不全时自动降级 CPU（本机就缺 cublasLt64_13.dll）。
    """
    if _APP.get("app") is not None:
        return _APP["app"]
    import inspect

    # 只做参考照抽脸：CPU 足够（200ms 级），不必碰 CUDA 栈。
    # 本机 onnxruntime-gpu 是 CUDA 13 构建、torch 是 cu128，版本不匹配会打一堆
    # "Failed to load cublasLt64_13.dll"，所以直接在 import 前禁用 CUDA provider。
    # 想强制走 GPU 就设 PVS_FACE_CUDA=1（需 onnxruntime 与 CUDA 版本匹配）。
    if os.environ.get("PVS_FACE_CUDA") != "1":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        os.environ.setdefault("ORT_DISABLE_ALL_TENSORRT_EP", "1")
    try:
        import torch  # noqa: F401  （不 import torch 时 ort 自己探测 DLL 更吵）
    except Exception:
        pass
    try:
        import onnxruntime as ort
        ort.set_default_logger_severity(4)
    except Exception:
        pass
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning, module="insightface.*")
    from insightface.app import FaceAnalysis

    root = str(config.MODEL_DIR)
    has_cuda = (os.environ.get("PVS_FACE_CUDA") == "1")

    attempts = []
    if has_cuda:
        attempts.append((["CUDAExecutionProvider", "CPUExecutionProvider"], 0))
    attempts.append((["CPUExecutionProvider"], -1))

    app = None
    for provs, ctx_id in attempts:
        try:
            kwargs = dict(name=config.FACE_MODEL, root=root, providers=provs)
            sig = inspect.signature(FaceAnalysis.__init__)
            if "allowed_modules" in sig.parameters:  # 只留检测+识别，省显存/时间
                kwargs["allowed_modules"] = ["detection", "recognition"]
            a = FaceAnalysis(**kwargs)
            try:
                a.prepare(ctx_id=ctx_id, det_size=tuple(config.FACE_DET_SIZE))
            except Exception:
                a.prepare(ctx_id=ctx_id, det_size=tuple(config.FACE_DET_SIZE))
            app = a
            break
        except Exception as e:
            print(f"[提示] InsightFace providers={provs} 初始化失败：{e}", file=sys.stderr)
    if app is None:
        die(f"InsightFace 加载失败（型型目录 {root}，需要 {config.FACE_MODEL}）")
    _APP["app"] = app
    return app


def warn(msg):
    """非致命的用户提示（stderr，不中断流程）。"""
    print(f"[警告] {msg}", file=sys.stderr)


def biggest_face_emb(image_path):
    """读取参考照片，返回**面积最大的那张脸**的归一化向量与框信息。

    用户给"人脸照 + 描述"时，通常照片里主体就是那个人；放大取最大脸最稳。
    参考照里可能有多个人（合影）——只认主体，不猜。
    """
    if not os.path.exists(image_path):
        die(f"参考照片不存在：{image_path}")
    import cv2

    img = None
    try:  # imdecode(np.fromfile) 先走——Windows 上 cv2.imread 对中文/非 ASCII 路径会静默失败
        img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        img = None
    if img is None:
        img = cv2.imread(image_path)
    if img is None:
        from PIL import Image  # HEIC 等：交给 Pillow + pillow_heif
        try:
            try:
                import pillow_heif
                pillow_heif.register_heif_opener()
            except Exception:
                pass
            with Image.open(image_path) as im:
                im = im.convert("RGB")
                img = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
        except Exception as e:
            die(f"读不了参考照片 {image_path}：{e}")

    app = get_insightface()
    faces = app.get(img)
    faces = [
        f for f in faces
        if float(getattr(f, "det_score", 0.0)) >= config.FACE_MIN_SCORE
    ]
    if not faces:
        die(f"参考照片里没检测到合格人脸：{image_path}")

    def area(f):
        x1, y1, x2, y2 = [float(v) for v in f.bbox]
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    def side(f):
        x1, y1, x2, y2 = [float(v) for v in f.bbox]
        return min(max(0.0, x2 - x1), max(0.0, y2 - y1))

    big = max(faces, key=area)
    emb = l2norm(big.normed_embedding if getattr(big, "normed_embedding", None) is not None
                 else big.embedding)
    _side = side(big)
    _det = float(big.det_score)
    _min_side = float(getattr(config, "FACE_RELIABLE_PIXELS", 64))
    _min_det = float(getattr(config, "FACE_REF_MIN_SCORE", 0.75))
    info = {
        "n_faces": len(faces),
        "bbox": [round(float(v), 1) for v in big.bbox],
        "det_score": round(_det, 3),
        "side": round(area(big) ** 0.5, 1),
        "px_short": int(round(_side)),
        "reliable": _side >= _min_side and _det >= float(
            getattr(config, "FACE_RELIABLE_SCORE", 0.60)),
    }
    # 参考脸质量警告：ArcFace 的可靠区间约 112x112，太小/太型糊的参考照会静默认错人
    if _side < _min_side:
        warn(
            f"参考照里的人脸只有 {_side:.0f}px（可靠区间约 ≥{_min_side:.0f}px），"
            "检出的可能不是真人脸或过于型糊，结果可信度低。"
            "建议换一张更大的正脸照片作为参考。"
        )
    elif _det < _min_det:
        warn(
            f"参考照人脸置信度偏低（det={_det:.2f} < {_min_det:.2f}），结果可能不准。"
        )
    return emb, info


# ============================================================ 结果收集
def _file_rows(con, ids):
    if not ids:
        return {}
    ph = ",".join("?" * len(ids))
    rows = con.execute(
        f"SELECT id,path,taken_at,kind,duration,width,height,status,deleted,sha1 "
        f"FROM files WHERE id IN ({ph})", list(ids)
    ).fetchall()
    return {r["id"]: r for r in rows}


def _g(row, key, default=None):
    """sqlite3.Row 按列名取值（不存在的列返回 default）。"""
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return default


def result_dict(row, frame_t, score, thumb_key=None, extra=None):
    fid = _g(row, "id")
    d = {
        "file_id": fid,
        "path": _g(row, "path"),
        "taken_at": _g(row, "taken_at"),
        "kind": _g(row, "kind"),
        "frame_t": None if frame_t is None else round(float(frame_t), 3),
        "locator": loc_of(_g(row, "path"), frame_t),
        "score": None if score is None else round(float(score), 4),
        "thumb": thumb_of(thumb_key if thumb_key is not None else fid),
    }
    if extra:
        d.update(extra)
    return d


def export_html(results, title, name_hint=None):
    """把结果导出成可点击的 HTML 相册，返回路径。

    name_hint：文件名用（简洁），不传就从 title 里粗略提取。
    """
    import re

    import naslens.gallery as gallery

    hint = name_hint or title
    safe = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", str(hint))[:50].strip("_") or "result"
    out = config.INDEX_DIR.parent / "dsh-workspace5" / "out" / "photo-search" / f"{safe}.html"
    items = []
    for r in results:
        items.append({
            "path": r.get("path"),
            "taken_at": r.get("taken_at"),
            "kind": r.get("kind"),
            "frame_t": r.get("frame_t"),
            "score": r.get("score"),
            "note": r.get("note") or "",
        })
    gallery.build(items, str(out), title=f"{title}（{len(items)} 项）")
    return str(out)


def print_results(results, title, fmt="list", html_out=None, html_name=None):
    """fmt=list 一行一条；fmt=json 机读；fmt=md 给 GUI/表格。

    html_out=True 或给出路径时，额外生成可点击的 HTML 相册。
    """
    if fmt == "json":
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return
    if fmt == "md":
        print("| # | 分数 | 位置 | 拍摄时间 |")
        print("|---|---|---|---|")
        for i, r in enumerate(results, 1):
            print(f"| {i} | {r['score']} | `{r['locator']}` | {fmt_ts(r['taken_at'])} |")
        _maybe_html(results, title, html_out, html_name)
        return
    print(title)
    if not results:
        print("  （没有结果）")
        return
    for i, r in enumerate(results, 1):
        sc = "" if r["score"] is None else f"  score={r['score']:.4f}"
        tag = "[视频]" if r["kind"] == "video" else ("[图片]" if r["kind"] else "")
        print(f"{i:2d}. {tag} {r['locator']}{sc}  |  {fmt_ts(r['taken_at'])}")
    _maybe_html(results, title, html_out, html_name)


def _maybe_html(results, title, html_out, html_name=None):
    if not html_out:
        return
    try:
        p = export_html(results, title, name_hint=html_name)
        print(f"\n点击查看缩略图相册：{p}")
    except Exception as e:  # noqa: BLE001
        warn(f"HTML 相册生成失败（结果仍可用）：{type(e).__name__}: {e}")


# ============================================================ 1) text
def cmd_text(args):
    vec = encode_texts([args.query])[0]
    con = get_con(args.db)

    where = ["e.emb IS NOT NULL", "(f.deleted IS NULL OR f.deleted=0)", clip_where()]
    params = clip_args()
    if args.kind and args.kind != "all":
        where.append("e.kind = ?")
        params.append(args.kind)
    if args.date_from:
        where.append("f.taken_at IS NOT NULL AND substr(f.taken_at,1,10) >= ?")
        params.append(args.date_from)
    if args.date_to:
        where.append("f.taken_at IS NOT NULL AND substr(f.taken_at,1,10) <= ?")
        params.append(args.date_to)
    sql = (
        "SELECT e.id AS eid, e.file_id, e.frame_t, e.kind AS ekind, e.emb, "
        "       f.id, f.path, f.taken_at, f.kind, f.duration, f.sha1 "
        "FROM embeddings e JOIN files f ON f.id = e.file_id "
        "WHERE " + " AND ".join(where)
    )
    rows = con.execute(sql, params).fetchall()
    if not rows and (args.date_from or args.date_to):
        # 时间过滤只对有 taken_at 的记录生效；一张都没有时多半是日期写错/数据缺失，
        # 直接说清楚，不要让人以为"检索坏了"。
        allrows = con.execute(
            "SELECT count(*) FROM embeddings e JOIN files f ON f.id = e.file_id "
            "WHERE e.emb IS NOT NULL AND (f.deleted IS NULL OR f.deleted=0)").fetchone()[0]
        die(f"时间范围内没有可用向量（{args.date_from or '-'} ~ {args.date_to or '-'}）。"
            f"当前型型 {CLIP_TAG} 有 {allrows} 个向量；taken_at 为空的记录不参与时间过滤。"
            f"去掉 --from/--to 再试。")
    if not rows:
        print(f"库里没有可用向量（kind={args.kind}，当前型型 {CLIP_TAG}，时间过滤="
              f"{args.date_from or '-'}~{args.date_to or '-'}）")
        _hint_other_models(con)
        return 0

    mat = np.stack([decode_emb(r["emb"]) for r in rows])
    if mat.shape[1] != vec.shape[0]:
        die(f"向量维度不匹配：库里 {mat.shape[1]}，CLIP 文本 {vec.shape[0]}（型型不一致？）")
    scores = mat @ vec

    # 同一文件多个视频帧时，按文件去重只留最高分那帧（用户要"照片/视频"，不是满屏同一段视频）
    # 另外：同一 sha1 的多份副本按内容去重（否则同一张照片在结果里出现好几次）。
    order = np.argsort(-scores, kind="stable")
    per_file = max(1, int(args.per_file))
    seen = {}
    seen_sig = {}
    picked = []
    for idx in order:
        r = rows[int(idx)]
        fid = r["file_id"]
        if seen.get(fid, 0) >= per_file:
            continue
        sig = _g(r, "sha1") or f"#{fid}"
        if seen_sig.get(sig, 0) >= per_file:
            continue
        seen[fid] = seen.get(fid, 0) + 1
        seen_sig[sig] = seen_sig.get(sig, 0) + 1
        picked.append((float(scores[int(idx)]), r))
        if len(picked) >= args.top * 4:  # 多取一些，后面可能再过阈值
            break

    if args.min_score:
        # --min-score 是按老型型的 cos 尺度写的；SigLIP2 的 cos 分布完全不同，
        # 这里换算成当前后端的等价截断线（只做排序截断，不是"相似度百分比"）。
        thr = clamp_min_score(args.min_score)
        if thr != args.min_score:
            print(f"  （--min-score {args.min_score} 按 {config.clip_backend()} 尺度换算为 cos>={thr:.3f}）",
                  file=sys.stderr)
        picked = [p for p in picked if p[0] >= thr]
    picked = picked[: args.top]

    results = [
        result_dict(r, r["frame_t"] if r["kind"] == "video" else None, sc)
        for sc, r in picked
    ]
    for res in results:
        res.pop("kind_dup", None)
    for res, (_sc, r) in zip(results, picked):
        res["kind"] = r["kind"]
        res["emb_kind"] = r["ekind"]

    print_results(results, f'语义检索（{CLIP_TAG}）：「{args.query}」  命中 {len(results)} 条'
                           f'（候选向量 {len(rows)}，阈值 {args.min_score or "无"}）',
                  fmt=args.format, html_out=getattr(args, "html", False),
                  html_name=f"clip_{args.query}")
    if len(results) == 1:
        print(f"\n最接近的一张：{results[0]['locator']}")
    return 0


# ============================================================ 2) face
def _face_hits(con, ref_emb, top, per_file=1, min_score=None, kind=None,
               exclude_file_id=None, named_only=None, reliable_only=None):
    """ArcFace 硬过滤：余弦 >= FACE_SAME_PERSON 的才算'同一个人'。

    reliable_only: 只用"可靠脸"（框短边足够大、detscore 足够高）参与身份判断。
    默认取 config 里的策略；小脸/假脸的向量仍留在库里供展示，但不当身份证据——
    实测一碗粥的碗沿能自我匹配到 cos=0.897，硬阈值挡不住"非人脸"。
    """
    th = config.FACE_SAME_PERSON if min_score is None else float(min_score)
    if reliable_only is None:
        reliable_only = getattr(config, "FACE_IDENTITY_RELIABLE_ONLY", True)
    where = ["fa.emb IS NOT NULL", "(f.deleted IS NULL OR f.deleted=0)"]
    params = []
    if reliable_only:
        where.append("COALESCE(fa.reliable, 1) = 1")
    if kind and kind != "all":
        where.append("f.kind = ?")
        params.append(kind)
    if exclude_file_id:
        where.append("f.id != ?")
        params.append(exclude_file_id)
    sql = (
        "SELECT fa.id AS fid, fa.file_id, fa.frame_t, fa.emb, fa.person_id, fa.cluster, "
        "       fa.det_score, fa.px_short, fa.reliable, f.path, f.taken_at, f.kind, "
        "       p.name AS person_name "
        "FROM faces fa JOIN files f ON f.id = fa.file_id "
        "LEFT JOIN persons p ON p.id = fa.person_id "
        "WHERE " + " AND ".join(where)
    )
    rows = con.execute(sql, params).fetchall()
    out = []
    seen = {}
    for r in rows:
        v = decode_emb(r["emb"])
        if v is None or v.shape[0] != ref_emb.shape[0]:
            continue
        sc = float(np.dot(ref_emb, v))
        if sc < th:
            continue  # 硬过滤：不是这个人，直接不要
        fid = r["file_id"]
        if seen.get(fid, 0) >= per_file:
            continue
        seen[fid] = seen.get(fid, 0) + 1
        out.append((sc, r))
    out.sort(key=lambda x: -x[0])
    return out[:top], len(rows), th


def cmd_face(args):
    ref_emb, info = biggest_face_emb(args.ref)
    print(f"参考照片：{args.ref}", file=sys.stderr)
    print(f"  检出人脸 {info['n_faces']} 张，取面积最大那张（边长≈{info['side']}px，"
          f"det={info['det_score']}）", file=sys.stderr)
    con = get_con(args.db)
    hits, n_total, th = _face_hits(con, ref_emb, args.top, per_file=args.per_file,
                                   min_score=args.min_score, kind=args.kind)
    results = []
    for sc, r in hits:
        results.append(result_dict(
            r, r["frame_t"], sc,
            extra={"face_id": r["fid"], "person": r["person_name"],
                   "cluster": r["cluster"], "det_score": r["det_score"]}
        ))
    print_results(results, f"人脸检索（同一人硬阈值 cos>={th}）  命中 {len(results)} 条"
                           f" / 参考向量对比 {n_total} 张脸", fmt=args.format,
                   html_out=getattr(args, "html", False),
                   html_name=f"face_{Path(args.ref).stem}")
    if not results:
        print("  没有达到同一人阈值的照片。说明这张参考照在库里没有匹配，"
              "或者索引还没跑完（faces 表为空）。")
    return 0


# ============================================================ 3) combine
def cmd_combine(args):
    """人脸硬过滤 → CLIP 排序。两路分开，绝不混分。"""
    ref_emb, info = biggest_face_emb(args.ref)
    print(f"参考照片：{args.ref}（人脸 {info['n_faces']} 张，取最大那张 "
          f"边长≈{info['side']}px）", file=sys.stderr)
    con = get_con(args.db)

    # 第 1 步：人脸硬过滤（这个人是谁）
    hits, n_total, th = _face_hits(con, ref_emb, top=10 ** 9, per_file=args.per_file,
                                   min_score=args.min_score, kind=args.kind)
    print(f"  第1步 人脸硬过滤：对比 {n_total} 张脸，cos>={th} 的有 {len(hits)} 张"
          f"（涉及 {len({h[1]['file_id'] for h in hits})} 个文件）", file=sys.stderr)
    if not hits:
        print("没有一张照片能确认是这个人（人脸未通过硬阈值），因此不做描述排序。")
        return 0
    face_score = {}
    face_row = {}
    for sc, r in hits:
        face_score[r["file_id"]] = max(face_score.get(r["file_id"], -1), sc)
        face_row.setdefault(r["file_id"], r)
    keep_ids = set(face_score)

    # 第 2 步：CLIP 只在这批文件内排序（哪张符合描述）
    vec = encode_texts([args.query])[0]
    ph = ",".join("?" * len(keep_ids))
    params = list(keep_ids)
    extra_where = ""
    if args.date_from:
        extra_where += " AND f.taken_at IS NOT NULL AND substr(f.taken_at,1,10) >= ?"
        params.append(args.date_from)
    if args.date_to:
        extra_where += " AND f.taken_at IS NOT NULL AND substr(f.taken_at,1,10) <= ?"
        params.append(args.date_to)
    rows = con.execute(
        "SELECT e.file_id, e.frame_t, e.kind AS ekind, e.emb, f.path, f.taken_at, f.kind "
        "FROM embeddings e JOIN files f ON f.id=e.file_id "
        f"WHERE e.emb IS NOT NULL AND e.file_id IN ({ph}) AND " + clip_where() + extra_where,
        params + clip_args()
    ).fetchall()

    scored = []
    if rows:
        mat = np.stack([decode_emb(r["emb"]) for r in rows])
        if mat.shape[1] != vec.shape[0]:
            die(f"向量维度不匹配：库里 {mat.shape[1]}，CLIP {vec.shape[0]}")
        sc = mat @ vec
        order = np.argsort(-sc, kind="stable")
        seen = {}
        for idx in order:
            r = rows[int(idx)]
            fid = r["file_id"]
            if seen.get(fid, 0) >= args.per_file:
                continue
            seen[fid] = seen.get(fid, 0) + 1
            scored.append((float(sc[int(idx)]), r))
    have_clip = {s[1]["file_id"] for s in scored}

    results = []
    for clip_sc, r in scored[: args.top]:
        fid = r["file_id"]
        fr = face_row.get(fid)
        d = result_dict(r, r["frame_t"] if r["kind"] == "video" else None, clip_sc,
                        extra={
                            "face_score": round(face_score.get(fid, 0.0), 4),
                            "person": fr["person_name"] if fr is not None else None,
                            "kind": r["kind"],
                        })
        results.append(d)

    # 通过了人脸但还没有 CLIP 向量的文件（索引没跑完）单独列出，不要静默丢掉
    no_clip = []
    if not args.top_only:
        for fid in keep_ids - have_clip:
            fr = face_row.get(fid)
            no_clip.append(result_dict(fr, None, None,
                                       extra={"face_score": round(face_score[fid], 4),
                                              "person": fr["person_name"],
                                              "note": "尚未计算 CLIP 向量"}))
    if args.format == "json":
        print(json.dumps({"results": results, "no_clip": no_clip}, ensure_ascii=False, indent=2))
    elif args.format == "md":
        print("| # | 人脸 cos（是否此人） | 描述分（排序用） | 位置 | 拍摄时间 | 已命名 |")
        print("|---|---|---|---|---|---|")
        for i, r in enumerate(results, 1):
            print(f"| {i} | {r['face_score']:.3f} | {r['score']:.4f} | `{r['locator']}` "
                  f"| {fmt_ts(r['taken_at'])} | {r['person'] or '-'} |")
    else:
        print(f"组合检索：先确认「是不是这个人」→ 再问「哪张符合描述」")
        print(f"  第1步 人脸硬过滤：cos>={th} 的文件 {len(keep_ids)} 个（未通过的直接排除，不参与排序）")
        print(f"  第2步 按描述「{args.query}」在这批文件内排序，返回 {len(results)} 条：")
        for i, r in enumerate(results, 1):
            tag = "[视频]" if r["kind"] == "video" else "[图片]"
            who = f"  已命名={r['person']}" if r["person"] else ""
            print(f"{i:2d}. {tag} {r['locator']}")
            print(f"      人脸 cos={r['face_score']:.3f}（确认是此人）   "
                  f"描述分={r['score']:.4f}   {fmt_ts(r['taken_at'])}{who}")
        if no_clip:
            print(f"\n另有 {len(no_clip)} 个文件通过了人脸但还没算 CLIP 向量（未排序）：")
            for r in no_clip[:10]:
                print(f"   - {r['locator']}  (face cos={r['face_score']})")
    if len(results) == 1:
        print(f"\n最符合的一张：{results[0]['locator']}")
    return 0


# ============================================================ 4) person
def cmd_person(args):
    con = get_con(args.db)
    where = ["(f.deleted IS NULL OR f.deleted=0)"]
    params = []
    spec_id = None
    spec_name = args.name
    if args.name and "#" in args.name:
        spec_name, pid = args.name.rsplit("#", 1)
        try:
            spec_id = int(pid)
        except ValueError:
            spec_id = None
        spec_name = spec_name.strip()
    if spec_id is not None:
        where.append("p.id = ?")
        params.append(spec_id)
    elif spec_name:
        where.append("p.name = ?")
        params.append(spec_name)
    if args.cluster is not None:
        where.append("fa.cluster = ?")
        params.append(int(args.cluster))
    if args.face_id is not None:
        where.append("fa.id = ?")
        params.append(int(args.face_id))
    if args.kind and args.kind != "all":
        where.append("f.kind = ?")
        params.append(args.kind)
    rows = con.execute(
        "SELECT fa.id AS fid, fa.file_id, fa.frame_t, fa.det_score, fa.cluster, "
        "       p.name AS person_name, f.path, f.taken_at, f.kind "
        "FROM faces fa JOIN files f ON f.id=fa.file_id "
        "LEFT JOIN persons p ON p.id=fa.person_id "
        "WHERE " + " AND ".join(where) + " ORDER BY f.taken_at DESC, fa.file_id",
        params
    ).fetchall()
    if not rows:
        who = args.name or (f"簇{args.cluster}" if args.cluster is not None else "")
        print(f"没有找到「{who}」的照片。")
        if args.name:
            print("  提示：先用 label.py --list-clusters 看有哪些簇，"
                  "再用 label.py --name <名字> --cluster <N> 打标签。")
        return 0

    per_file = {}
    for r in rows:
        if r["file_id"] not in per_file:
            per_file[r["file_id"]] = r
    items = list(per_file.values())
    if args.limit:
        items = items[: args.limit]
    results = []
    for r in items:
        results.append(result_dict(r, r["frame_t"], r["det_score"],
                                   extra={"face_id": r["fid"],
                                          "person": r["person_name"],
                                          "cluster": r["cluster"]}))
    who = args.name or (f"簇{args.cluster}" if args.cluster is not None else
                        (f"face#{args.face_id}" if args.face_id is not None else ""))
    hdr = f"人物「{who}」：{len(per_file)} 个文件（{len(rows)} 张脸）"
    if args.format == "list":
        print(hdr)
        for i, r in enumerate(results, 1):
            tag = "[视频]" if r["kind"] == "video" else "[图片]"
            print(f"{i:2d}. {tag} {r['locator']}  |  {fmt_ts(r['taken_at'])}"
                  f"  |  face cos={r['score']}")
    else:
        print_results(results, hdr, fmt=args.format, html_out=getattr(args, "html", False))
    return 0


# ============================================================ 5) audio
def _sql_like_escape(s):
    """把用户关键词里的 LIKE 通配符转义掉：搜 '%' / '_' 不该命中全部记录。"""
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def cmd_audio(args):
    con = get_con(args.db)
    kw = args.keyword
    like = f"%{_sql_like_escape(kw)}%"
    seg_hits = con.execute(
        "SELECT s.file_id, s.start_t, s.end_t, s.text, f.path, f.taken_at "
        "FROM segments s JOIN files f ON f.id=s.file_id "
        "WHERE s.text LIKE ? ESCAPE '\\' AND (f.deleted IS NULL OR f.deleted=0) "
        "ORDER BY f.id, s.start_t LIMIT ?", (like, args.top)
    ).fetchall()
    tr_hits = con.execute(
        "SELECT t.file_id, t.text, f.path, f.taken_at, f.duration "
        "FROM transcripts t JOIN files f ON f.id=t.file_id "
        "WHERE t.text LIKE ? ESCAPE '\\' AND (f.deleted IS NULL OR f.deleted=0) LIMIT ?",
        (like, args.top)
    ).fetchall()

    results = []
    for r in seg_hits:
        results.append({
            "file_id": r["file_id"],
            "path": r["path"],
            "taken_at": r["taken_at"],
            "frame_t": round(float(r["start_t"]), 2) if r["start_t"] is not None else None,
            "locator": loc_of(r["path"], r["start_t"]),
            "score": None,
            "text": r["text"],
            "match": "segment",
        })
    covered = {r["file_id"] for r in seg_hits}
    for r in tr_hits:
        if r["file_id"] in covered:
            continue
        i = r["text"].lower().find(kw.lower())
        results.append({
            "file_id": r["file_id"],
            "path": r["path"],
            "taken_at": r["taken_at"],
            "frame_t": None,
            "locator": loc_of(r["path"], None),
            "score": None,
            "text": r["text"][max(0, i - 40): i + 60] if i >= 0 else r["text"][:100],
            "match": "transcript",
        })
    results = results[: args.top]

    if args.format == "json":
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0
    print(f"音频检索：「{kw}」  命中 {len(results)} 条")
    if not results:
        print("  （没有匹配；确认 video.py 已经跑过音轨转写）")
        return 0
    for i, r in enumerate(results, 1):
        snip = " ".join(str(r["text"]).split())[:80]
        print(f"{i:2d}. {r['locator']}  |  {fmt_ts(r['taken_at'])}  |  …{snip}…")
    return 0


# ============================================================ 6) stats
def cmd_stats(args):
    con = get_con(args.db)

    def one(sql, *p):
        try:
            return con.execute(sql, p).fetchone()[0]
        except Exception:
            return 0

    n_files = one("SELECT count(*) FROM files")
    n_img = one("SELECT count(*) FROM files WHERE kind='image' AND deleted=0")
    n_vid = one("SELECT count(*) FROM files WHERE kind='video' AND deleted=0")
    n_done = one("SELECT count(*) FROM files WHERE status='done'")
    n_emb = one("SELECT count(*) FROM embeddings")
    n_emb_cur = one("SELECT count(*) FROM embeddings WHERE model=?", CLIP_TAG)
    n_face = one("SELECT count(*) FROM faces")
    n_person = one("SELECT count(*) FROM persons")
    n_tr = one("SELECT count(*) FROM transcripts")
    rng = con.execute("SELECT min(taken_at), max(taken_at) FROM files "
                      "WHERE taken_at IS NOT NULL").fetchone()
    print(f"索引库：{config.DB_PATH}")
    print(f"  文件      {n_files}  （图片 {n_img} / 视频 {n_vid}，已完成索引 {n_done}）")
    print(f"  图像向量  {n_emb}（当前型型 {n_emb_cur}；型型 {CLIP_TAG}，后端 {CLIP_BACKEND}）")
    print(f"  人脸向量  {n_face}")
    print(f"  已命名人物 {n_person}")
    print(f"  音轨转写  {n_tr}")
    print(f"  时间范围  {fmt_ts(rng[0])} ~ {fmt_ts(rng[1])}")
    if n_emb == 0:
        print("  提示：embeddings 为空 → 文本检索没有候选，先跑 embed.py")
    elif n_emb_cur < n_emb:
        print(f"  ⚠️ 还有 {n_emb - n_emb_cur} 个其它型型的向量（已隔离，不参与检索）；"
              f"需要的话跑 embed.py --redo / video.py --redo")
    if n_face == 0:
        print("  提示：faces 为空 → 人脸检索没有候选，先跑 embed.py")
    return 0


# ============================================================ CLI
def build_parser():
    p = argparse.ArgumentParser(
        prog="search.py",
        description="照片/视频检索：描述找图、按人找图、人脸硬过滤+描述排序、音频关键词。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            '  python search.py text "a dog running on the beach" --top 5\n'
            '  python search.py text "生日蛋糕" --from 2022-01-01 --to 2022-12-31\n'
            "  python search.py face D:\\ref.jpg --top 10\n"
            '  python search.py combine D:\\ref.jpg "海边 玩耍" --top 5\n'
            "  python search.py person --name 张三\n"
            '  python search.py audio "生日快乐"'
        ),
    )
    sub = p.add_subparsers(dest="cmd", metavar="<command>")

    def common(sp):
        sp.add_argument("--db", default=None, help="索引库路径（默认 config.DB_PATH）")
        sp.add_argument("--top", type=int, default=10, help="返回条数（默认 10）")
        sp.add_argument("--format", choices=["list", "json", "md"], default="list",
                        help="输出格式（默认 list；json 便于程序/GUI 调用）")
        sp.add_argument("--kind", choices=["image", "video", "all"], default="all",
                        help="只搜图片 / 只搜视频 / 全部（默认 all）")
        sp.add_argument("--html", action="store_true",
                        help="额外输出可点击的缩略图相册（HTML），路径会打印出来")

    sp = sub.add_parser("text", help="用一句描述找照片（CLIP 文本检索）")
    sp.add_argument("query", help="描述，中英文都可")
    sp.add_argument("--from", dest="date_from", default=None, help="起始日期 YYYY-MM-DD")
    sp.add_argument("--to", dest="date_to", default=None, help="结束日期 YYYY-MM-DD")
    sp.add_argument("--min-score", type=float, default=None,
                    help="余弦下限（如 0.25；默认不设，只排序。SigLIP2 会自动按分布换算）")
    sp.add_argument("--per-file", type=int, default=1,
                    help="同一文件最多取几条（视频多帧时默认只留最高分帧）")
    common(sp)
    sp.set_defaults(func=cmd_text)

    sp = sub.add_parser("face", help="用参考照片找同一个人的其他照片（ArcFace 硬阈值）")
    sp.add_argument("ref", help="参考照片（用其中面积最大的那张脸）")
    sp.add_argument("--min-score", type=float, default=None,
                    help=f"覆盖同一人阈值（默认 config.FACE_SAME_PERSON={config.FACE_SAME_PERSON}）")
    sp.add_argument("--per-file", type=int, default=1, help="同一文件最多取几条")
    common(sp)
    sp.set_defaults(func=cmd_face)

    sp = sub.add_parser("combine", help="人脸照 + 描述：先确认是这个人，再按描述排序")
    sp.add_argument("ref", help="参考照片")
    sp.add_argument("query", help="描述，例如 '海边' / 'smiling'")
    sp.add_argument("--min-score", type=float, default=None, help="覆盖同一人阈值")
    sp.add_argument("--from", dest="date_from", default=None, help="起始日期 YYYY-MM-DD")
    sp.add_argument("--to", dest="date_to", default=None, help="结束日期 YYYY-MM-DD")
    sp.add_argument("--per-file", type=int, default=1, help="同一文件最多取几条")
    sp.add_argument("--top-only", action="store_true", help="不列出缺 CLIP 向量的文件")
    common(sp)
    sp.set_defaults(func=cmd_combine)

    sp = sub.add_parser("person", help="列出已命名人物的照片（也可按簇号）")
    sp.add_argument("--name", default=None, help="人物名（label.py 里打的标签）")
    sp.add_argument("--cluster", type=int, default=None, help="簇号（未命名的簇也能看）")
    sp.add_argument("--face-id", type=int, default=None, help="具体某个 face id")
    sp.add_argument("--limit", type=int, default=None, help="最多列几个文件")
    common(sp)
    sp.set_defaults(func=cmd_person)

    sp = sub.add_parser("audio", help="在视频音轨转写里找关键词，返回时间点")
    sp.add_argument("keyword", help="关键词（中文直接匹配）")
    common(sp)
    sp.set_defaults(func=cmd_audio)

    sp = sub.add_parser("stats", help="看看库里有什么")
    common(sp)
    sp.set_defaults(func=cmd_stats)
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    if not getattr(args, "cmd", None):
        p.print_help()
        return 0
    try:
        return args.func(args) or 0
    except KeyboardInterrupt:
        return 130
    except SystemExit:
        raise
    except Exception as e:
        import traceback
        print(f"[异常] {type(e).__name__}: {e}", file=sys.stderr)
        if os.environ.get("PVS_DEBUG"):
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
