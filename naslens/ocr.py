"""OCR 文本索引：给照片/视频帧读出画面里的文字，用于搜索"机柜 LA_C10_1""设备 64PP0602"这类编号。

动机：CLIP 只能按**画面风格**找图，读不出贴纸上的数字/编号。
用户找"洛杉矶机房 机柜 201"，本质是**搜画面里的文字**，必须靠 OCR。

## 两套后端
  · `rapidocr`  —— **默认，在用**。传统检测+识别（CRAFT/CRNN 系），~1 张/秒。
                   实测（2026-12-11，4 张目标图）3/4 命中；`LA_C10_1` 会读成 `LA_EZ_C10_1`。
  · `paddle_vl` —— **实验性，默认不启用**。PaddlePaddle/PaddleOCR-VL 0.9B（VLM）。
                   **实测结论：对机房布线照没有收益，不要用它重跑全库**（见下方"已知限制"）。
两套结果**分开存**在 ocr_text 表里（backend 列），互不覆盖，方便 A/B 与回退。

用法：
  python ocr.py --index                          # 增量 OCR（默认后端 rapidocr）
  python ocr.py --index --backend paddle_vl --redo   # 实验后端，结果单独存，不覆盖旧结果
  python ocr.py --index --limit 50               # 限量试跑
  python ocr.py --find "LA_C10_1"                # 在已 OCR 结果里搜文本（精确 + 容错匹配）
  python ocr.py --find "64PP0602" --backend rapidocr  # 只看某个后端的结果
  python ocr.py --find "201" --context-any "LA|Los Angeles|洛杉矶"

────────────────────────────────────────────────────────────────────────────
## 已知限制：小标签在本分辨率下不可读（2026-12-11 实测，重要）

**根因是品牌标签在原图里太小，不是 OCR 模型不行。**

实测一张 4284x5712 的机房照片（4284x5712）：线缆标签 `Fr:LA_C1002_1 Gi0/0/1`
在整张画面里只有 **~100 px 宽 ≈ 2% 画幅**。任何"整图 → 缩到 ~2000 px → 推理"的做法
都会把这个标签压到十几像素，字形信息在送进模型之前就已经丢了。

证据（多条独立路线指向同一结论）：
  1. **teacher-forcing 测试**：把 `LA_C1002_1` 的 token 强制喂进 PaddleOCR-VL，
     模型**无法输出**这串 —— 说明不是解码/实现问题，是输入里没有这个信息。
  2. PaddleOCR-VL 整图推理：**输出退化**（`30204_1A_C01_1 / 301_1C01_1 G17/0/5` 无限重复）。
  3. 官方 PaddleOCR 3.8 原生管线：`PP-DocLayoutV2` 把整张机柜照片判成「一张图片」，**一个文本框都不切**
     （它是文档解析器，要求画面里有干净文本块）；关掉版面检测后 4 分钟/张且无结果。
  4. 对照组：**同一标签裁出来放大 3 倍**再送 PaddleOCR-VL → 读出 `F14A C1002-1 C0101`
     （`C1002-1` 已接近 `LA_C1002_1`）；RapidOCR 在放大裁剪上也能读出 `Fr:LA_C1002_1G0/0/1`。

**建议路线（已验证有效，代码见下方 rapidocr_zoom / zoom_reread）**：标签区域检测 + 局部放大重 OCR
  用**整图 OCR 已有的检测框**当锚点（不需要训练检测器），外扩后回原图裁剪、放大 4 倍再 OCR。
  **实测（200 张带标签候选，2026-12-11）**：
    union 口径（原 OCR ∪ 放大重读，只增不减）：补全 127 / 无变化 73 / **变差 0**
    zoom-only 口径（只用放大结果）：补全 127 / 无变化 38 / 变差 35 —— **所以必须用 union 口径**，
    放大后的裁剪会漏掉一部分原图能读到的大字，但**永远不该丢掉原结果**。
  典型补全：`LA_C1002` → `LA_C1002_1`（IMG_8594/8601）、`LA_C1002_1PW`（IMG_8601）、
  `X2LOA_3_ILS0431S2C2P1`（IMG_5183）。
  仍有局限：`LA_C10_1`（IMG_8605）放大后仍读成 `LA EZ_C10_1`，**标签贴片本身的字形/反光问题**，
  单靠放大解决不了。


## 试过但不建议的路线（留给后人别重走）
  · **PP-OCRv5**（paddleocr 3.8 + paddlepaddle 3.3.1，ONNX Runtime 引擎可跑）：
    `64PP0602` ✓、`X1OLDF_1` ✓（RapidOCR 会切成 `X1OLDF_1Up7,8`），
    但 `LA_C1002_1` ✗、`LA_C10_1` 读成 `LAEZ_C10_1`（RapidOCR 反而对）。
    **两套各有胜负，不构成决定性升级**，还要额外拖进整套 paddlepaddle/paddlex。
    另注：pip 装到的 `paddlepaddle 3.3.1` 是 **CPU 版**，PaddleX 默认 GPU 推理会报
    `NotImplementedError (onednn ConvertPirAttribute2RuntimeAttribute)`，必须 `engine="onnxruntime"` 才能跑。
  · **transformers 4.57.3 + trust_remote_code 直接推理**：能加载（fp16 约 1.8 GB，7 GB 显存够），
    但远程代码是给 transformers≥5 写的，得先补丁才能跑，且**结果退化**，见上。

## A/B 实测（2026-12-11，4 张目标图，整图推理）—— 路径里的反斜杠用 / 代替，避免转义
  目标编号        路径                       rapidocr（默认）                         paddle_vl（实验）
  LA_C1002_1      X:/2026/09/IMG_8593.HEIC   ✓ `Fr:LA_C1002_1Gi0/0/1` + `LA_C10_1`    ✗ 退化，无该串
  64PP0602        X:/2022/06/IMG_4755.JPG    ✓ `LOA_1__64PP0602`                      ✓（但其余文字几乎全丢）
  X1OLDF_1        X:/2022/07/IMG_5183.JPG    ✓ `X1OLDF_1Up7,8` / `...DN19.20`         ✗ 退化，无该串
  LA_C10_1        X:/2026/09/IMG_8605.HEIC   ✗ 读成 `LA_EZ_C10_1`                     ✗ 读成 `LAEZ_C10_1`（PP-OCRv5 同错）
  耗时：rapidocr 约 1.1–2.1 s/张（含读图）；paddle_vl 约 7 s/张（fp16/4090，且输出退化）。
  结论：**保持 rapidocr**，paddle_vl 只作对照保留，不要用它重跑全库。

## 环境注意
  1. 本机 torch 是 **2.11.0+cu128**，装依赖前后都必须确认没被换成 CPU 版：
       python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
  2. paddle_vl 后端**不在主环境里**（主环境没有 paddlepaddle）。当前实现走
     transformers + trust_remote_code，要求 HF 匿名可下载（`PaddlePaddle/PaddleOCR-VL` 是公开仓库，
     不要 token、不要登录）。它的 modeling 代码在 transformers 4.57.3 上需要补丁才能生成：
     `@check_model_inputs` 语义不同 → 由下方 `_patch_hf_module_cache()` 在加载前定点处理。
     **该后端只用于实验/对照，默认 OCR_BACKEND="rapidocr"。**
────────────────────────────────────────────────────────────────────────────
"""
import argparse
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import naslens.config as config  # noqa: E402

# ---------------------------------------------------------------- OCR 配置
OCR_BACKEND = os.environ.get("PVS_OCR_BACKEND", "rapidocr")   # rapidocr | paddle_vl
OCR_RAPID_MAX_EDGE = 2000      # 传统 OCR 的输入长边（沿用旧值，保证 A/B 可比）

# --- paddle_vl（实验性）---
OCR_VL_MODEL = os.environ.get("PVS_OCR_VL_MODEL", "PaddlePaddle/PaddleOCR-VL")
OCR_VL_MAX_EDGE = int(os.environ.get("PVS_OCR_VL_MAX_EDGE", "2000"))    # VLM 输入长边（太大很慢）
OCR_VL_MAX_NEW_TOKENS = int(os.environ.get("PVS_OCR_VL_MAX_TOKENS", "1024"))
OCR_VL_PROMPT = "OCR:"
DB_PATH = config.DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS ocr_text (
    id        INTEGER PRIMARY KEY,
    file_id   INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    frame_t   REAL,
    text      TEXT,
    n_boxes   INTEGER,
    created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_ocr_file ON ocr_text(file_id);
CREATE INDEX IF NOT EXISTS idx_ocr_text ON ocr_text(text);
"""


def ensure_schema(con):
    """建表 + 迁移：加 backend 列（db.py 由别人维护，这里自己 PRAGMA 检查 + ALTER）。"""
    con.executescript(SCHEMA)
    cols = [r[1] for r in con.execute("PRAGMA table_info(ocr_text)")]
    if "backend" not in cols:
        con.execute("ALTER TABLE ocr_text ADD COLUMN backend TEXT")
    con.execute("CREATE INDEX IF NOT EXISTS idx_ocr_backend ON ocr_text(backend, file_id)")
    con.execute("UPDATE ocr_text SET backend='rapidocr' WHERE backend IS NULL")
    con.commit()


# ---------------------------------------------------------------- 读图
def read_image_bgr(path, max_edge=2000):
    import cv2
    import numpy as np

    p = str(path)
    ext = Path(p).suffix.lower()
    if ext in {".heic", ".heif"}:
        try:
            import pillow_heif

            pillow_heif.register_heif_opener()
        except Exception:
            pass
        from PIL import Image, ImageOps

        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            arr = np.asarray(im)
        img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    else:
        data = np.fromfile(p, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if max_edge and max(h, w) > max_edge:
        s = max_edge / float(max(h, w))
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


def read_image_pil(path, max_edge=None):
    """读成 PIL RGB（HEIC 也支持）。paddle_vl 后端用。"""
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except Exception:
        pass
    from PIL import Image, ImageOps

    with Image.open(str(path)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max_edge:
            im.thumbnail((max_edge, max_edge))
        return im.copy()


# ---------------------------------------------------------------- 后端：RapidOCR
_rapid = None


def _rapid_engine():
    global _rapid
    if _rapid is None:
        from rapidocr_onnxruntime import RapidOCR

        _rapid = RapidOCR()
    return _rapid


def ocr_rapid(path):
    """返回 (text, n_boxes)：按检测框拼成 ' | ' 分隔的整串文字（与历史库内格式一致）。"""
    eng = _rapid_engine()
    img = read_image_bgr(path, max_edge=OCR_RAPID_MAX_EDGE)
    if img is None:
        return None, 0
    res, _ = eng(img)
    if not res:
        return "", 0
    texts = [str(x[1]) for x in res]
    return " | ".join(texts), len(texts)


# ---------------------------------------------------------------- 放大重读（rapidocr_zoom）
# 动机见模块顶部「已知限制」：标签在原图里只有 ~100 px，整图缩到 2000 px 后信息已丢。
# 做法：用**整图 OCR 已有的检测框**当锚点（不需要训练检测器），把疑似编号的框
# 向外扩 BOX_PAD 倍 → 放大 ZOOM_SCALE 倍（Lanczos）→ 只对这一小块重跑 RapidOCR。
# 结果写 backend='rapidocr_zoom'，**不覆盖**原本的 rapidocr 结果。
ZOOM_SCALE = float(os.environ.get("PVS_ZOOM_SCALE", "4.0"))       # 裁剪图放大倍数
ZOOM_PAD = float(os.environ.get("PVS_ZOOM_PAD", "0.6"))           # 框每边外扩比例（相对框宽高）
ZOOM_MIN_EDGE = int(os.environ.get("PVS_ZOOM_MIN_EDGE", "700"))    # 放大后长边不足则继续放大
ZOOM_MAX_EDGE = int(os.environ.get("PVS_ZOOM_MAX_EDGE", "1400"))   # 放大后长边上限（越小越快）
ZOOM_SCORE = float(os.environ.get("PVS_ZOOM_SCORE", "0.90"))      # 只重读置信度低于此值的框
ZOOM_BATCH_MAX_H = int(os.environ.get("PVS_ZOOM_BATCH_MAX_H", "4000"))  # 纵向拼接后最大高度
ZOOM_MAX_BOXES = int(os.environ.get("PVS_ZOOM_MAX_BOXES", "6"))   # 单张图最多重读多少个锚点

# 疑似编号 token：含分隔符(_, -, ., /, :)或字母数字混排且长度够
_CODEY = re.compile(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9_\-./:]{4,}$")
_PREFIXY = re.compile(r"^(?:Fr|To|L|LA|LOA)[:._\-]", re.I)


def _is_codey(text):
    """这个检测框里的文字像不像（残缺的）编号/标签。"""
    t = str(text or "").strip()
    if not t:
        return False
    for part in re.split(r"[\s]+", t):
        if _CODEY.match(part) or _PREFIXY.match(t):
            return True
    return False


def _box_xyxy(box):
    import numpy as np

    b = np.asarray(box, dtype=float).reshape(-1, 2)
    return (float(b[:, 0].min()), float(b[:, 1].min()),
            float(b[:, 0].max()), float(b[:, 1].max()))


def zoom_reread(img_bgr, full_res, anchors=None):
    """对整图 OCR 的疑似编号框做局部放大重读。

    img_bgr : 整图 OCR 用的缩略图（缩放后的），用于取检测框
    full_res: 原图完整的 BGR（未缩放过），用于裁剪高清区域 —— 这是关键，
              在缩略图上裁剪仍然是糊的，必须回到原始分辨率裁。
    anchors : [(text, score)] 可选；不给就自己跑一遍整图 OCR 取框。

    返回 dict：
      {'zoom_text': '...',  放大重读得到的文本（去重保序，' | ' 拼接）
       'n_anchors': 锚点框数量,
       'orig_text': 整图 OCR 文本（用于对照）}
    """
    import cv2

    eng = _rapid_engine()
    if anchors is None:
        res, _ = eng(img_bgr)
        res = res or []
    else:
        res = anchors
    orig = " | ".join(str(x[1]) for x in res)

    H, W = full_res.shape[:2]
    h, w = img_bgr.shape[:2]
    sx, sy = W / float(w), H / float(h)   # 缩略图 → 原图坐标映射

    pieces = []

    def _ocr_patch(x1, y1, x2, y2, scale):
        x1 = max(0, min(W - 2, int(x1))); x2 = max(x1 + 2, min(W, int(x2)))
        y1 = max(0, min(H - 2, int(y1))); y2 = max(y1 + 2, min(H, int(y2)))
        patch = full_res[y1:y2, x1:x2]
        if patch.size == 0:
            return ""
        nw, nh = int((x2 - x1) * scale), int((y2 - y1) * scale)
        if max(nw, nh) > ZOOM_MAX_EDGE:
            k = ZOOM_MAX_EDGE / float(max(nw, nh))
            nw, nh = max(2, int(nw * k)), max(2, int(nh * k))
        if max(nw, nh) < ZOOM_MIN_EDGE:
            k = ZOOM_MIN_EDGE / float(max(nw, nh))
            nw, nh = int(nw * k), int(nh * k)
        up = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        out, _ = eng(up)
        return " | ".join(str(x[1]) for x in (out or []))

    n_anchor = 0
    for item in res:
        box, txt, score = item[0], item[1], (float(item[2]) if len(item) > 2 else 1.0)
        if score >= ZOOM_SCORE and not _is_codey(txt):
            continue
        if not _is_codey(txt):
            continue
        n_anchor += 1
        bx1, by1, bx2, by2 = _box_xyxy(box)
        # 缩略图坐标 → 原图坐标，再按 ZOOM_PAD 外扩
        X1, Y1, X2, Y2 = bx1 * sx, by1 * sy, bx2 * sx, by2 * sy
        bw, bh = X2 - X1, Y2 - Y1
        pad = max(bw, bh) * ZOOM_PAD
        X1 -= pad; Y1 -= pad; X2 += pad; Y2 += pad
        t = _ocr_patch(X1, Y1, X2, Y2, ZOOM_SCALE)
        if t:
            pieces.append(t)

    # 去重保序
    seen, uniq = set(), []
    for p in pieces:
        for seg in p.split(" | "):
            s = seg.strip()
            if s and s not in seen:
                seen.add(s)
                uniq.append(s)
    zoom_text = " | ".join(uniq)
    # **只保留"补全"**：zoom 结果与原文本取并集，绝不丢弃原 OCR 读到的东西
    known = {s.strip() for s in (orig or "").split(" | ") if s.strip()}
    merged = list(orig_segs(orig))
    for s in uniq:
        if s not in known:
            merged.append(s)
    return {"zoom_text": zoom_text,
            "merged_text": " | ".join(merged),
            "n_anchors": n_anchor,
            "orig_text": orig}


def zoom_index(con, backend, limit=0, only_prefix=None, out=None):
    """把 rapidocr_zoom 结果写库（backend 列区分，不覆盖 rapidocr）。

    only_prefix: 只处理路径以该前缀开头的文件（如 '\\\\nas\\photos\\2026\\'），用于分批跑。
    每 100 张 commit 一次；已完成的文件按 backend 跳过，可中断续跑。
    """
    ensure_schema(con)
    done = {r[0] for r in con.execute(
        "select distinct file_id from ocr_text where backend=?", (backend,))}
    sql = "select id, path from files where deleted=0 and kind='image'"
    params = ()
    if only_prefix:
        sql += " and path like ?"
        params = (only_prefix.replace("_", "\\_").replace("%", "\\%") + "%",)
    sql += " order by id"
    rows = [r for r in con.execute(sql, params).fetchall() if r[0] not in done]
    if limit:
        rows = rows[:limit]
    print(f"[{backend}] 待处理 {len(rows)} 张（已完成 {len(done)}）", file=sys.stderr)
    if not rows:
        return 0

    eng = _rapid_engine()
    ok = fail = 0
    t0 = time.time()
    for i, (fid, path) in enumerate(rows, 1):
        try:
            thumb = read_image_bgr(path, max_edge=OCR_RAPID_MAX_EDGE)
            if thumb is None:
                fail += 1
                continue
            res, _ = eng(thumb)
            res = res or []
            orig_text = " | ".join(str(x[1]) for x in res)
            anchors = [x for x in res if _is_codey(x[1])][:ZOOM_MAX_BOXES]
            merged_text = orig_text          # union 语义：没有锚点时就是原文本
            if anchors:
                full = read_image_bgr(path, max_edge=0)
                if full is not None:
                    batches, n_crops = zoom_batches(thumb, full, anchors=anchors)
                    pieces = []
                    for b in batches:
                        o, _ = eng(b)
                        pieces.extend(str(x[1]) for x in (o or []))
                    seen, uniq = set(), []
                    for s in pieces:
                        s = s.strip()
                        if s and s not in seen:
                            seen.add(s)
                            uniq.append(s)
                    known = {s.strip() for s in orig_segs(orig_text)}
                    merged = list(known)
                    for s in uniq:
                        if s not in known:
                            merged.append(s)
                    merged_text = " | ".join(merged)
            if merged_text:
                con.execute(
                    "insert into ocr_text(file_id, frame_t, text, n_boxes, created_at, backend) "
                    "values (?,?,?,?,?,?)",
                    (fid, None, merged_text, len(merged_text.split(" | ")), time.time(), backend))
            ok += 1
        except Exception as e:  # noqa: BLE001
            fail += 1
            print("  fail", Path(path).name, type(e).__name__, e, file=sys.stderr)
        if i % 100 == 0:
            con.commit()
            el = time.time() - t0
            print(f"  {i}/{len(rows)} ok={ok} fail={fail} {i/el:.2f} 张/秒 "
                  f"已用 {el/60:.0f} 分钟", file=sys.stderr)
    con.commit()
    el = time.time() - t0
    print(f"完成 [{backend}] ok={ok} fail={fail} 用时 {el/60:.1f} 分钟", file=sys.stderr)
    return 0


def orig_segs(text):
    return [s.strip() for s in (text or "").split(" | ") if s.strip()]


def _crop_scaled(full_res, x1, y1, x2, y2, scale):
    """从原图裁一块并放大（LANCZOS），边做边夹紧尺寸，避免对超大图做多余的高质量重采样。"""
    import cv2

    H, W = full_res.shape[:2]
    x1 = max(0, min(W - 2, int(x1))); x2 = max(x1 + 2, min(W, int(x2)))
    y1 = max(0, min(H - 2, int(y1))); y2 = max(y1 + 2, min(H, int(y2)))
    patch = full_res[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    nw, nh = int((x2 - x1) * scale), int((y2 - y1) * scale)
    if max(nw, nh) > ZOOM_MAX_EDGE:
        k = ZOOM_MAX_EDGE / float(max(nw, nh))
        nw, nh = max(2, int(nw * k)), max(2, int(nh * k))
    if max(nw, nh) < ZOOM_MIN_EDGE:
        k = ZOOM_MIN_EDGE / float(max(nw, nh))
        nw, nh = int(nw * k), int(nh * k)
    return cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_LANCZOS4)


def zoom_batches(img_bgr, full_res, anchors=None, max_boxes=6):
    """生成「按批放大后的裁剪图」，供调用方批量送 OCR。

    RapidOCR 单张推理的固定开销约 0.8s，逐框调用会把这个开销乘以锚点数。
    这里把同一张图的多个锚点裁剪**横向拼成一张长图**（或分批），一次推理搞定。
    """
    import numpy as np

    eng = _rapid_engine()
    if anchors is None:
        res, _ = eng(img_bgr)
        res = res or []
    else:
        res = anchors
    H, W = full_res.shape[:2]
    h, w = img_bgr.shape[:2]
    sx, sy = W / float(w), H / float(h)

    crops = []
    for item in res:
        box, txt = item[0], item[1]
        score = float(item[2]) if len(item) > 2 else 1.0
        if not _is_codey(txt):
            continue
        bx1, by1, bx2, by2 = _box_xyxy(box)
        X1, Y1, X2, Y2 = bx1 * sx, by1 * sy, bx2 * sx, by2 * sy
        bw, bh = X2 - X1, Y2 - Y1
        pad = max(bw, bh) * ZOOM_PAD
        c = _crop_scaled(full_res, X1 - pad, Y1 - pad, X2 + pad, Y2 + pad, ZOOM_SCALE)
        if c is not None:
            crops.append(c)

    batches = []
    for i in range(0, len(crops), max_boxes):
        group = crops[i:i + max_boxes]
        target_w = max(c.shape[1] for c in group)
        normed = []
        for c in group:
            if c.shape[1] != target_w:
                normed.append(cv2_width_scale(c, target_w / float(c.shape[1])))
            else:
                normed.append(c)
        if len(normed) == 1:
            batches.append(normed[0])
            continue
        hsum = sum(c.shape[0] for c in normed)
        if hsum > ZOOM_BATCH_MAX_H:
            batches.extend(normed)      # 叠起来太高 → 逐个送
        else:
            batches.append(np.vstack(normed))
    return batches, len(crops)


def cv2_width_scale(img, k):
    """把图等比缩放到指定高度（k 是高度倍数）。"""
    import cv2

    nh = max(2, int(round(img.shape[0] * k)))
    nw = max(2, int(round(img.shape[1] * k)))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)


def codey_tokens(text):
    """编号样 token：字母数字混排，长度 >= 4。"""
    out = set()
    for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9_\-./:]{3,}", text or ""):
        t = m.group(0)
        if re.search(r"[A-Za-z]", t) and re.search(r"\d", t):
            out.add(t.upper())
    return out


def norm_code(t):
    return re.sub(r"[^A-Z0-9]", "", (t or "").upper())


# ---------------------------------------------------------------- 后端：PaddleOCR-VL（实验性）
# ⚠️ 默认不启用。整图推理会退化/丢小标签，详见模块顶部"已知限制"。
_vl = None
_vl_state = {"dtype": None, "device": None}


def _patch_hf_module_cache():
    """让 PaddleOCR-VL 的远程 modeling 代码能在 transformers 4.57.3 上生成。

    远程代码按 transformers>=5 写：`@check_model_inputs` 在 4.57 里是"装饰器本身"，
    而这里的调用方式会让 forward 拿不到 input_ids（`TypeError: ... unexpected keyword argument 'input_ids'`）。
    做法：在 HF 动态模块缓存里把那一行换成等价的 identity 装饰器 `_keep_attention_helper`。
    幂等：已打过就不再改；文件不存在（模型没下载过）时什么也不做。
    """
    import glob

    helper = (
        "def _keep_attention_helper(fn):\n"
        "    \"\"\"transformers<5 兼容壳：抵消 @check_model_inputs 的误用，直接返回原函数。\"\"\"\n"
        "    return fn\n\n\n"
    )
    pat = os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface", "modules",
        "transformers_modules", "PaddlePaddle", "PaddleOCR_hyphen_VL", "*",
        "modeling_paddleocr_vl.py")
    for f in glob.glob(pat):
        try:
            src = open(f, encoding="utf-8").read()
        except OSError:
            continue
        lines = src.split("\n")
        changed = False
        if "_keep_attention_helper" not in src:
            # 1) 插入 helper（紧跟 "import inspect" 之后）
            for i, ln in enumerate(lines):
                if ln.strip() == "import inspect":
                    lines[i + 1:i + 1] = ["", "", helper.rstrip("\n")]
                    changed = True
                    break
        # 2) 把被误用的 @check_model_inputs 改名为 identity 装饰器
        for i, ln in enumerate(lines):
            if ln.strip() == "@check_model_inputs":
                lines[i] = ln.replace("@check_model_inputs", "@_keep_attention_helper")
                changed = True
        if changed:
            try:
                open(f, "w", encoding="utf-8").write("\n".join(lines))
            except OSError:
                pass


def _vl_engine():
    """懒加载 PaddleOCR-VL：fp16 on CUDA，OOM/无卡自动降级 CPU fp32。"""
    global _vl
    if _vl is not None:
        return _vl
    import torch
    from transformers import AutoModelForCausalLM, AutoProcessor

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    _patch_hf_module_cache()
    proc = AutoProcessor.from_pretrained(OCR_VL_MODEL, trust_remote_code=True)
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            OCR_VL_MODEL, trust_remote_code=True, dtype=dtype)
        if use_cuda:
            model = model.to("cuda")
        model = model.eval()
        _vl_state.update(dtype=dtype, device="cuda" if use_cuda else "cpu")
    except Exception as e:  # noqa: BLE001  显存不够 etc.
        print(f"[ocr] GPU 加载失败（{type(e).__name__}: {e}），降级 CPU", file=sys.stderr)
        model = AutoModelForCausalLM.from_pretrained(
            OCR_VL_MODEL, trust_remote_code=True, dtype=torch.float32).eval()
        _vl_state.update(dtype=torch.float32, device="cpu")
    _vl = (model, proc)
    return _vl


def _dedupe_lines(text):
    """PaddleOCR-VL 会重复输出同一行（整图推理时的退化现象），这里去重保序。"""
    seen = set()
    out = []
    for ln in text.split("\n"):
        k = ln.strip()
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(k)
    return out


def ocr_paddle_vl(path):
    """返回 (text, n_blocks)。实验性：整图推理对机房照会退化，见模块顶部说明。"""
    import torch

    model, proc = _vl_engine()
    img = read_image_pil(path, max_edge=OCR_VL_MAX_EDGE)
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": img},
        {"type": "text", "text": OCR_VL_PROMPT},
    ]}]
    inputs = proc.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt")
    dev = _vl_state["device"]
    inputs = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=OCR_VL_MAX_NEW_TOKENS,
                             do_sample=False, use_cache=True)
    gen = out[:, inputs["input_ids"].shape[1]:]
    txt = proc.batch_decode(gen, skip_special_tokens=True)[0].replace("\r\n", "\n")
    lines = _dedupe_lines(txt)
    return " | ".join(lines), len(lines)


BACKENDS = {
    "rapidocr": ocr_rapid,
    "paddle_vl": ocr_paddle_vl,
}


def run_ocr(path, backend):
    fn = BACKENDS.get(backend)
    if fn is None:
        raise ValueError(f"未知 OCR 后端：{backend}（可选 {list(BACKENDS)}）")
    return fn(path)


def _engine():
    """向后兼容旧调用方（video.py 等）：默认后端的引擎。"""
    if OCR_BACKEND == "paddle_vl":
        return _vl_engine()
    return _rapid_engine()


# ---------------------------------------------------------------- 批量建索引
def ocr_index(args):
    backend = getattr(args, "backend", None) or OCR_BACKEND
    redo = bool(getattr(args, "redo", False))
    con = sqlite3.connect(str(config.DB_PATH))
    ensure_schema(con)

    done = {r[0] for r in con.execute(
        "select distinct file_id from ocr_text where backend=?", (backend,))}
    sql = "select id, path, kind from files where deleted=0 and kind='image' order by id"
    rows = [r for r in con.execute(sql).fetchall() if redo or r[0] not in done]
    if args.limit:
        rows = rows[: args.limit]
    print(f"[{backend}] 待 OCR：{len(rows)} 张（该后端已做 {len(done)} 张，redo={redo}）")
    if not rows:
        return 0

    if redo:
        con.executemany("delete from ocr_text where backend=? and file_id=?",
                        [(backend, r[0]) for r in rows])
        con.commit()

    if backend == "paddle_vl":
        t_load = time.time()
        _vl_engine()
        print(f"  模型加载 {time.time()-t_load:.1f}s  "
              f"({_vl_state['device']}, {_vl_state['dtype']})", file=sys.stderr)

    ok = fail = 0
    t0 = time.time()
    for i, (fid, path, _kind) in enumerate(rows, 1):
        try:
            joined, n = run_ocr(path, backend)
            if joined is None:
                fail += 1
                continue
            con.execute(
                "insert into ocr_text(file_id, frame_t, text, n_boxes, created_at, backend) "
                "values (?,?,?,?,?,?)", (fid, None, joined, n, time.time(), backend))
            ok += 1
        except Exception as e:  # noqa: BLE001
            fail += 1
            print("  fail", Path(path).name, type(e).__name__, e, file=sys.stderr)
        if i % 50 == 0:
            con.commit()
            el = time.time() - t0
            print(f"  {i}/{len(rows)}  ok={ok} fail={fail}  {i/el:.2f}/s", file=sys.stderr)
    con.commit()
    el = time.time() - t0
    print(f"完成：[{backend}] ok={ok} fail={fail} 用时 {el:.0f}s  ({ok/max(el,1e-6):.2f} 张/秒)")
    return 0


# ---------------------------------------------------------------- 检索
def _code_variants(kw):
    """把编号转成容错正则。

    实测痛点（2026-12-11）：
      · `LA_C10_1` 夹在密集文字里被 OCR 切碎
      · `64PP0601` / `64PP0602` 末位数字丢失（库里只读到 `64PP060`）
      · `005.009.03.CUST.003` 的点被当噪点丢掉
      · O↔0、I↔1、S↔5、B↔8 等字形混淆

    策略：
      1) 保留字母/数字顺序；
      2) 分隔符（. _ - , 空格 / | :）允许出现 0 个或多个；
      3) 字形做等价类；
      4) 编号够长（≥6 个字母数字）时，**末尾允许缺 1~2 位**（OCR 截断很常见）。
    """
    s = str(kw or "").strip()
    if not s:
        return None
    conf = {
        "0": "[0OoQ]", "O": "[0OoQ]", "o": "[0OoQ]",
        "1": "[1lI|]", "I": "[1lI|]", "l": "[1lI|]",
        "5": "[5Ss]", "S": "[5Ss]",
        "8": "[8B]", "B": "[8B]",
        "2": "[2Zz]", "Z": "[2Zz]",
        "6": "[6Gb]", "G": "[6Gb]",
        "9": "[9gq]", "g": "[9gq]",
    }
    SEP = r"[\s._\-,/|:()]*"
    body = []
    for ch in s:
        if ch.isalnum():
            body.append(conf.get(ch, re.escape(ch)))
        else:
            body.append(SEP)
    pattern = "".join(body)

    alnum = [c for c in s if c.isalnum()]
    if len(alnum) >= 6 and s[-1].isalnum() and s[-2].isalnum():
        # 重拼：前半 + 可选末 1~2 位
        front = []
        for ch in s[:-2]:
            front.append(conf.get(ch, re.escape(ch)) if ch.isalnum() else SEP)
        tail = "(?:" + conf.get(alnum[-2], re.escape(alnum[-2])) + conf.get(
            alnum[-1], re.escape(alnum[-1])) + "|" + conf.get(
            alnum[-2], re.escape(alnum[-2])) + ")?"
        pattern = "".join(front) + tail
    return re.compile(pattern, re.I)


def ocr_find(args):
    con = sqlite3.connect(str(config.DB_PATH))
    ensure_schema(con)
    kw = args.find
    only = getattr(args, "backend", None)
    if only == "rapidocr_zoom":
        only = "rapidocr_zoom"
    cols = ("select o.file_id, o.text, f.path, f.taken_at, f.kind, o.frame_t, o.backend "
            "from ocr_text o join files f on f.id=o.file_id ")
    tail = " and o.backend=?" if only else ""
    bparams = (only,) if only else ()

    # 1) 精确子串（快路径，直接走 SQL）
    #    按 file_id 去重：同一张图在 rapidocr / rapidocr_zoom 两个后端各有一条记录，
    #    不去重会出现"同一张照片在结果里列两次"（用户实际踩到过）。
    exact_raw = con.execute(
        cols + "where f.deleted=0 and o.text like ?" + tail + " order by f.taken_at",
        (f"%{kw}%",) + bparams).fetchall()
    exact, seen_fid = [], set()
    for r in exact_raw:
        if r[0] in seen_fid:
            continue
        seen_fid.add(r[0])
        exact.append(r)
    scan_sql = cols + "where f.deleted=0" + tail + " order by f.taken_at"

    # 2) 容错匹配（默认开）：处理 OCR 切碎/丢点/字形混淆
    fuzzy = []
    if not args.strict:
        pat = _code_variants(kw)
        seen = set(seen_fid)
        if pat is not None:
            for r in con.execute(scan_sql, bparams).fetchall():
                if r[0] in seen:
                    continue
                if pat.search(r[1] or ""):
                    fuzzy.append(r)
                    seen.add(r[0])

    print(f"OCR 文本命中「{kw}」：精确 {len(exact)} 条"
          + (f"，容错匹配额外 {len(fuzzy)} 条" if fuzzy else "")
          + (f"（后端过滤：{only}）" if only else ""))

    pat_ctx = re.compile(args.context_any, re.I) if args.context_any else None
    shown = 0
    gallery_items = []

    def handle(r, tag):
        nonlocal shown
        fid, text, path, taken, kind, ft, be = r
        t = text or ""
        if pat_ctx and not pat_ctx.search(t):
            return
        m = _code_variants(kw).search(t) if tag else None
        idx = m.start() if m else t.upper().find(kw.upper())
        if idx < 0:
            idx = 0
        end = (m.end() if m else idx + len(kw))
        s = max(0, idx - 45)
        frag = t[s:end + 55]
        shown += 1
        print(f"  [{tag}/{be}] {taken or '-'}  {path}")
        print(f"        文字: …{frag}…")
        gallery_items.append({
            "path": path, "taken_at": taken, "kind": kind, "frame_t": ft,
            "note": f"[{tag}/{be}] …{t[max(0, idx - 30):end + 40]}…",
        })

    for r in exact:
        handle(r, "精确")
    for r in fuzzy:
        handle(r, "容错")

    print(f"（按上下文过滤后显示 {shown} 条）")

    if getattr(args, "html", False) and gallery_items:
        try:
            import naslens.gallery as gallery
            out = (config.INDEX_DIR.parent / "dsh-workspace5" / "out" / "photo-search"
                   / f"ocr_{re.sub(r'[^0-9A-Za-z_-]+', '_', kw)}.html")
            gallery.build(gallery_items, str(out), title=f"文字检索：{kw}（{len(gallery_items)} 项）")
            print(f"\n点击查看缩略图相册：{out}")
        except Exception as e:  # noqa: BLE001
            print(f"[警告] HTML 相册生成失败：{type(e).__name__}: {e}", file=sys.stderr)
    return 0


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--backend", default=None, choices=list(BACKENDS) + ["rapidocr_zoom"],
                    help=f"OCR 后端（默认 {OCR_BACKEND}）；两套结果分开存，互不覆盖")
    ap.add_argument("--redo", action="store_true",
                    help="重做：先删掉该后端已有的结果再写（不会动另一个后端的结果）")
    ap.add_argument("--find", default=None,
                    help="要搜的编号/文字。默认做容错匹配（忽略点/下划线差异、O↔0、I↔1 等混淆）")
    ap.add_argument("--strict", action="store_true",
                    help="只做精确子串匹配（调试用；默认会额外列出容错候选）")
    ap.add_argument("--context-any", default=None, help="额外的上下文正则，如 LA|Los Angeles")
    ap.add_argument("--html", action="store_true", help="额外输出可点击的缩略图相册")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prefix", default=None,
                    help="只处理路径以该前缀开头的文件，如 \\\\nas\\photos（分批跑用）")
    ap.add_argument("--all-backends", action="store_true",
                    help="--find 时同时检索所有后端（默认已经合并）")
    args = ap.parse_args()
    if args.index:
        if args.backend == "rapidocr_zoom":
            con = sqlite3.connect(str(config.DB_PATH))
            if args.redo:
                con.execute("delete from ocr_text where backend='rapidocr_zoom'")
                con.commit()
            return zoom_index(con, "rapidocr_zoom", limit=args.limit,
                              only_prefix=args.prefix)
        return ocr_index(args)
    if args.find:
        return ocr_find(args)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
