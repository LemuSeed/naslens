"""naslens 全局配置。

一切路径都从**环境变量或首次运行向导**读，不假设任何固定盘符。
默认值只用于演示，真实使用请设置 NASLENS_INDEX_DIR / NASLENS_ROOTS。
"""
import os
from pathlib import Path

# ---------- 索引目录（本机磁盘；绝不要放在 NAS / SMB 上）----------
# SQLite 在 SMB 上会损坏，向量索引跨网络会慢到不可用。
INDEX_DIR = Path(os.environ.get("NASLENS_INDEX_DIR", str(Path.home() / "naslens-index")))
DB_PATH = INDEX_DIR / "photo.db"
THUMB_DIR = INDEX_DIR / "thumbs"
MODEL_DIR = INDEX_DIR / "models"
LOG_DIR = INDEX_DIR / "logs"
HF_CACHE = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))

# 兼容旧的 PVS_* 环境变量（老用户不用改脚本）
if os.environ.get("NASLENS_INDEX_DIR") and not os.environ.get("NASLENS_INDEX_DIR"):
    INDEX_DIR = Path(os.environ["NASLENS_INDEX_DIR"])
    DB_PATH = INDEX_DIR / "photo.db"
    THUMB_DIR = INDEX_DIR / "thumbs"
    MODEL_DIR = INDEX_DIR / "models"
    LOG_DIR = INDEX_DIR / "logs"

# ---------- 扫描源 ----------
# 媒体库根目录，逗号分隔。例：NASLENS_ROOTS="\\nas\photos,D:\photos"
# 只读访问：本工具从不写入这些目录。
def _parse_roots(raw: str):
    out = []
    for part in str(raw or "").split(","):
        p = part.strip().strip('"')
        if not p:
            continue
        if len(p) == 2 and p[1] == ":":
            p += "\\"
        out.append(p)
    return out


_roots_env = os.environ.get("NASLENS_ROOTS") or os.environ.get("PVS_ROOTS") or ""
DEFAULT_ROOTS = _parse_roots(_roots_env)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff"}
RAW_EXTS = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".orf", ".rw2"}
VIDEO_EXTS = {".mov", ".mp4", ".m4v", ".avi", ".mkv", ".wmv", ".3gp", ".mts", ".m2ts"}

# 跳过目录
SKIP_DIRS = {"$RECYCLE.BIN", "System Volume Information", "@eaDir", ".thumbnails", ".Trash"}

# ---------- 人脸模型 ----------
FACE_MODEL = "buffalo_l"          # insightface: det_10g + w600k_r50
FACE_DET_SIZE = (640, 640)
FACE_MIN_SCORE = 0.55
FACE_MIN_PIXELS = 24

# ---------- 人脸质量闸门 ----------
# ArcFace 的可靠区间约 112x112 正脸。实测两类失败：
#   · 假脸：一碗粥的碗沿被当成脸（39x46px, det=0.569），能自我匹配到 0.897
#   · 小脸：合影里 25-33px 的脸，余弦 0.24~0.5，会被聚类串进同一个人
# 策略：小脸**仍然入库**（信息不丢），但标记 reliable=0，默认不参与身份判断。
FACE_RELIABLE_PIXELS = 64         # 原始图中人脸框短边 >= 此值才算"可靠脸"
FACE_RELIABLE_SCORE = 0.60        # det_score 下限（与像素条件同时满足）
FACE_REF_MIN_SCORE = 0.75         # 参考照选脸时，det_score 低于此值要警告用户
FACE_IDENTITY_RELIABLE_ONLY = True

# ---------- 图文检索（SigLIP2 优先，openclip 回退）----------
# ⚠️ 两个后端的向量**维度不同、空间不同，绝不能混算**：
#    embeddings.model 存模型标识，检索时只比对当前 CLIP_MODEL_TAG 的向量。
#    切后端后必须重算全部向量（naslens embed --redo、naslens video --redo）。
CLIP_BACKEND = os.environ.get("NASLENS_CLIP_BACKEND",
                              os.environ.get("PVS_CLIP_BACKEND", "siglip2"))

# SigLIP2 候选（按优先级；OOM/加载失败自动往下降级）
SIGLIP2_MODELS = [
    "google/siglip2-so400m-patch14-384",   # 1152 维，fp16 ~2.2GB，4090 实测 77 张/秒
    "google/siglip2-base-patch16-384",     # 768 维（降级用）
]

CLIP_MODEL = "ViT-B-32"           # openclip 回退后端
CLIP_PRETRAINED = "laion2b_s34b_b79k"

# SigLIP2 的相似度 = sigmoid(logit_scale * cos + logit_bias)，**不是 cos 本身**。
# 但 sigmoid 单调，**排序用 cos 就够**；不要把 sigmoid 值当"相似度百分比"展示。
SIGLIP2_SIM_FROM_COS = True


def clip_backend() -> str:
    b = str(os.environ.get("NASLENS_CLIP_BACKEND",
                           os.environ.get("PVS_CLIP_BACKEND", CLIP_BACKEND))).strip().lower()
    return b if b in ("siglip2", "openclip") else "openclip"


def clip_model_id() -> str:
    """当前后端主模型 id（可用 NASLENS_CLIP_MODEL_ID 覆盖，用于降级型号）。"""
    if clip_backend() == "siglip2":
        return (os.environ.get("NASLENS_CLIP_MODEL_ID")
                or os.environ.get("PVS_CLIP_MODEL_ID")
                or SIGLIP2_MODELS[0])
    return f"{CLIP_MODEL}/{CLIP_PRETRAINED}"


# 写入 embeddings.model 的标识
CLIP_MODEL_TAG = clip_model_id()

IMAGE_LONG_EDGE = 1024            # 送 CLIP 的图像长边（openclip 用；SigLIP2 由 processor 自己 resize）

# 人脸检测必须用比 CLIP 更高的分辨率：
# 实测 3088px 的清晰大脸缩到 1024 检测，bbox 会落到背景的棕榈树上（还判为"可靠脸"）。
FACE_DET_LONG_EDGE = 0            # 0 = 用原图尺寸（最准）
FACE_DET_MIN_LONG_EDGE = 1600     # 低于此长边的小图放大到 1600，避免漏检

# ---------- 人脸聚类 ----------
FACE_SAME_PERSON = 0.70           # 查询时"是不是同一个人"的硬阈值
FACE_CLUSTER_LINK = 0.45          # 聚类时允许连接的相似度
FACE_CLUSTER_MIN_SIZE = 2
FACE_CLUSTER_STRICT = 0.55
FACE_CLUSTER_EPS = 0.30

# ---------- 视频 ----------
VIDEO_SCENE_THRESHOLD = 0.30
VIDEO_MAX_FRAMES = 400
VIDEO_FRAME_LONG_EDGE = 1280
AUDIO_SAMPLE_RATE = 16000
WHISPER_MODEL = os.environ.get("NASLENS_WHISPER_MODEL", "small")

# ---------- OCR ----------
# rapidocr（默认，快）| rapidocr_zoom（标签区域放大重读，补全率 +63%，慢 7 倍）
OCR_BACKEND = os.environ.get("NASLENS_OCR_BACKEND", "rapidocr")
OCR_MAX_EDGE = 2000
OCR_ZOOM_MAX_EDGE = 1400
OCR_ZOOM_FACTOR = 4

BATCH_SIZE = 16
