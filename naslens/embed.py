"""语义向量：ArcFace 人脸 + CLIP 图像向量。

对外接口（scanner/meta 之外的 video.py、search.py 等会直接 import，**不要改签名**）:

    get_models()             -> (face_app, clip_model, preprocess, tokenizer, device)
    embed_image(path)        -> {'clip': np.float32[512] 已 L2, 'faces': [{'bbox':[x1,y1,x2,y2],
                                 'det_score': float, 'emb': np.float32[512]}, ...]}
    embed_faces_only(path)   -> list
    clip_text_embedding(texts: list[str]) -> np.ndarray [N,512] 已 L2

补充（video.py 可选使用）:
    embed_array(img_bgr, frame_t=None) -> dict      # 直接吃 BGR ndarray（视频解码出来的帧）
    encode_clip_images(imgs_bgr) -> np.ndarray      # 批量 CLIP 图像向量
    find_faces(img_bgr) -> list
    reload_models(force_cpu=False)                  # 运行时整体降级到 CPU

命令行:
    python -m naslens.cli embed [--root <dir>] [--limit N] [--kind image|video] [--redo]
                    [--cpu] [--progress-every 50]

显存策略（4090 被 ComfyUI 常驻占用约 16GB，只剩 ~7GB）:
    * 环境变量 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    * torch 侧 float16/float32 自适应，OOM 时清缓存重试 -> 再失败整体切 CPU
    * onnxruntime 先试 CUDAExecutionProvider，provider 加载失败或推理 OOM 时整体降级 CPU
    * 初始化后检测 onnx 各 session 实际用的是哪个 provider，真回落到 CPU 时打印警告。

CUDA 依赖（重要）:
    本机 onnxruntime-gpu 1.32 是 CUDA 13 编译的，而 torch 是 cu128；
    系统没有 CUDA 13 运行时，**依赖 ComfyUI 的 torch/lib 提供 cublasLt64_13.dll /
    cudart64_13.dll**（见 CUDA_DLL_DIRS，只读引用，不复制不改 ComfyUI）。
    该目录缺失时自动降级 CPU，功能不受影响、只是慢。
"""
from __future__ import annotations

import os

# ---- 必须在 import torch / onnxruntime 之前设置 ----
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")
# insightface 默认用 ~/.insightface，这里强制落到本机索引目录（models/）
os.environ.setdefault(
    "INSIGHTFACE_HOME",
    os.path.join(
        os.environ.get("NASLENS_INDEX_DIR") or os.environ.get("NASLENS_INDEX_DIR")
        or str(Path.home() / "naslens-index"),
        "models",
    ),
)

import argparse
import gc
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import naslens.config as config  # noqa: E402
import naslens.db as dbmod  # noqa: E402

try:  # Windows 控制台中文
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

# 模型标识：写入 embeddings.model。**检索时只比对这个值对应的向量**，防新旧混算。
CLIP_ID = config.CLIP_MODEL_TAG
CLIP_BACKEND = config.clip_backend()
FACE_EMB_DIM = 512
# 维度按后端：openclip ViT-B-32 = 512；SigLIP2 so400m = 1152，base = 768。
# 实际维度以模型加载后的 config 为准（_STATE["clip_dim"]），这里只是默认占位。
CLIP_EMB_DIM = 512 if CLIP_BACKEND == "openclip" else int(
    {"google/siglip2-so400m-patch14-384": 1152, "google/siglip2-base-patch16-384": 768}.get(
        config.clip_model_id(), 1152))
CLIP_BATCH_SIZE = 8          # 任务要求：批处理要小（8），每批 empty_cache
# 额外的 CUDA DLL 搜索目录（环境变量 NASLENS_CUDA_DLL_DIRS，os.pathsep 分隔）。
# 背景：onnxruntime-gpu 若与 torch 的 CUDA 大版本不一致（例如 ORT 用 CUDA 13、torch 用 cu128），
# 系统里可能只有某处带 cublasLt64_13.dll / cudart64_13.dll。把那个目录填进来即可（只读引用）。
# 留空则只用系统默认 DLL 搜索路径，找不到时 onnxruntime 会自动回落 CPU。
CUDA_DLL_DIRS = os.environ.get("NASLENS_CUDA_DLL_DIRS",
                               os.environ.get("PVS_CUDA_DLL_DIRS", ""))
CLIP_MAX_BATCH = 32          # 批量预处理时的上限
CLIP_PIXEL_CACHE = 256       # LRU 像素缓存条数
FACE_PROVIDERS_PREF = ["CUDAExecutionProvider"]
# onnxruntime CUDA provider 需要多少显存才尝试（ComfyUI 常驻时只剩 ~7GB，留余量）
ORT_MIN_FREE_BYTES = int(1.2 * 1024 ** 3)


def _log(msg: str) -> None:
    print(f"[embed] {msg}", file=sys.stderr, flush=True)


class _OrtLogQuiet:
    """屏蔽 onnxruntime 在 provider 加载失败时的海量 stderr。"""

    def __init__(self):
        self.old = None

    def __enter__(self):
        try:
            import onnxruntime as ort

            if hasattr(ort, "set_default_logger_severity"):
                ort.set_default_logger_severity(3)
        except Exception:
            pass
        return self

    def __exit__(self, *exc):
        return False


class _QuietStderr:
    """onnxruntime / open_clip 初始化时的 C 层 stderr 噪音临时静音。"""

    def __init__(self, mute=True):
        self.mute = mute
        self.saved = None

    def __enter__(self):
        if not self.mute:
            return self
        try:
            self.saved = os.dup(2)
            devnull = os.open(os.devnull, os.O_WRONLY)
            sys.stderr.flush()
            os.dup2(devnull, 2)
            os.close(devnull)
        except Exception:
            self.saved = None
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            try:
                sys.stderr.flush()
                os.dup2(self.saved, 2)
                os.close(self.saved)
            except Exception:
                pass
        return False


# --------------------------------------------------------------------------- #
# 设备探测
# --------------------------------------------------------------------------- #
def _torch_device():
    import torch

    if not torch.cuda.is_available():
        return torch.device("cpu"), "cpu"
    try:
        free, total = torch.cuda.mem_get_info(0)
        name = torch.cuda.get_device_name(0)
    except Exception:
        return torch.device("cpu"), "cpu"
    if free < 400 * 1024 ** 2:
        _log(f"GPU 空闲显存只有 {free / 1024 ** 3:.2f}GB，改走 CPU")
        return torch.device("cpu"), "cpu"
    _log(f"torch 使用 CUDA: {name}，空闲显存 {free / 1024 ** 3:.2f}/{total / 1024 ** 3:.2f}GB")
    return torch.device("cuda"), "cuda"


def _ismb(path, fsizes) -> bool:
    """onnx 模型文件是否 >= 1.5MB（1.5MB 以下 onnxruntime 只加载 CPU provider）。"""
    return fsizes.get(path, 0) >= 1.5 * 1024 * 1024


class _ORTStat:
    """统计 onnxruntime 各 provider 实际落在哪。"""

    def __init__(self):
        self.session_totals = []

    def report(self):
        return "; ".join(self.session_totals) if self.session_totals else "n/a"


_ORT_STAT = _ORTStat()


def _install_ort_hook():
    try:
        import onnxruntime as ort
    except Exception:
        return
    if getattr(ort.InferenceSession, "_pvs_hooked", False):
        return
    orig_init = ort.InferenceSession.__init__

    def init(self, path_or_bytes, sess_options=None, providers=None, provider_options=None, **kw):
        orig_init(self, path_or_bytes, sess_options, providers, provider_options, **kw)
        try:
            sess_providers = list(self.get_providers())
            _ORT_STAT.session_totals.append(f"{Path(str(path_or_bytes)).name}={sess_providers[0] if sess_providers else '?'}")
        except Exception:
            pass

    ort.InferenceSession.__init__ = init
    ort.InferenceSession._pvs_hooked = True


# --------------------------------------------------------------------------- #
# 模型加载（懒加载）
# --------------------------------------------------------------------------- #
_STATE = {
    "face_app": None,
    "clip_model": None,
    "clip_preprocess": None,
    "clip_tokenizer": None,
    "clip_device": None,       # torch.device
    "clip_dtype": None,
    "clip_processor": None,    # SigLIP2 的 transformers AutoProcessor（openclip 后端为 None）
    "clip_dim": int(CLIP_EMB_DIM),
    "clip_backend": CLIP_BACKEND,
    "clip_id": CLIP_ID,
    "device_name": "unloaded",
    "faces_on_gpu": False,
    "lock": None,
}

try:
    import threading

    _STATE["lock"] = threading.RLock()
except Exception:  # pragma: no cover
    pass


class _PilTransform:
    """把 PIL 图像按 open_clip 预处理（不拉伸，保持长宽比）。"""

    def __init__(self, preprocess):
        self.preprocess = preprocess

    def __call__(self, img_pil):
        return self.preprocess(img_pil)


class _ArrayTransform:
    """把 BGR ndarray 转 CLIP 输入张量（resize 长边 224 + 中心裁剪）。"""

    MEAN = np.array((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
    STD = np.array((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)
    SIZE = 224

    def _to_f32(self, img):
        if img.dtype == np.uint8:
            return img.astype(np.float32) / 255.0
        return img.astype(np.float32, copy=False)

    def __call__(self, img_bgr):
        x = resize_longest_center_crop(img_bgr, self.SIZE)
        x = x[:, :, ::-1]                                    # BGR -> RGB
        x = (self._to_f32(x) - self.MEAN) / self.STD
        return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)  # CHW


def resize_longest_center_crop(img_bgr, size: int) -> np.ndarray:
    """与 open_clip Resize+CenterCrop 等价：短边缩到 size 再居中裁 size×size。"""
    h, w = img_bgr.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("空图像")
    if h <= w:
        new_h, new_w = size, int(round(w * size / h))
    else:
        new_h, new_w = int(round(h * size / w)), size
    interp = cv2.INTER_AREA if new_h < h or new_w < w else cv2.INTER_LINEAR
    r = cv2.resize(img_bgr, (new_w, new_h), interpolation=interp)
    top = max(0, (new_h - size) // 2)
    left = max(0, (new_w - size) // 2)
    return r[top:top + size, left:left + size]


def _prepare_cuda_dlls() -> bool:
    """onnxruntime-gpu(CUDA 13) 需要的 DLL 不在系统 PATH 时，从 CUDA_DLL_DIRS 补搜索路径。

    只调用 os.add_dll_directory（不复制文件、不改注册表）；
    torch 若已加载同名 lib 会导致 CUDA provider 加载失败 -> 整体走 CPU，安全。
    返回：是否找到 cublasLt64_13.dll / cudart64_13.dll。
    """
    if os.name != "nt":
        return True
    dirs = [d for d in str(CUDA_DLL_DIRS).split(os.pathsep) if d and os.path.isdir(d)]
    found = False
    for d in dirs:
        try:
            if os.path.exists(os.path.join(d, "cudart64_13.dll")):
                os.add_dll_directory(d)
                os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + d
                found = True
        except Exception as e:  # noqa: BLE001
            _log(f"add_dll_directory 失败 {d}: {e}")
    return found


def _torch_face_apps():
    import torch

    apps = []
    if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available():
        apps.append(torch.backends.cudnn)
    apps.append(torch.backends.mkldnn)
    return apps


def _load_face_app(force_cpu: bool = False):
    from insightface.app import FaceAnalysis

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ort = None
    ord_providers = ["CPUExecutionProvider"]
    gpu_ok = False
    fsizes = {}
    with _QuietStderr(mute=True), _OrtLogQuiet():
        if not force_cpu:
            import onnxruntime as ort  # noqa: F811

            avail = ort.get_available_providers()
            if "CUDAExecutionProvider" in avail:
                try:
                    import torch

                    free = torch.cuda.mem_get_info(0)[0] if torch.cuda.is_available() else 0
                except Exception:
                    free = 0
                if free < ORT_MIN_FREE_BYTES:
                    _log(f"空闲显存 {free / 1024 ** 3:.2f}GB < {ORT_MIN_FREE_BYTES / 1024 ** 3:.1f}GB，人脸模型直接走 CPU")
                elif not _prepare_cuda_dlls():
                    _log("未找到 CUDA 13 运行库（cudart64_13.dll/cublasLt64_13.dll），onnxruntime CUDA provider 不可用，人脸走 CPU")
                else:
                    # 先 dry-run 加载模型，确认所有 onnx 是否都能上 CUDA
                    try:
                        dry = FaceAnalysis(name=config.FACE_MODEL, root=str(config.MODEL_DIR),
                                           providers=["CPUExecutionProvider"], allowed_modules=["detection"])
                        dry.prepare(ctx_id=-1, det_size=config.FACE_DET_SIZE)
                        for m in dry.models.values():
                            p = getattr(m, "model_file", None)
                            if p:
                                fsizes[str(Path(p).resolve())] = os.path.getsize(p) if os.path.exists(p) else 0
                        del dry
                    except Exception as e:  # noqa: BLE001
                        _log(f"人脸模型 dry-run 失败({e})，继续尝试 CUDA")
                    provs = []
                    for k in ("CUDAExecutionProvider", "CPUExecutionProvider"):
                        if k in avail:
                            provs.append(k)
                    if len(provs) > 1 and any(v < 1.5 * 1024 * 1024 for v in fsizes.values() if v):
                        _log("部分 onnx 模型 < 1.5MB，onnxruntime 只能 CPU 加载，人脸整体走 CPU")
                    else:
                        ord_providers = provs
                        gpu_ok = True
        _install_ort_hook()
        face_app = FaceAnalysis(name=config.FACE_MODEL, root=str(config.MODEL_DIR), providers=ord_providers)
        ctx_id = 0 if gpu_ok else -1
        face_app.prepare(ctx_id=ctx_id, det_size=config.FACE_DET_SIZE)
    faces_on_gpu = _detect_faces_on_gpu(face_app)
    if gpu_ok and not faces_on_gpu:
        _log("警告：onnxruntime 未真正使用 CUDA（provider 已回落到 CPU），人脸将在 CPU 上推理，速度会慢很多")
    else:
        _log(f"人脸模型就绪 providers={ord_providers} ctx_id={ctx_id}")
    if _ORT_STAT.session_totals:
        _log("onnx session providers: " + _ORT_STAT.report())
    _STATE["faces_on_gpu"] = faces_on_gpu
    return face_app


def _detect_faces_on_gpu(face_app) -> bool:
    for m in getattr(face_app, "models", {}).values():
        sess = getattr(m, "session", None)
        if sess is None:
            continue
        try:
            provs = sess.get_providers()
            if provs and provs[0] == "CUDAExecutionProvider":
                return True
        except Exception:
            continue
    return False


def _torch_device():
    """返回 (torch.device, 名称)。CUDA 可用就用 GPU。"""
    import torch

    if torch.cuda.is_available():
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            name = "cuda"
        return torch.device("cuda"), name
    return torch.device("cpu"), "cpu"


class _Siglip2ImageProcessor:
    """SigLIP2 图像预处理（transformers AutoProcessor），吃 PIL 或 BGR ndarray。

    与 open_clip 的 preprocess 接口保持一致：**返回 ndarray**，由 encode 侧转张量。
    图像统一由 processor 自己 resize/crop 到 384（两张候选模型都是 384）。
    """

    def __init__(self, image_processor):
        self.ip = image_processor
        self.size = getattr(image_processor, "size", None)

    def __call__(self, img):
        import numpy as np
        from PIL import Image

        if isinstance(img, np.ndarray):
            arr = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 and img.shape[2] == 3 else img
            pil = Image.fromarray(arr.astype(np.uint8, copy=False))
        else:
            pil = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
        out = self.ip(images=[pil], return_tensors="pt")["pixel_values"]
        return np.asarray(out[0], dtype=np.float32)


def _ensure_fixed_pos_embed(model, dtype=None) -> None:
    """把 vision position_embedding 登记为模型的**参数**，并跟模型保持同 dtype / 同设备。

    背景（2026-12-11 实测坑）：transformers 4.57.3 里 SiglipVisionEmbeddings.position_embedding
    是普通 nn.Embedding，而它的 weight **不是 nn.Parameter**（是裸 Tensor）。于是：
      * model.half() 只改 Parameters -> position_embedding 仍是 float32；
      * model.to(device) 只搬 Parameters/Buffers -> 它仍留在 CPU。
    两者都会炸：fp16 + fp32 相加报 "size of tensor a (256) must match the size of tensor b (729)"，
    或 LayerNorm 报 "expected scalar type Float but found Half"。
    → 先 to(device) 再 half()，最后用本函数把它补成 Parameter 并对齐 dtype/device。
    """
    import torch

    if dtype is None:
        dtype = next(model.parameters()).dtype
    dev = next(model.parameters()).device
    fixed = 0
    for mod in model.modules():
        emb = getattr(mod, "position_embedding", None)
        if not isinstance(emb, torch.nn.Embedding):
            continue
        w = emb.weight
        if not isinstance(w, torch.nn.Parameter):
            emb.register_parameter("weight", torch.nn.Parameter(
                w.detach().to(device=dev, dtype=dtype).clone(), requires_grad=False))
            fixed += 1
        else:
            emb.weight.data = emb.weight.data.to(device=dev, dtype=dtype)
    if fixed:
        _log(f"修正 {fixed} 处 position_embedding（不是 Parameter，half()/to() 会漏掉）")


def _wrap_siglip2(proc):
    """SigLIP2 的 (preprocess, tokenizer)。与 open_clip 同接口，get_models 再包 _HybridTransform。

    preprocess 只接受单张（PIL.Image | BGR ndarray），返回 CHW float32 ndarray；
    tokenizer 接受 list[str] -> {'input_ids':..., 'attention_mask':...}。
    """
    preprocess = _Siglip2ImageProcessor(proc.image_processor)

    def tokenizer(texts):
        """SigLIP 文本塔必须 padding='max_length'（truncation=True），否则结果不一致。"""
        return proc(text=list(texts), padding="max_length", truncation=True, return_tensors="pt")

    return preprocess, tokenizer


def _load_siglip2(force_cpu: bool = False, model_id: str = None):
    """用 transformers 加载 SigLIP2（so400m 优先，OOM/失败自动降级 base）。"""
    import torch
    from transformers import AutoModel, AutoProcessor

    device, dev_name = _torch_device()
    if force_cpu:
        device, dev_name = torch.device("cpu"), "cpu(forced)"
    cands = [model_id] if model_id else [config.clip_model_id()] + [
        m for m in config.SIGLIP2_MODELS if m != config.clip_model_id()]
    last_err = None
    for mid in cands:
        for use_fp16 in ([True, False] if device.type == "cuda" else [False]):
            try:
                with _QuietStderr(mute=True):
                    proc = AutoProcessor.from_pretrained(mid)
                    model = AutoModel.from_pretrained(mid)
                model = model.eval()
                for p in model.parameters():
                    p.requires_grad_(False)
                dtype = torch.float32
                if use_fp16:
                    model = model.to(device).half()   # 先搬设备再转 fp16
                    dtype = torch.float16
                else:
                    model = model.to(device)
                _ensure_fixed_pos_embed(model, dtype=dtype)
                with torch.inference_mode():   # 预热：确认维度 & 抓 OOM
                    w = proc(text=["warmup"], padding="max_length", truncation=True,
                             return_tensors="pt")
                    f = model.get_text_features(**{k: v.to(device) for k, v in w.items()})
                dim = int(f.shape[-1])
                _STATE.update(
                    clip_model=model, clip_processor=proc, clip_backend="siglip2",
                    clip_id=mid, clip_dim=dim, clip_device=device, clip_dtype=dtype,
                    clip_logit_scale=float(model.logit_scale.item()),
                    clip_logit_bias=float(model.logit_bias.item()),
                    device_name=dev_name,
                )
                preprocess, tokenizer = _wrap_siglip2(proc)
                _STATE.update(clip_preprocess=preprocess, clip_tokenizer=tokenizer)
                _log(f"CLIP 就绪 {mid} backend=siglip2 dim={dim} device={dev_name} "
                     f"dtype={str(dtype).replace('torch.', '')} "
                     f"logit_scale={model.logit_scale.item():.4f} logit_bias={model.logit_bias.item():.4f}")
                return model, preprocess, tokenizer, device
            except Exception as e:  # noqa: BLE001
                last_err = e
                _empty_cache()
                if _is_oom(e) and use_fp16:
                    _log(f"{mid} fp16 显存不足，改 fp32 重试（{e}）")
                    continue
                if _is_oom(e):
                    _log(f"{mid} 加载显存不足（{e}），降级下一个型号")
                    break
                _log(f"{mid} 加载失败（{type(e).__name__}: {e}），降级下一个型号")
                break
    raise RuntimeError(f"SigLIP2 全部候选加载失败：{last_err}")


def _load_clip(force_cpu: bool = False):
    import torch

    if config.clip_backend() == "siglip2":
        return _load_siglip2(force_cpu=force_cpu)

    import open_clip

    device, dev_name = _torch_device()
    if force_cpu:
        device, dev_name = torch.device("cpu"), "cpu(forced)"
    with _QuietStderr(mute=True):
        model, _, preprocess = open_clip.create_model_and_transforms(
            config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED, cache_dir=str(config.HF_CACHE)
        )
        tokenizer = open_clip.get_tokenizer(config.CLIP_MODEL)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        try:
            model = model.half()
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            _log(f"CLIP 转 float16 失败({e})，改用 float32")
            model = model.float()
            dtype = torch.float32
    dim = int(getattr(model.visual, "output_dim", CLIP_EMB_DIM))
    _STATE.update(
        clip_model=model,
        clip_preprocess=preprocess,
        clip_tokenizer=tokenizer,
        clip_backend="openclip",
        clip_id=f"{config.CLIP_MODEL}/{config.CLIP_PRETRAINED}",
        clip_dim=dim,
        clip_device=device,
        clip_dtype=dtype,
        device_name=dev_name,
    )
    _log(f"CLIP 就绪 {_STATE['clip_id']} backend=openclip dim={dim} device={dev_name} dtype={dtype}")
    return model, preprocess, tokenizer, device


def get_models():
    """懒加载。返回 (face_app, clip_model, preprocess, tokenizer, device)。

    preprocess 接受 (PIL.Image | BGR ndarray)，返回 CLIP 输入张量 ndarray。
    """
    lock = _STATE["lock"]
    ctx = lock if lock is not None else _NullLock()
    with ctx:
        if _STATE["face_app"] is None:
            _STATE["face_app"] = _load_face_app(force_cpu=False)
        if _STATE["clip_model"] is None:
            try:
                _load_clip(force_cpu=False)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    _log(f"CLIP 加载显存不足({e})，整体降级 CPU")
                    _empty_cache()
                    _load_clip(force_cpu=True)
                    _STATE["faces_on_gpu"] = False
                else:
                    raise
        preprocess = _STATE["clip_preprocess"]
        if not isinstance(preprocess, _HybridTransform):
            # open_clip 的 preprocess 只吃 PIL；SigLIP2 的只吃单张。统一包一层，
            # 让下游既能传 PIL 也能传 BGR ndarray。
            preprocess = _HybridTransform(preprocess)
        return (
            _STATE["face_app"],
            _STATE["clip_model"],
            preprocess,
            _STATE["clip_tokenizer"],
            _STATE["clip_device"],
        )


class _NullLock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _HybridTransform:
    """preprocess 兼容 PIL 与 ndarray，返回值确定是 ndarray。

    · PIL 输入：直接用底层 preprocess（open_clip 的 torchvision 变换 / SigLIP2 的 image_processor）。
    · ndarray 输入：open_clip 用 _ArrayTransform（Resize 224 + CenterCrop，与 open_clip 等价）；
      SigLIP2 **必须**走它自己的 processor（384），否则 _ArrayTransform 会把图裁成 224，
      送进 384 的 ViT 直接报 "size of tensor a (256) must match the size of tensor b (729)"。
    """

    def __init__(self, pil_preprocess):
        self.pil = pil_preprocess
        self.arr = _ArrayTransform()

    def __call__(self, img):
        if isinstance(img, np.ndarray):
            if isinstance(self.pil, _Siglip2ImageProcessor):
                return self.pil(img)
            return self.arr(img)
        return np.asarray(self.pil(img), dtype=np.float32)


def _empty_cache():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def reload_models(force_cpu: bool = False) -> None:
    """运行时切换后端（force_cpu=True 时整体降到 CPU）。"""
    lock = _STATE["lock"]
    ctx = lock if lock is not None else _NullLock()
    with ctx:
        _drop_models()
        _STATE["face_app"] = _load_face_app(force_cpu=force_cpu)
        try:
            _load_clip(force_cpu=force_cpu)
        except RuntimeError as e:
            if not force_cpu and _is_oom(e):
                _log(f"CLIP 加载显存不足({e})，CLIP 降级 CPU")
                _empty_cache()
                _load_clip(force_cpu=True)
            else:
                raise


def _drop_models():
    _STATE["face_app"] = None
    _STATE["clip_model"] = None
    _STATE["clip_preprocess"] = None
    _STATE["clip_tokenizer"] = None
    gc.collect()
    _empty_cache()


def active_device() -> str:
    """'cuda' / 'cpu'：人脸与 CLIP 实际在用哪个。"""
    faces_gpu = bool(_STATE.get("faces_on_gpu"))
    clip_dev = _STATE.get("clip_device")
    clip_gpu = clip_dev is not None and getattr(clip_dev, "type", "cpu") == "cuda"
    if faces_gpu and clip_gpu:
        return "cuda"
    if not faces_gpu and not clip_gpu:
        return "cpu"
    return f"mixed(faces={'cuda' if faces_gpu else 'cpu'},clip={'cuda' if clip_gpu else 'cpu'})"


# --------------------------------------------------------------------------- #
# 图像读取
# --------------------------------------------------------------------------- #
def load_image(path, long_edge: int = 0) -> np.ndarray:
    """读图 -> BGR uint8。long_edge>0 时长边缩到该值。HEIC/TIFF 走 Pillow。"""
    p = str(path)
    ext = os.path.splitext(p)[1].lower()
    img = None
    if ext in {".heic", ".heif", ".tif", ".tiff", ".webp"} or ext in getattr(config, "RAW_EXTS", set()):
        try:
            import pillow_heif

            pillow_heif.register_heif_opener()
        except Exception:
            pass
        try:
            from PIL import Image, ImageOps

            with Image.open(p) as im:
                im.draft("RGB", (long_edge or 2048, long_edge or 2048))
                im = ImageOps.exif_transpose(im)
                if im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
                rgb = np.asarray(im)
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        except Exception:
            img = None
    if img is None:
        data = np.fromfile(p, dtype=np.uint8)  # 兼容中文/空格路径
        if data.size == 0:
            raise IOError(f"读不到文件: {p}")
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            # 兜底再试 Pillow
            from PIL import Image, ImageOps

            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                img = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    if long_edge and img is not None:
        img = resize_long_edge(img, long_edge)
    return img


def resize_long_edge(img: np.ndarray, long_edge: int) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= long_edge:
        return img
    s = long_edge / m
    return cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- #
# 人脸
# --------------------------------------------------------------------------- #
def _is_oom(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return ("out of memory" in msg) or ("cuda error" in msg and "memory" in msg) or ("onnxruntime::cuda" in msg)


FACE_NMS_IOU = 0.45          # 同图重复检测（同一张脸两个框）去重阈值


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def nms_faces(faces: list, iou_thr: float = FACE_NMS_IOU) -> list:
    """按 det_score 贪心去重：同一张脸被重复检测时只留分最高的那个。

    这很重要 —— 同一个人同一时刻出现两个脸框，会在聚类时把一个人拆成两簇
    （用户最怕的"认错人"）。返回按 bbox 从左到右排序（便于人工核对）。
    """
    if len(faces) <= 1:
        return list(faces)
    kept = []
    for f in sorted(faces, key=lambda d: -d["det_score"]):
        if all(_iou(f["bbox"], k["bbox"]) <= iou_thr for k in kept):
            kept.append(f)
    kept.sort(key=lambda d: d["bbox"][0])
    return kept


def _faces_from_app(face_app, img_bgr) -> list:
    faces = face_app.get(img_bgr)
    out = []
    for f in faces or []:
        try:
            score = float(f.det_score)
        except Exception:
            continue
        bbox = [float(x) for x in np.asarray(f.bbox).reshape(-1)[:4]]
        side = min(bbox[2] - bbox[0], bbox[3] - bbox[1])
        emb = getattr(f, "normed_embedding", None)
        if emb is None:
            emb = getattr(f, "embedding", None)
        if score < config.FACE_MIN_SCORE or side < config.FACE_MIN_PIXELS or emb is None:
            continue
        e = np.asarray(emb, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(e))
        if n <= 0:
            continue
        # 质量闸门：小框/低置信的脸仍然入库（信息不丢），但标成"不可靠"，
        # 默认不参与身份判断与聚类 —— 见 config.FACE_RELIABLE_PIXELS 的注释。
        reliable = 1 if (
            side >= getattr(config, "FACE_RELIABLE_PIXELS", 64)
            and score >= getattr(config, "FACE_RELIABLE_SCORE", 0.60)
        ) else 0
        out.append(
            {
                "bbox": [round(v, 1) for v in bbox],
                "det_score": round(score, 4),
                "emb": (e / n).astype(np.float32),
                "px_short": int(round(side)),
                "reliable": reliable,
            }
        )
    return nms_faces(out)


def _face_detect_image(path):
    """读一张图，**专门给人脸检测用**的分辨率。

    与 CLIP 分开：CLIP 用 IMAGE_LONG_EDGE(1024) 足够，
    但人脸检测在 1024 下会把框画到背景上（实测棕榈树被当成脸），
    所以这里按 config.FACE_DET_LONG_EDGE 走原图尺寸（最准）。
    """
    det_edge = int(getattr(config, "FACE_DET_LONG_EDGE", 0) or 0)
    min_edge = int(getattr(config, "FACE_DET_MIN_LONG_EDGE", 0) or 0)
    im = load_image(path, long_edge=det_edge)
    if im is None:
        raise IOError(f"无法解码: {path}")
    # 太小的图先放大，否则小脸根本检不出
    if min_edge and max(im.shape[:2]) < min_edge:
        scale = min_edge / float(max(im.shape[:2]))
        im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return im


def find_faces(img_bgr) -> list:
    """对 BGR 图像做人脸检测+识别。OOM 自动降 CPU。"""
    face_app, *_ = get_models()
    try:
        return _faces_from_app(face_app, img_bgr)
    except Exception as e:  # noqa: BLE001
        if not _is_oom(e):
            raise
        _log(f"人脸推理显存不足({e})，降级 CPU 后重试")
        _empty_cache()
        reload_models(force_cpu=True)
        face_app = _STATE["face_app"]
        return _faces_from_app(face_app, img_bgr)


def embed_faces_only(path) -> list:
    """只做人脸：用高分辨率通道（见 _face_detect_image）。"""
    img = _face_detect_image(path)
    return find_faces(img)


# --------------------------------------------------------------------------- #
# CLIP 图像
# --------------------------------------------------------------------------- #
def encode_clip_images(imgs, batch_size: int = CLIP_BATCH_SIZE) -> np.ndarray:
    """BGR ndarray 或 PIL 列表 -> [N,512] float32 L2 归一化。"""
    if len(imgs) == 0:
        return np.zeros((0, CLIP_EMB_DIM), dtype=np.float32)
    import torch

    _face_app, model, preprocess, tokenizer, device = get_models()
    dtype = _STATE["clip_dtype"] or torch.float32
    dim = int(_STATE.get("clip_dim") or CLIP_EMB_DIM)
    out = []
    bs = max(1, min(int(batch_size), CLIP_MAX_BATCH))
    buf, buf_idx = [], []
    idx_all = 0
    is_siglip2 = _STATE.get("clip_backend") == "siglip2"

    def _flush(buf, buf_idx):
        nonlocal out
        if not buf:
            return
        arr = np.stack(buf)
        shp = arr.shape
        if shp[1] != 3 and shp[3] == 3:          # 若预处理给的是 HWC，转成 CHW
            arr = np.ascontiguousarray(arr.transpose(0, 3, 1, 2))
        assert arr.ndim == 4, f"预处理输出形状异常 {arr.shape}（期望 NCHW）"
        t = torch.from_numpy(arr).to(device)
        if device.type == "cuda" and dtype == torch.float16:
            t = t.half()
        with torch.inference_mode():
            if is_siglip2:
                f = model.get_image_features(pixel_values=t)
            else:
                f = model.encode_image(t)
        f = f.float()
        f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        out.append((buf_idx[:], f.cpu().numpy().astype(np.float32)))
        del t, f
        _empty_cache()
        buf.clear()
        buf_idx.clear()

    for i, im in enumerate(imgs):
        buf.append(np.asarray(preprocess(im), dtype=np.float32))
        buf_idx.append(idx_all)
        idx_all += 1
        if len(buf) >= bs:
            _flush(buf, buf_idx)
    _flush(buf, buf_idx)
    res = np.zeros((len(imgs), dim), dtype=np.float32)
    for idxs, v in out:
        for k, ix in enumerate(idxs):
            if ix < len(res):
                res[ix] = v[k]
    return res


def encode_clip_images_safe(imgs, batch_size: int = CLIP_BATCH_SIZE) -> np.ndarray:
    """同 encode_clip_images，但 OOM 时缩小 batch 重试，最后整体降 CPU。"""
    imgs = list(imgs)
    n = len(imgs)
    res = np.zeros((n, int(_STATE.get("clip_dim") or CLIP_EMB_DIM)), dtype=np.float32)
    todo = list(range(n))
    bs = batch_size
    while todo:
        pending_fail = False
        progress = False
        i = 0
        new_todo = []
        while i < len(todo):
            chunk = todo[i:i + bs]
            try:
                v = encode_clip_images([imgs[j] for j in chunk], batch_size=len(chunk))
                for k, j in enumerate(chunk):
                    res[j] = v[k]
                progress = True
            except Exception as e:  # noqa: BLE001
                if not _is_oom(e):
                    raise
                _empty_cache()
                if bs > 1:
                    bs = max(1, bs // 2)
                    _log(f"CLIP 显存不足，batch 降到 {bs} 重试")
                    new_todo.extend(todo[i:])
                    pending_fail = True
                    break
                _log("CLIP 单张也 OOM，降级 CPU")
                reload_models(force_cpu=True)
                new_todo.extend(todo[i:])
                pending_fail = True
                break
            i += len(chunk)
        if not progress and not pending_fail:
            break
        if not pending_fail:
            break
        todo = new_todo
        if len(todo) == len(imgs):
            bs = max(1, bs)
    return res


def _drop_ort_note():
    return None


def embed_array(img_bgr, frame_t=None, do_clip: bool = True, do_faces: bool = True) -> dict:
    """对已经解码的 BGR 帧计算 CLIP（可选人脸）。给 video.py 用。"""
    r = {"clip": None, "faces": []}
    if do_clip:
        r["clip"] = encode_clip_images_safe([img_bgr])[0]
    if do_faces:
        r["faces"] = find_faces(img_bgr)
        if frame_t is not None:
            for f in r["faces"]:
                f["frame_t"] = frame_t
    return r


def embed_paths_batch(paths, do_faces: bool = True) -> list:
    """多张图片批量：CLIP 一批算，人脸逐张（onnx 各模型固定输入）。"""
    imgs = []
    for p in paths:
        im = load_image(p, long_edge=config.IMAGE_LONG_EDGE)
        if im is None:
            raise IOError(f"无法解码: {p}")
        imgs.append(im)
    clips = encode_clip_images_safe(imgs) if imgs else np.zeros(
        (0, int(_STATE.get("clip_dim") or CLIP_EMB_DIM)), np.float32)
    out = []
    for i, im in enumerate(imgs):
        out.append({"clip": clips[i], "faces": find_faces(im) if do_faces else []})
    return out


def embed_image(path) -> dict:
    """单张图片 -> {'clip': float32[512] L2 归一, 'faces': [...]}

    CLIP 用 1024，人脸用高分辨率通道（两者分开读图，见 _face_detect_image）。
    """
    im = load_image(path, long_edge=config.IMAGE_LONG_EDGE)
    if im is None:
        raise IOError(f"无法解码: {path}")
    clip = encode_clip_images_safe([im])[0]
    faces = find_faces(_face_detect_image(path))
    return {"clip": clip, "faces": faces}


def clip_text_embedding(texts) -> np.ndarray:
    """文本 -> [N,D] float32 L2 归一化（与图像向量同一空间）。D 由后端决定。"""
    import torch

    if isinstance(texts, str):
        texts = [texts]
    texts = [str(t) for t in texts]
    dim = int(_STATE.get("clip_dim") or CLIP_EMB_DIM)
    if not texts:
        return np.zeros((0, dim), np.float32)
    _, model, _, tokenizer, device = get_models()
    is_siglip2 = _STATE.get("clip_backend") == "siglip2"
    tk = tokenizer(texts)          # siglip2: padding='max_length'（见 _wrap_siglip2）
    with torch.inference_mode():
        out = []
        bs = CLIP_BATCH_SIZE
        n = len(texts)
        for i in range(0, n, bs):
            part = tk if i == 0 else tokenizer(texts[i:i + bs])
            part = {k: v.to(device) for k, v in part.items()} if hasattr(part, "items") else part.to(device)
            f = model.get_text_features(**part) if is_siglip2 else model.encode_text(part)
            f = f.float()
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            out.append(f.cpu().numpy().astype(np.float32))
            del part, f
            _empty_cache()
    return np.concatenate(out, axis=0) if out else np.zeros((0, dim), np.float32)


# --------------------------------------------------------------------------- #
# 存库
# --------------------------------------------------------------------------- #
def _emb_bytes(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).reshape(-1).tobytes()


def _init_db() -> None:
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    con = dbmod.init()
    con.close()


def select_pending(con, kind="image", limit=None, redo=False, roots=None):
    if redo:
        base = "kind=? AND deleted=0"
    else:
        # 注意：副本/重复路径也会继承 status='done'，但只有 sha1 的"主人"那份存向量。
        # 必须按 sha1 归并：只要同一 sha1 的任一未删除记录已经有**当前模型**的向量，就不再重算；
        # 否则像 X:\2022\03\IMG_4503 (1).JPG 这类副本会被当成待处理、把向量算第二份。
        # 切后端（CLIP_ID 变了）后，旧模型的向量一律不算数 -> 全部待重算。
        base = (
            "kind=? AND deleted=0 "
            "AND (status IN ('new','error') OR indexed_at IS NULL "
            "     OR NOT EXISTS (SELECT 1 FROM files f2 JOIN embeddings e2 ON e2.file_id=f2.id "
            "                    WHERE f2.deleted=0 AND e2.model = ? "
            "                      AND COALESCE(f2.sha1, '~' || f2.id) = COALESCE(files.sha1, '~' || files.id)))"
        )
    sql = "SELECT * FROM files WHERE " + base
    args = [kind] if redo else [kind, CLIP_ID]
    if roots:
        sql += " AND (" + " OR ".join("path LIKE ?" for _ in roots) + ")"
        args.extend([r.rstrip("\\/") + "%" for r in roots])
    sql += " ORDER BY id"
    if limit and int(limit) > 0:
        sql += f" LIMIT {int(limit)}"
    return con.execute(sql, args).fetchall()


def store_embedding(con, file_id: int, kind: str, emb: np.ndarray, frame_t=None) -> None:
    con.execute(
        "INSERT INTO embeddings(file_id, kind, frame_t, model, emb) VALUES (?,?,?,?,?)",
        (int(file_id), kind, frame_t, CLIP_ID, _emb_bytes(emb)),
    )


def purge_other_models(con, kinds=("image", "video"), commit=True) -> dict:
    """删除**其它模型**的向量，保证库里只有当前模型一份（防新旧混算 / 维度不一致）。

    只删 embeddings，不动 faces（ArcFace 与人脸无关）。
    默认 kinds 全删；只想清某一类就传 kinds=("image",)。
    """
    q = ",".join("?" for _ in kinds)
    n = con.execute(f"SELECT count(*) FROM embeddings WHERE kind IN ({q}) AND "
                    f"(model IS NULL OR model <> ?)", (*kinds, CLIP_ID)).fetchone()[0]
    con.execute(f"DELETE FROM embeddings WHERE kind IN ({q}) AND (model IS NULL OR model <> ?)",
                (*kinds, CLIP_ID))
    if commit:
        con.commit()
    return {"deleted": n, "keep_model": CLIP_ID}


def embedding_model_counts(con) -> list:
    """[(model, kind, n)] —— 用于切后端后核对库里还有没有旧向量。"""
    return [tuple(r) for r in con.execute(
        "SELECT COALESCE(model,'<null>'), kind, count(*) FROM embeddings GROUP BY 1,2 ORDER BY 1,2")]


def store_faces(con, file_id: int, faces: list, frame_t=None) -> int:
    import json

    n = 0
    for f in faces:
        ft = f.get("frame_t", frame_t)
        bbox = json.dumps([float(x) for x in f["bbox"]])
        px_short = f.get("px_short")
        if px_short is None:
            b = [float(x) for x in f["bbox"]]
            px_short = int(round(min(b[2] - b[0], b[3] - b[1])))
        reliable = f.get("reliable")
        if reliable is None:
            reliable = 1 if (
                px_short >= getattr(config, "FACE_RELIABLE_PIXELS", 64)
                and float(f["det_score"]) >= getattr(config, "FACE_RELIABLE_SCORE", 0.60)
            ) else 0
        con.execute(
            "INSERT INTO faces(file_id, frame_t, bbox, det_score, emb, px_short, reliable)"
            " VALUES (?,?,?,?,?,?,?)",
            (
                int(file_id),
                ft,
                bbox,
                float(f["det_score"]),
                _emb_bytes(f["emb"]),
                int(px_short),
                int(reliable),
            ),
        )
        n += 1
    return n


def clear_file_vectors(con, file_id: int, kinds=("image",)) -> None:
    q = ",".join("?" for _ in kinds)
    con.execute(f"DELETE FROM embeddings WHERE file_id=? AND kind IN ({q})", (int(file_id), *kinds))
    con.execute("DELETE FROM faces WHERE file_id=?", (int(file_id),))


def dedupe_faces_in_db(con, only_image: bool = True) -> dict:
    """清理库里已有的重复人脸行（历史上没做 NMS 时写入的）。

    同一 file_id + frame_t 下，按 det_score 从高到低贪心保留，与已保留框 IoU>阈值 的删除。
    不改 embeddings，不改 files.status。返回统计。
    """
    import json

    sql = "SELECT id, file_id, frame_t, bbox, det_score FROM faces"
    if only_image:
        sql += " WHERE frame_t IS NULL"
    rows = con.execute(sql + " ORDER BY file_id, det_score DESC").fetchall()
    groups = {}
    for r in rows:
        groups.setdefault((r["file_id"], r["frame_t"]), []).append(r)
    deleted = 0
    files_touched = 0
    for _key, items in groups.items():
        parsed = []
        for r in items:
            try:
                bb = [float(x) for x in json.loads(r["bbox"])]
            except Exception:  # noqa: BLE001
                continue
            parsed.append((r["id"], bb, float(r["det_score"] or 0)))
        parsed.sort(key=lambda t: -t[2])
        kept = []
        dead = []
        for fid, bb, sc in parsed:
            if any(_iou(bb, kb) > FACE_NMS_IOU for kb in kept):
                dead.append(fid)
            else:
                kept.append(bb)
        if dead:
            con.executemany("DELETE FROM faces WHERE id=?", [(i,) for i in dead])
            deleted += len(dead)
            files_touched += 1
    con.commit()
    return {"deleted": deleted, "files_touched": files_touched}


def process_images(rows, con, batch_size: int = CLIP_BATCH_SIZE, progress_every: int = 50,
                   do_clip: bool = True, do_faces: bool = True) -> dict:
    """批量处理图片记录。单文件异常写 err 继续。

    do_clip=False：保留库里已有的 CLIP 向量（只重算人脸，用于调参后批量重跑人脸）。
    """
    stats = {"ok": 0, "err": 0, "faces": 0, "clip": 0, "t0": time.time()}
    total = len(rows)
    buf = []

    def flush():
        if not buf:
            return
        batch_paths = [r["path"] for r in buf]
        results = [None] * len(buf)
        errors = [None] * len(buf)
        try:
            imgs = []
            for i, r in enumerate(buf):
                try:
                    im = load_image(r["path"], long_edge=config.IMAGE_LONG_EDGE)
                    if im is None:
                        raise IOError("无法解码")
                    imgs.append((i, im))
                except Exception as e:  # noqa: BLE001
                    errors[i] = f"{type(e).__name__}: {e}"
            clips = np.zeros((len(buf), int(_STATE.get("clip_dim") or CLIP_EMB_DIM)), np.float32)
            if imgs and do_clip:
                cv = encode_clip_images_safe([im for _, im in imgs], batch_size=batch_size)
                for k, (i, _) in enumerate(imgs):
                    clips[i] = cv[k]
            # 人脸单独读高分辨率图（CLIP 用 1024 够，人脸不够——低分辨率会把框画到背景上）
            faces_by_i = {}
            if do_faces:
                for i, r in enumerate(buf):
                    if errors[i]:
                        continue
                    try:
                        det_im = _face_detect_image(r["path"])
                        faces_by_i[i] = find_faces(det_im)
                        del det_im
                    except Exception as e:  # noqa: BLE001
                        if _is_oom(e):
                            _empty_cache()
                            try:
                                faces_by_i[i] = find_faces(_face_detect_image(r["path"]))
                            except Exception as e2:  # noqa: BLE001
                                errors[i] = f"{type(e2).__name__}: {e2}"
                        else:
                            errors[i] = f"{type(e).__name__}: {e}"
            for i, _im in imgs:
                results[i] = {
                    "clip": clips[i] if do_clip else None,
                    "faces": faces_by_i.get(i, []) if do_faces else [],
                }
        except Exception as e:  # noqa: BLE001
            _log(f"批次失败({type(e).__name__}: {e})，逐张重试")
            results = [None] * len(buf)
            for i, r in enumerate(buf):
                try:
                    im = load_image(r["path"], long_edge=config.IMAGE_LONG_EDGE)
                    results[i] = {
                        "clip": encode_clip_images_safe([im])[0] if do_clip else None,
                        "faces": find_faces(_face_detect_image(r["path"])) if do_faces else [],
                    }
                except Exception as e2:  # noqa: BLE001
                    errors[i] = f"{type(e2).__name__}: {e2}"
        for i, r in enumerate(buf):
            fid = int(r["id"])
            try:
                if results[i] is None:
                    raise RuntimeError(errors[i] or "未知错误")
                res = results[i]
                if do_clip:
                    clear_file_vectors(con, fid, kinds=("image",))
                    store_embedding(con, fid, "image", res["clip"], frame_t=None)
                if do_faces:
                    con.execute("DELETE FROM faces WHERE file_id=? AND frame_t IS NULL", (fid,))
                nf = store_faces(con, fid, res["faces"], frame_t=None) if do_faces else 0
                con.execute(
                    "UPDATE files SET status='done', indexed_at=?, err=NULL, updated_at=? WHERE id=?",
                    (dbmod.now(), dbmod.now(), fid),
                )
                stats["ok"] += 1
                stats["faces"] += nf
                stats["clip"] += 1 if do_clip else 0
            except Exception as e:  # noqa: BLE001
                stats["err"] += 1
                msg = f"{type(e).__name__}: {e}"
                try:
                    con.execute(
                        "UPDATE files SET status='error', err=?, updated_at=? WHERE id=?",
                        (msg[:500], dbmod.now(), fid),
                    )
                except Exception:  # noqa: BLE001
                    pass
                _log(f"失败 {r['path']}: {msg}")
        con.commit()
        buf.clear()
        done = stats["ok"] + stats["err"]
        if progress_every and (done % progress_every < len(batch_paths)):
            el = time.time() - stats["t0"]
            _log(
                f"进度 {done}/{total}  成功 {stats['ok']} 失败 {stats['err']} "
                f"人脸 {stats['faces']}  {done / el:.2f} 张/秒"
            )

    for r in rows:
        buf.append(r)
        if len(buf) >= max(1, min(batch_size, CLIP_MAX_BATCH)):
            flush()
    flush()
    el = max(1e-6, time.time() - stats["t0"])
    stats["elapsed"] = el
    stats["per_sec"] = (stats["ok"] + stats["err"]) / el
    return stats


def splice_faces(find_faces_fn, im, errors, i):
    try:
        return find_faces_fn(im)
    except Exception as e:  # noqa: BLE001
        if _is_oom(e):
            raise
        errors[i] = f"{type(e).__name__}: {e}"
        raise


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="照片/视频帧的 ArcFace 人脸 + CLIP 语义向量")
    ap.add_argument("--root", action="append", default=None, help="只处理该根下的记录（可多次，默认全部）")
    ap.add_argument("--limit", type=int, default=0, help="最多处理 N 条（0=不限）")
    ap.add_argument("--kind", default="image", choices=["image", "video"], help="默认 image")
    ap.add_argument("--redo", action="store_true", help="强制重算（先删该 file_id 的 faces/embeddings）")
    ap.add_argument("--cpu", action="store_true", help="强制 CPU")
    ap.add_argument("--batch", type=int, default=CLIP_BATCH_SIZE, help=f"CLIP 批大小（默认 {CLIP_BATCH_SIZE}）")
    ap.add_argument("--progress-every", type=int, default=50, help="每 N 张打印一次进度")
    ap.add_argument("--explain", action="store_true", help="只打印模型/设备信息后退出")
    ap.add_argument("--skip-clip", action="store_true",
                    help="只重算人脸（配合 --redo，保留已有 CLIP 向量，批量重跑人脸更快更省）")
    ap.add_argument("--backend", default=None, choices=["siglip2", "openclip"],
                    help="覆盖 config.CLIP_BACKEND（只影响本次运行）")
    ap.add_argument("--purge-other-models", action="store_true",
                    help="删掉库里其它模型的向量（image+video），不动文件、不重算")
    ap.add_argument("--dedupe-faces", action="store_true",
                    help="只清理库内重复人脸行（同 file_id/frame_t 内 IoU>%.2f 只留 det_score 最高的），不重算向量" % FACE_NMS_IOU)
    args = ap.parse_args(argv)

    if args.backend:
        os.environ["PVS_CLIP_BACKEND"] = args.backend
        import importlib

        importlib.reload(config)   # 让 config.CLIP_BACKEND / clip_model_id() 生效
        globals()["CLIP_ID"] = config.CLIP_MODEL_TAG
        globals()["CLIP_BACKEND"] = config.clip_backend()

    _init_db()
    if args.kind == "video":
        _log("提示：本脚本只处理 kind='image'；视频帧由 video.py 处理（它会 import 本模块的函数）")
        return 0
    if args.explain:
        t0 = time.time()
        get_models()
        if args.cpu:
            reload_models(force_cpu=True)
        print(
            f"device={active_device()} load={time.time() - t0:.1f}s ort={_ORT_STAT.report()} "
            f"face_same_person={config.FACE_SAME_PERSON}",
            file=sys.stderr,
        )
        return 0

    con = dbmod.connect()
    try:
        if args.dedupe_faces:
            r = dedupe_faces_in_db(con, only_image=(args.kind == "image"))
            _log(f"去重完成：删除重复人脸行 {r['deleted']} 条（涉及 {r['files_touched']} 个文件），"
                 f"剩余 faces={con.execute('SELECT count(*) FROM faces').fetchone()[0]}")
            return 0
        if args.purge_other_models:
            r = purge_other_models(con, kinds=("image", "video"))
            _log(f"清理完成：删除其它模型向量 {r['deleted']} 条，保留模型 {r['keep_model']}")
            _log(f"剩余分布：{embedding_model_counts(con)}")
            return 0
        rows = select_pending(con, kind=args.kind, limit=args.limit, redo=args.redo, roots=args.root)
        if not rows:
            _log("没有待处理的记录（幂等：已完成的会被跳过；需要重算请加 --redo）")
            cnt = con.execute("SELECT count(*) FROM files WHERE kind='image' AND deleted=0").fetchone()[0]
            _log(f"库中图片记录 {cnt} 条")
            _log(f"库内向量模型分布：{embedding_model_counts(con)}；当前模型 {CLIP_ID}")
            return 0
        _log(f"待处理 {len(rows)} 张（kind={args.kind}, redo={args.redo}, model={CLIP_ID}）")
        do_clip, do_faces = (not args.skip_clip), True
        get_models()
        if args.cpu:
            reload_models(force_cpu=True)
        if args.redo and rows:
            ids = [int(r["id"]) for r in rows]
            if do_clip:
                con.executemany("DELETE FROM embeddings WHERE file_id=? AND kind='image'", [(i,) for i in ids])
            con.executemany("DELETE FROM faces WHERE file_id=?", [(i,) for i in ids])
            con.commit()
        if do_clip:
            # 切后端后库里的旧模型向量是死的（维度/空间都不同），清掉，避免越积越多、
            # 也避免检索端按 model 过滤时出现"这个模型一张都没有"的假空结果。
            r = purge_other_models(con, kinds=("image",))
            if r["deleted"]:
                _log(f"清理其它模型的图片向量 {r['deleted']} 条（当前模型 {CLIP_ID}）")
        if not args.redo and rows:
            # 同一 sha1 的多份副本只算一次：后面的副本直接继承向量，不再重算
            # （scanner 只会给副本插"空档案"记录，不会克隆 faces/embeddings）
            done_sha1 = {r["sha1"] for r in con.execute(
                "SELECT DISTINCT f.sha1 FROM files f JOIN embeddings e ON e.file_id=f.id"
                " WHERE f.sha1 IS NOT NULL AND f.deleted=0 AND e.model=?", (CLIP_ID,))}
            skip, keep = [], []
            for r in rows:
                s = r["sha1"]
                if s and s in done_sha1:
                    skip.append(int(r["id"]))
                else:
                    keep.append(r)
                    if s:
                        done_sha1.add(s)
            if skip:
                con.executemany(
                    "UPDATE files SET status='done', indexed_at=COALESCE(indexed_at,?), updated_at=?"
                    " WHERE id=?", [(dbmod.now(), dbmod.now(), i) for i in skip])
                con.commit()
                _log(f"跳过 {len(skip)} 张同 sha1 的副本（向量已在库里，只补状态）")
            rows = keep
        st = process_images(rows, con, batch_size=args.batch, progress_every=args.progress_every,
                            do_clip=do_clip, do_faces=do_faces)
        _log(
            f"完成：成功 {st['ok']} 失败 {st['err']} 人脸 {st['faces']} CLIP {st['clip']} "
            f"耗时 {st['elapsed']:.1f}s 吞吐 {st['per_sec']:.2f} 张/秒 设备 {active_device()}"
        )
        n_faces = con.execute("SELECT count(*) FROM faces").fetchone()[0]
        n_emb = con.execute("SELECT count(*) FROM embeddings").fetchone()[0]
        _log(f"库内合计：faces={n_faces} embeddings={n_emb} 模型分布={embedding_model_counts(con)}")
        return 0 if st["err"] == 0 else 2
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
