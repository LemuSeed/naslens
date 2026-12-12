"""以图搜图：给一张参考图，找库里视觉最接近的照片/视频帧。

与 search.py 的 face（认人）不同——这里比的是**整张画面的语义**（CLIP），
所以能找"和这张猫的风格/场景/主体相近"的内容，不限于人脸。

用法：
  python similar.py <参考图> [--top 30] [--min-score 0.30] [--kind all|image|video]
  python similar.py <参考图> --thumbs            # 生成缩略图墙（PNG）
  python similar.py <参考图> --json              # 机器可读
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

import naslens.config as config  # noqa: E402
import naslens.search as S  # noqa: E402


def encode_ref(path):
    """参考图 -> 当前后端（SigLIP2 / open_clip）的图像向量，L2 归一化。"""
    import cv2
    import torch
    from PIL import Image

    img = None
    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        img = None
    if img is None:
        img = cv2.imread(path)
    if img is None:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except Exception:
            pass
        with Image.open(path) as im:
            im = im.convert("RGB")
            img = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    if img is None:
        S.die(f"读不了参考图：{path}")

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)

    if config.clip_backend() == "siglip2":
        # SigLIP2：用 transformers 的 image_processor（384、不拉伸），与 embed.py 建库时一致
        import torch as _t

        from transformers import AutoModel, AutoProcessor

        mid = config.clip_model_id()
        try:
            proc = AutoProcessor.from_pretrained(mid)
            model = AutoModel.from_pretrained(mid)
        except Exception as e:  # noqa: BLE001
            S.die(f"SigLIP2 图像塔加载失败：{type(e).__name__}: {e}")
        model.eval()
        device = "cpu"
        if _t.cuda.is_available():
            try:
                model = model.to("cuda").half()
                device = "cuda"
            except Exception as e:  # noqa: BLE001
                print(f"[提示] SigLIP2 上 GPU 失败，走 CPU：{e}", file=sys.stderr)
                model = model.to("cpu").float()
        pixel = proc(images=[pil], return_tensors="pt")["pixel_values"].to(device)
        if device == "cuda":
            pixel = pixel.half()
        with _t.inference_mode():
            f = model.get_image_features(pixel_values=pixel)
            f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return f.float().cpu().numpy()[0], proc

    model, _tok, device = S.get_clip()
    import open_clip

    preprocess = None
    try:
        _m, preprocess, _t = open_clip.create_model_and_transforms(
            config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED
        )
    except Exception:
        preprocess = None
    if preprocess is None:
        S.die("拿不到 CLIP 图像预处理")

    tensor = preprocess(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        f = model.encode_image(tensor)
        f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return f.float().cpu().numpy()[0], preprocess


def run(ref_path, top=30, min_score=None, kind="all", db=None):
    vec, _ = encode_ref(ref_path)
    con = S.get_con(db)

    where = ["e.emb IS NOT NULL", "(f.deleted IS NULL OR f.deleted=0)", S.clip_where()]
    params = S.clip_args()
    if kind and kind != "all":
        where.append("e.kind = ?")
        params.append(kind)
    sql = (
        "SELECT e.id AS eid, e.file_id, e.frame_t, e.kind AS ekind, e.emb, "
        "       f.id, f.path, f.taken_at, f.kind, f.duration, f.sha1 "
        "FROM embeddings e JOIN files f ON f.id = e.file_id "
        "WHERE " + " AND ".join(where)
    )
    rows = con.execute(sql, params).fetchall()
    if not rows:
        S.die("库里没有可用向量，先跑 embed.py / video.py")

    mat = np.stack([S.decode_emb(r["emb"]) for r in rows])
    scores = mat @ vec

    order = np.argsort(-scores, kind="stable")
    seen_file = {}
    seen_sig = {}
    picked = []
    for idx in order:
        r = rows[int(idx)]
        fid = r["file_id"]
        if seen_file.get(fid, 0) >= 1:
            continue
        sig = S._g(r, "sha1") or f"#{fid}"
        if seen_sig.get(sig, 0) >= 1:
            continue
        seen_file[fid] = 1
        seen_sig[sig] = 1
        picked.append((float(scores[int(idx)]), r))
        if len(picked) >= top * 3:
            break

    if min_score is not None:
        thr = S.clamp_min_score(min_score)   # SigLIP2 的 cos 分布不同，按后端换算
        picked = [p for p in picked if p[0] >= thr]
    picked = picked[:top]
    return [(sc, r) for sc, r in picked], len(rows)


def fmt_loc(r):
    loc = r["path"]
    if r["kind"] == "video" and r["frame_t"] is not None:
        t = float(r["frame_t"])
        loc += " @ %02d:%02d" % (int(t // 60), int(t % 60))
    return loc


def thumb_for(r, outdir):
    """生成或复用缩略图，返回本地路径（视频帧单独截）。"""
    import cv2
    from PIL import Image

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fid = r["file_id"]
    key = f"{fid}"
    if r["kind"] == "video" and r["frame_t"] is not None:
        key += f"_{int(float(r['frame_t']))}"
    dst = outdir / f"{key}.jpg"
    if dst.exists():
        return dst

    if r["kind"] == "image":
        thumb = config.THUMB_DIR / f"{fid}.jpg"
        if thumb.exists():
            return thumb
        src = r["path"]
    else:
        # 视频帧：直接用 ffmpeg 截那一秒
        import subprocess
        t = float(r["frame_t"] or 0)
        cmd = ["ffmpeg", "-y", "-v", "error", "-ss", str(t), "-i", r["path"],
               "-frames:v", "1", "-vf", "scale=320:-1", str(dst)]
        try:
            subprocess.run(cmd, capture_output=True, timeout=60)
            if dst.exists():
                return dst
        except Exception:
            pass
        return None
    try:
        with Image.open(str(src)) as im:
            im = im.convert("RGB")
            im.thumbnail((320, 320))
            im.save(str(dst), "JPEG", quality=85)
            return dst
    except Exception:
        return None


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="以图搜图（CLIP 图像相似度）")
    ap.add_argument("ref", help="参考图片路径")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--min-score", type=float, default=None,
                    help="余弦下限（按当前后端自动换算；默认不设）")
    ap.add_argument("--kind", choices=["image", "video", "all"], default="all")
    ap.add_argument("--db", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--thumbs", action="store_true", help="生成缩略图墙")
    ap.add_argument("--html", action="store_true", help="额外输出可点击的缩略图相册（推荐）")
    ap.add_argument("--thumb-dir", default=str(Path(config.INDEX_DIR) / "similar"))
    args = ap.parse_args()

    picks, n_vec = run(args.ref, args.top, args.min_score, args.kind, args.db)

    if args.json:
        print(json.dumps([
            {"score": round(sc, 4), "locator": fmt_loc(r), "kind": r["kind"],
             "taken_at": r["taken_at"]}
            for sc, r in picks
        ], ensure_ascii=False, indent=2))
        return 0

    print(f"以图搜图：「{Path(args.ref).name}」  命中 {len(picks)} 条"
          f"（{config.CLIP_MODEL_TAG}，候选向量 {n_vec}，阈值 {args.min_score if args.min_score else '无'}）")
    made = []
    for i, (sc, r) in enumerate(picks, 1):
        kind = "视频" if r["kind"] == "video" else "图片"
        when = r["taken_at"] or "时间未知"
        print(f" {i:>2}. [{kind}] {fmt_loc(r)}  score={sc:.4f}  |  {when}")
        if args.thumbs:
            t = thumb_for(r, args.thumb_dir)
            if t:
                made.append((i, str(t), sc))

    if args.thumbs and made:
        build_wall(made, Path(args.thumb_dir) / "wall.png")

    if args.html and picks:
        try:
            import naslens.gallery as gallery
            out = (Path(config.INDEX_DIR.parent) / "dsh-workspace5" / "out" / "photo-search"
                   / f"similar_{Path(args.ref).stem[:40]}.html")
            items = [{"path": r["path"], "taken_at": r["taken_at"], "kind": r["kind"],
                      "frame_t": r["frame_t"], "score": sc} for sc, r in picks]
            gallery.build(items, str(out),
                          title=f"以图搜图：{Path(args.ref).name}（{len(items)} 项）")
            print(f"\n点击查看缩略图相册：{out}")
        except Exception as e:  # noqa: BLE001
            print(f"[警告] HTML 相册生成失败：{type(e).__name__}: {e}", file=sys.stderr)
    return 0


def build_wall(items, out_path, cols=6, cell=200, label_h=26):
    """把缩略图拼成一张图墙，便于一次性查看。"""
    from PIL import Image, ImageDraw

    rows = (len(items) + cols - 1) // cols
    W = cols * cell
    H = rows * (cell + label_h)
    wall = Image.new("RGB", (W, H), (245, 245, 245))
    draw = ImageDraw.Draw(wall)
    for idx, (rank, thumb_path, score) in enumerate(items):
        r, c = divmod(idx, cols)
        x, y = c * cell, r * (cell + label_h)
        try:
            with Image.open(thumb_path) as im:
                im = im.convert("RGB")
                im.thumbnail((cell - 8, cell - 8))
                wall.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
        except Exception:
            pass
        draw.text((x + 4, y + cell + 4), f"#{rank}  {score:.3f}", fill=(30, 30, 30))
    wall.save(str(out_path), "PNG")
    print(f"\n缩略图墙已生成：{out_path}")
    return out_path


if __name__ == "__main__":
    sys.exit(main())
