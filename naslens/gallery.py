"""把检索结果输出成一个可点击的 HTML 相册页。

关键设计（2026-12-11 修正）：
  · 缩略图内嵌 data URI，保证离线也能看列表；
  · **但点开大图 / 下载一律走 /pvs-file/* 路由读 NAS 上的原始文件**，
    不再拿缩略图放大冒充原图（用户明确要求"要能下载原文件"）。
  · 路由由 dsh-photo-search-host 插件提供（见 workspace\\photo-search-host）：
        GET /pvs-file/orig/<file_id>   原始文件（inline）
        GET /pvs-file/dl/<file_id>     原始文件（attachment，强制下载）
  · 若页面不是从 DSH 网页打开（file:// 双击），路由不可用：
    页头会提示，并退化为「复制原图路径」按钮。

用法（一般由 search.py / ocr.py / similar.py / codes.py 内部调用）：
  python gallery.py --json results.json --out out.html --title "查询标题"
  python gallery.py --paths "a.jpg|b.heic" --title "我的结果"
"""
import argparse
import base64
import html
import io
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import naslens.config as config  # noqa: E402

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:
    pass

FILE_ROUTE = "/pvs-file"
# 页面多半是以 file:// 打开的：此时相对路径 /pvs-file/health 解析不出 URL
# （浏览器报 "Failed to parse URL"），必须用绝对地址。
# 默认指向内置的本地服务（naslens serve）；也可用 NASLENS_SERVER 覆盖
# （例如改用 DSH 适配器时设成 http://127.0.0.1:3085）。
DEFAULT_SERVER = "http://127.0.0.1:8765"


def _server_base():
    import os

    return (os.environ.get("NASLENS_SERVER") or os.environ.get("PVS_SERVER")
            or DEFAULT_SERVER).rstrip("/")



def _file_ids_for_paths(paths):
    """把文件路径批量映射成索引里的 file_id（用于 /pvs-file 路由）。"""
    if not paths:
        return {}
    out = {}
    try:
        con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True)
        for p in paths:
            row = con.execute(
                "select id from files where path = ? and deleted = 0", (str(p),)
            ).fetchone()
            if row:
                out[str(p)] = int(row[0])
        con.close()
    except Exception:
        pass
    return out


def _load_rgb(path):
    from PIL import Image, ImageOps

    with Image.open(str(path)) as im:
        im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def make_thumb_b64(path, size=420, quality=82):
    """缩略图内嵌成 data URI（不落盘、单文件 HTML、可离线看）。"""
    try:
        im = _load_rgb(path)
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return None


def make_video_thumb_b64(path, t=1.0, size=420, quality=82):
    import subprocess
    import tempfile

    tmp = Path(tempfile.gettempdir()) / f"pvsthumb_{abs(hash((str(path), t)))}.jpg"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", str(t), "-i", str(path),
             "-frames:v", "1", "-vf", f"scale={size}:-1", str(tmp)],
            capture_output=True, timeout=60,
        )
        if not tmp.exists():
            return None
        with open(tmp, "rb") as f:
            return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
    except Exception:
        return None
    finally:
        try:
            tmp.unlink()
        except Exception:
            pass


def build(items, out_path, title="检索结果", per_row=4):
    """items: [{'path','score','taken_at','kind','frame_t','note','file_id'}]"""
    ids = _file_ids_for_paths([it.get("path") for it in items if it.get("path")])
    server = _server_base()
    cards = []
    for it in items:
        p = it["path"]
        kind = it.get("kind", "image")
        fid = it.get("file_id") or ids.get(str(p))
        if kind == "video":
            thumb = make_video_thumb_b64(p, float(it.get("frame_t") or 1.0))
        else:
            thumb = make_thumb_b64(p)
        if thumb is None:
            thumb = ""
        loc = Path(p).name
        sub = []
        if it.get("taken_at"):
            sub.append(str(it["taken_at"]).replace("T", " "))
        if kind == "video" and it.get("frame_t") is not None:
            t = float(it["frame_t"])
            sub.append(f"@ {int(t // 60):02d}:{int(t % 60):02d}")
        if it.get("score") is not None:
            sub.append(f"score {float(it['score']):.3f}")
        meta = " · ".join(sub)
        note = it.get("note") or ""
        orig = f"{server}{FILE_ROUTE}/orig/{fid}" if fid else ""
        dl = f"{server}{FILE_ROUTE}/dl/{fid}" if fid else ""
        # 原始路径：直接在卡片上可选中、可复制；不依赖任何服务
        cards.append(f"""
    <figure class="card" onclick="openViewer(this)"
             data-path="{html.escape(p)}" data-name="{html.escape(loc)}"
             data-meta="{html.escape(meta)}" data-kind="{html.escape(kind)}"
             data-orig="{html.escape(orig)}" data-dl="{html.escape(dl)}">
      <img src="{thumb}" loading="lazy" alt="{html.escape(loc)}">
      <span class="badge">缩略图</span>
      <figcaption>
        <div class="fname">{html.escape(loc)}</div>
        <div class="meta">{html.escape(meta)}</div>
        <div class="note">{html.escape(note[:160])}</div>
        <div class="rawpath" title="点一下可全选复制" onclick="event.stopPropagation(); selectNode(this)">{html.escape(p)}</div>
      </figcaption>
    </figure>""")

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ margin:0; padding:20px; font-family:"Segoe UI","Microsoft YaHei",sans-serif;
         background:#111; color:#e8e8e8; }}
  h1 {{ font-size:18px; font-weight:600; margin:0 0 4px; }}
  .hint {{ color:#8a8a8a; font-size:12px; margin-bottom:6px; }}
  .warn {{ color:#f5a623; font-size:12px; margin-bottom:16px; display:none; }}
  .grid {{ display:grid; gap:14px; grid-template-columns:repeat({per_row},1fr); }}
  @media (max-width:1500px) {{ .grid {{ grid-template-columns:repeat(3,1fr); }} }}
  @media (max-width:1000px) {{ .grid {{ grid-template-columns:repeat(2,1fr); }} }}
  .card {{ position:relative; margin:0; background:#1c1c1c; border-radius:10px;
           overflow:hidden; cursor:pointer; transition:transform .12s, box-shadow .12s; }}
  .card:hover {{ transform:translateY(-3px); box-shadow:0 8px 22px rgba(0,0,0,.55); }}
  .card img {{ width:100%; aspect-ratio:4/3; object-fit:cover; display:block; background:#000; }}
  .badge {{ position:absolute; top:6px; right:6px; font-size:10px; padding:2px 6px;
            border-radius:10px; background:rgba(0,0,0,.6); color:#bbb; }}
  figcaption {{ padding:8px 10px 10px; }}
  .fname {{ font-size:13px; font-weight:600; word-break:break-all; }}
  .meta {{ font-size:11px; color:#9ad; margin-top:2px; }}
  .note {{ font-size:11px; color:#8a8a8a; margin-top:4px; line-height:1.35; }}
  .rawpath {{ font-size:10px; color:#6f9fc0; margin-top:6px; word-break:break-all;
              background:#141414; border:1px solid #262626; border-radius:5px;
              padding:4px 6px; user-select:text; cursor:text; font-family:Consolas,monospace; }}
  .rawpath:hover {{ border-color:#2b6cb0; color:#9ad; }}
  #viewer {{ position:fixed; inset:0; background:rgba(0,0,0,.95); display:none;
             align-items:center; justify-content:center; flex-direction:column; z-index:99; }}
  #viewer.on {{ display:flex; }}
  #vmedia {{ max-width:94vw; max-height:80vh; object-fit:contain; }}
  #vbar {{ margin-top:10px; font-size:13px; color:#ccc; text-align:center; max-width:94vw; }}
  #vbar .path {{ color:#8a8a8a; font-size:11px; word-break:break-all; margin-top:4px; }}
  .actions {{ margin-top:12px; display:flex; gap:10px; flex-wrap:wrap; justify-content:center; }}
  .btn {{ background:#2a2a2a; color:#e8e8e8; border:1px solid #3a3a3a; border-radius:8px;
          padding:8px 16px; font-size:13px; cursor:pointer; text-decoration:none; }}
  .btn:hover {{ background:#333; }}
  .btn.primary {{ background:#2b6cb0; border-color:#2b6cb0; }}
  .btn.primary:hover {{ background:#3182ce; }}
  .close {{ position:absolute; top:16px; right:24px; font-size:30px; cursor:pointer; color:#fff; }}
</style></head><body>
<h1>{html.escape(title)}</h1>
<div class="hint">共 {len(items)} 项 · 缩略图仅供浏览，点开看原图 / 下载原文件</div>
<div class="warn" id="warnBox"></div>
<div class="grid">{''.join(cards)}
</div>
<div id="viewer" onclick="if(event.target.id==='viewer')closeViewer()">
  <span class="close" onclick="closeViewer()">×</span>
  <img id="vmedia" src="" alt="">
  <div id="vbar">
    <div id="vname"></div>
    <div id="vmeta" style="color:#9ad"></div>
    <div class="path" id="vpath"></div>
    <div class="actions">
      <a id="btnOrig" class="btn primary" data-need-svc href="#" target="_blank" rel="noopener">打开原图</a>
      <button class="btn" onclick="downloadFile(false)">下载原文件（原始格式）</button>
      <button class="btn" onclick="downloadFile(true)">下载为 JPEG</button>
      <button class="btn" onclick="copyPath(event)">复制原图路径</button>
      <button class="btn" onclick="openFolder()">打开所在文件夹</button>
    </div>
  </div>
</div>
<script>
const ROUTE = "{server}{FILE_ROUTE}";
let currentPath = "";

function probe() {{
  fetch(ROUTE + "/health", {{ cache: "no-store" }})
    .then(r => r.ok ? r.json() : Promise.reject(new Error("HTTP " + r.status)))
    .then(j => {{
      if (j && j.ok) {{
        // 服务正常：确认提示隐藏，按钮启用
        document.getElementById("warnBox").style.display = "none";
        document.body.dataset.origReady = "1";
        document.querySelectorAll("a[data-need-svc]").forEach(a => a.classList.remove("disabled"));
      }} else {{
        showWarn("原图路由未就绪：" + ((j && j.error) || "unknown"));
      }}
    }})
    .catch((err) => showWarn(
      "原图服务未启动（" + ROUTE + " 不可用：" + err.message + "）。<br>" +
      "这不影响使用：<b>每张照片下面的蓝色路径框就是原始文件路径</b>，" +
      "点一下会自动全选，Ctrl+C 复制后粘到资源管理器即可打开 / 复制 / 查看原图。" +
      "<br>（服务恢复后本提示会自动消失，无需刷新）"));
}}
function showWarn(msg) {{
  const el = document.getElementById("warnBox");
  el.innerHTML = msg;
  el.style.display = "block";
}}

// 点原始路径 → 全选，方便 Ctrl+C
function selectNode(el) {{
  const r = document.createRange();
  r.selectNodeContents(el);
  const s = window.getSelection();
  s.removeAllRanges();
  s.addRange(r);
}}

function openViewer(el) {{
  const d = el.dataset;
  const v = document.getElementById("viewer");
  // 先无条件把弹窗打开：后面任何一行出错都不该让"点不开"这种事发生。
  v.classList.add("on");
  try {{
    openViewerInner(el, d, v);
  }} catch (err) {{
    console.error("[gallery] openViewer failed:", err);
    document.getElementById("vname").textContent = d.name || "";
    document.getElementById("vpath").textContent = d.path || "";
  }}
}}

function openViewerInner(el, d, v) {{
  currentPath = d.path;
  const isVideo = /\\\\.(mov|mp4|m4v|avi|mkv|3gp)$/i.test(d.path);
  const img = document.getElementById("vmedia");
  const bar = document.getElementById("vbar");
  // 记住当前条目的 file_id / 文件名，供下载按钮使用
  window.__cur = {{
    fileId: (d.orig || "").match(/(\\d+)$/)?.[1] || "",
    name: d.name,
  }};

  // 每次打开先清掉上一次的失败提示，避免重复叠加
  document.querySelectorAll("#vbar .loaderr").forEach(n => n.remove());
  img.removeAttribute("onerror");

  if (d.orig) {{
    img.src = d.orig;   // 绝对地址，file:// 页面也能加载
    img.onerror = () => {{
      img.onerror = null;
      if (document.querySelector("#vbar .loaderr")) return;
      bar.insertAdjacentHTML("beforeend",
        '<div class="loaderr" style="color:#f5a623;font-size:12px;margin-top:6px">' +
        '原图加载失败——可复制上面的路径直接在资源管理器打开。</div>');
    }};
  }} else {{
    img.src = el.querySelector("img").src;
  }}

  document.getElementById("vname").textContent = d.name + (isVideo ? "  （视频）" : "");
  document.getElementById("vmeta").textContent = (d.meta || "");
  document.getElementById("vpath").textContent = d.path;

  const bOrig = document.getElementById("btnOrig");
  // 注意：下载按钮已经改成 <button onclick="downloadFile()">，不再有 btnDl。
  // 这里若还引用 btnDl 会抛 TypeError，导致下面 v.classList.add("on") 执行不到、弹窗打不开。
  if (bOrig) {{
    if (d.orig) {{ bOrig.href = d.orig; bOrig.style.display = ""; }}
    else {{ bOrig.style.display = "none"; }}
  }}
}}
function closeViewer() {{
  document.getElementById("viewer").classList.remove("on");
  const img = document.getElementById("vmedia");
  img.onerror = null;
  img.src = "";
  document.querySelectorAll("#vbar .loaderr").forEach(n => n.remove());
}}
function copyPath(ev) {{
  const btn = ev?.currentTarget;
  const restore = () => {{
    if (!btn) return;
    const t = btn.dataset.t || btn.textContent;
    btn.dataset.t = t;
    btn.textContent = "已复制 ✓";
    setTimeout(() => (btn.textContent = t), 1200);
  }};
  const fallback = () => {{
    const ta = document.createElement("textarea");
    ta.value = currentPath; ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta); ta.select();
    try {{ document.execCommand("copy"); restore(); }} catch (e) {{ alert(currentPath); }}
    document.body.removeChild(ta);
  }};
  if (navigator.clipboard && window.isSecureContext) {{
    navigator.clipboard.writeText(currentPath).then(restore).catch(fallback);
  }} else {{ fallback(); }}
}}
function openFolder() {{
  // 浏览器拿不到"打开资源管理器"的权限；这里把路径里的文件夹部分复制出来，并提示
  const idx = Math.max(currentPath.lastIndexOf("\\\\"), currentPath.lastIndexOf("/"));
  const dir = idx > 0 ? currentPath.slice(0, idx) : currentPath;
  const ta = document.createElement("textarea");
  ta.value = dir; ta.style.position = "fixed"; ta.style.opacity = "0";
  document.body.appendChild(ta); ta.select();
  try {{ document.execCommand("copy"); }} catch (e) {{ /* ignore */ }}
  document.body.removeChild(ta);
  alert("文件夹路径已复制：\\n" + dir + "\\n\\n粘到资源管理器地址栏回车即可打开。");
}}

// 下载：<a download> 在"file:// 页面 + http 链接"这种跨源场景会被 Chrome 忽略。
// 用 fetch → blob → a.download（实测可行：1.1 MB JPG 能正常存盘）。
// 「下载为 JPEG」只对 HEIC 有意义——其他格式本来浏览器就能看。
function downloadFile(asJpeg) {{
  const cur = window.__cur || {{}};
  if (!cur.fileId) {{ alert("这个条目在索引里找不到 file_id，只能复制路径。"); return; }}
  const name = cur.name || "download";
  const isHeic = /\\.(heic|heif)$/i.test(name);

  let url, fname;
  if (asJpeg && isHeic) {{
    url = ROUTE + "/orig/" + cur.fileId + "?w=4000";
    fname = name.replace(/\\.[^.]+$/, "") + ".jpg";
  }} else {{
    url = ROUTE + "/dl/" + cur.fileId;
    fname = name;
  }}

  const saveBlob = (blob) => {{
    const obj = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = obj;
    a.download = fname;
    a.rel = "noopener";
    a.style.display = "none";
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {{ try {{ URL.revokeObjectURL(obj); a.remove(); }} catch (e) {{}} }}, 3000);
  }};

  fetch(url, {{ cache: "no-store", credentials: "omit" }})
    .then((r) => {{ if (!r.ok) throw new Error("HTTP " + r.status); return r.blob(); }})
    .then(saveBlob)
    .catch((err) => {{
      // 退回：直接打开下载路由（服务端带 attachment 头，浏览器会存盘）
      const w = window.open(url, "_blank");
      if (!w) {{
        alert("下载失败：" + err.message +
          "\\n\\n替代办法：点「复制原图路径」，粘到资源管理器地址栏直接打开原文件。");
      }}
    }});
}}
document.addEventListener("keydown", e => {{ if (e.key === "Escape") closeViewer(); }});
probe();
</script></body></html>"""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(doc, encoding="utf-8")
    print(f"HTML 相册已生成：{out_path}  （{len(items)} 项）")
    return str(out_path)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None, help="结果 JSON 文件")
    ap.add_argument("--paths", default=None, help="用 | 分隔的路径列表")
    ap.add_argument("--out", default=str(Path(config.INDEX_DIR) / "gallery.html"))
    ap.add_argument("--title", default="检索结果")
    ap.add_argument("--per-row", type=int, default=4)
    args = ap.parse_args()

    items = []
    if args.json:
        items = json.loads(Path(args.json).read_text(encoding="utf-8"))
    elif args.paths:
        items = [{"path": p} for p in args.paths.split("|") if p.strip()]
    else:
        print("需要 --json 或 --paths")
        return 2
    build(items, args.out, args.title, args.per_row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
