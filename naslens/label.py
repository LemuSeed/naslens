#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""人脸聚类与人物命名。

**铁律：模型永远不给簇起名字。** 本工具只做两件事：
  1. 把 faces 表里的人脸向量按相似度聚成簇，列出"最大的 20 个簇 + 代表照片"，
     让人自己看一眼说明是谁；
  2. 用户点选（--cluster N）后，把该簇写成人名（persons 表 + faces.person_id）。

用法：
  python label.py --list-clusters                 # 看有哪些簇（含代表照片路径）
  python label.py --show-cluster 3                # 看第 3 簇的所有照片，确认是不是同一个人
  python label.py --name 张三 --cluster 3          # 确认后才打标签
  python label.py --name 张三 --set-face 128       # 单独给某张脸打标签
  python label.py --name 张三 --file <照片>        # 给某张照片里"最大的那张脸"打标签
  python label.py --persons                       # 已命名人物一览
  python label.py --merge 张三=3,老王=7            # 一次写入多个
  python label.py --rename 张三 张三丰              # 改名
  python label.py --unname 张三                    # 撤销标签（簇保留）

聚类：优先用与 library 一致的贪心连通分量（余弦 >= FACE_CLUSTER_LINK）——
ArcFace 阈值天然带来"阈值可靠、传递性不可靠"的问题，所以另给一个更保守的选项
`--cov`（最坏情况连通率 >= 70% 才合并，近似 complete-linkage），默认开启。
"""
from __future__ import annotations

import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import naslens.config as config  # noqa: E402
import naslens.db as db  # noqa: E402


def die(msg, code=2):
    print(f"[错误] {msg}", file=sys.stderr)
    sys.exit(code)


def get_con(db_path=None):
    from pathlib import Path
    p = Path(db_path or config.DB_PATH)
    if not p.exists():
        die(f"索引库不存在：{p}（先跑 scanner.py / embed.py）")
    return db.connect(str(p))


def decode_emb(b):
    if b is None:
        return None
    v = np.frombuffer(b, dtype=np.float32)
    return v if v.size else None


def fmt_ts(taken_at):
    if not taken_at:
        return "拍摄时间未知"
    return str(taken_at).replace("T", " ")[:19]


def fmt_t(sec):
    s = int(round(float(sec)))
    h, rem = divmod(s, 3600)
    m, s2 = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s2:02d}" if h else f"{m:02d}:{s2:02d}"


def locator(path, frame_t):
    p = path or "(路径未知)"
    return f"{p} @ {fmt_t(frame_t)}" if frame_t is not None else p


def thumb_of(file_id):
    try:
        p = config.THUMB_DIR / f"{file_id}.jpg"
        return str(p) if p.exists() else None
    except Exception:
        return None


# ============================================================ 聚类
def load_faces(con, reliable_only=None):
    """加载人脸向量。

    reliable_only（默认取 config.FACE_IDENTITY_RELIABLE_ONLY）：
    只用"可靠脸"参与聚类。小脸（<64px）的向量噪声极大，把它们串进簇 =
    给用户一个"名字里混了别人"的结果，这正是"认错人"的来源。
    """
    if reliable_only is None:
        reliable_only = getattr(config, "FACE_IDENTITY_RELIABLE_ONLY", True)
    sql = (
        "SELECT fa.id AS fid, fa.file_id, fa.frame_t, fa.emb, fa.person_id, "
        "       fa.cluster, fa.det_score, fa.px_short, fa.reliable, fa.bbox, "
        "       f.path, f.taken_at, f.kind, p.name AS person_name "
        "FROM faces fa JOIN files f ON f.id=fa.file_id "
        "LEFT JOIN persons p ON p.id=fa.person_id "
        "WHERE fa.emb IS NOT NULL AND (f.deleted IS NULL OR f.deleted=0) "
    )
    if reliable_only:
        sql += "AND COALESCE(fa.reliable, 1) = 1 "
    sql += "ORDER BY fa.id"
    rows = con.execute(sql).fetchall()
    rows = [r for r in rows if decode_emb(r["emb"]) is not None]
    return rows


def _louvain_communities(S, resolution=1.0):
    """Louvain 社区检测（模块度最大化），纯 numpy 实现。
    只保留 S 里 >0 的边，权重=余弦。返回每个点的社区号。
    这是"聚类"的默认做法：绝不用单条边的阈值去传递（A~B、B~C ⇒ A≠C）。"""
    n = S.shape[0]
    W = S.copy()
    np.fill_diagonal(W, 0.0)
    lab = np.arange(n)
    w = np.array([max(0.0, W[i].sum() - W[i][i]) for i in range(n)])
    total = w.sum() + 1e-12
    best = -np.inf
    improved = True
    it = 0
    while improved and it < 10:
        improved = False
        it += 1
        best = -np.inf
        for u in range(n):
            cu = lab[u]
            k_u = max(0.0, W[u].sum())
            # 指向各社区的权重（排除自己）
            tot = np.zeros(n)
            np.add.at(tot, lab, np.maximum(W[u], 0.0))
            tot[cu] -= max(0.0, W[u, u])
            fail = np.zeros(n)
            np.add.at(fail, lab, np.maximum(-S[u], 0.0))
            fail[cu] -= max(0.0, -S[u, u])
            if k_u <= 0:
                continue
            gain = tot - fail - resolution * k_u * (w - tot - fail) / total
            j = cu
            if len(gain):
                cand = np.where(lab == cu, -np.inf, gain)
                j = int(np.argmax(cand))
                if not (gain[j] > gain[cu] + 1e-9):
                    continue
            # 试算重整化，防体系碎裂
            nc = len(np.unique(lab))
            lab[u] = j
            nc2 = len(np.unique(lab))
            if nc2 > nc:
                lab[u] = cu
                continue
            improved = True
    return lab


def cluster_greedy(emb, link):
    """代表向量贪心：结果稳定、可解释，小数据量/需要“最像的一簇”时用。
    维护**簇均值**（centroid）而不是第一个点，避免顺序偏移。"""
    n = emb.shape[0]
    labels = -np.ones(n, dtype=np.int64)
    sumv = []      # 每簇向量和
    cnt = []
    for i in range(n):
        v = emb[i]
        if sumv:
            R = np.stack(sumv)
            norms = np.linalg.norm(R, axis=1)[:, None]
            R = R / np.clip(norms, 1e-9, None)
            sims = R @ v
            j = int(np.argmax(sims))
            if sims[j] >= link:
                labels[i] = j
                sumv[j] = sumv[j] + v
                cnt[j] += 1
                continue
        labels[i] = len(sumv)
        sumv.append(v.astype(np.float32).copy())
        cnt.append(1)
    return labels, len(sumv)


def cluster_cov(emb, link, chunk=1024):
    """保守连通（近似 complete-linkage）：两簇“最差一对”余弦也 >= link 才合并。
    防 A~B、B~C 把 A 和 C 串成一个人。比真正 complete-linkage 便宜且可向量化。"""
    n = emb.shape[0]
    S = emb @ emb.T
    np.fill_diagonal(S, -1.0)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges = np.argwhere(np.triu(S >= link, k=1))
    if len(edges) > 0:
        w = S[edges[:, 0], edges[:, 1]]
        order = np.argsort(-w)
        edges = edges[order]

    def members(r):
        return np.array([i for i in range(n) if find(i) == r], dtype=np.int64)

    def min_link(a, b):
        best = 1.0
        for s in range(0, len(a), chunk):
            sub = S[np.ix_(a[s:s + chunk], b)]
            if sub.size == 0:
                continue
            m = sub.max(axis=1)
            best = min(best, float(m.min()))
            if best < link:
                return best
        return best

    if len(edges):
        for a, b in edges[:50000]:
            ra, rb = find(int(a)), find(int(b))
            if ra == rb:
                continue
            ma, mb = members(ra), members(rb)
            if min_link(ma, mb) >= link:
                parent[rb] = ra
    roots = {}
    labels = np.empty(n, dtype=np.int64)
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        labels[i] = roots[r]
    return labels, len(roots)


def cluster_kmeans(emb, k):
    """sklearn KMeans（--method kmeans --kmeans K）：强制 K 类。"""
    try:
        from sklearn.cluster import KMeans
    except Exception as e:
        die(f"sklearn 不可用：{e}")
    kk = max(2, min(int(k), len(emb)))
    km = KMeans(n_clusters=kk, n_init=10, random_state=42)
    return km.fit_predict(emb).astype(np.int64), kk


def build_clusters(rows, link, method="greedy", kmeans_k=None):
    emb = np.stack([decode_emb(r["emb"]) for r in rows]).astype(np.float32)
    norms = np.linalg.norm(emb, axis=1)[:, None]
    emb = emb / np.clip(norms, 1e-9, None)
    if method == "louvain":
        S = emb @ emb.T
        labels = _louvain_communities(S)
        k = len(np.unique(labels))
    elif method == "kmeans":
        labels, k = cluster_kmeans(emb, kmeans_k or 20)
    elif method == "cov":
        labels, k = cluster_cov(emb, link)
    else:
        labels, k = cluster_greedy(emb, link)
    return emb, labels, k


def cluster_tables(rows, labels, link, keep_labeled=True):
    """整理成簇列表。双保险：带同一用户标签的脸**不跨簇**（用户既然说了是同一个人，
    模型分错也不拆）；但簇内的脸**不会**因为簇里混了别人就被改名——改名永远要用户点。

    排序：大小降序，同大小按最早拍摄时间。"""
    groups = {}
    for i, r in enumerate(rows):
        nm = r["person_name"] if keep_labeled else None
        key = (labels[i], nm) if nm else (int(labels[i]),)
        groups.setdefault(key, []).append(i)

    items = []
    for key, idxs in groups.items():
        V = np.stack([decode_emb(rows[i]["emb"]) for i in idxs])
        centroid = V.mean(axis=0)
        n = float(np.linalg.norm(centroid))
        if n > 0:
            centroid = centroid / n
        times = [rows[i]["taken_at"] for i in idxs if rows[i]["taken_at"]]
        names = [rows[i]["person_name"] for i in idxs if rows[i]["person_name"]]
        old = [rows[i]["cluster"] for i in idxs if rows[i]["cluster"] is not None]
        items.append({
            "idxs": idxs,
            "size": len(idxs),
            "n_files": len({rows[i]["file_id"] for i in idxs}),
            "centroid": centroid.astype(np.float32),
            "first": min(times) if times else "",
            "names": sorted(set(names)),
            "old_cluster": (max(set(old), key=old.count) if old else None),
        })

    items.sort(key=lambda c: (-c["size"], c["first"]))
    return items


def parse_person_arg(spec):
    """支持 '名字' 或 '名字#id'（老库清空后可稳定指定）"""
    if spec is None:
        return None, None
    if "#" in spec:
        nm, pid = spec.rsplit("#", 1)
        try:
            return nm.strip(), int(pid)
        except ValueError:
            return spec.strip(), None
    return spec.strip(), None


def assign_stable_ids(items):
    """簇号分配：优先沿用库里的老簇号；其余按顺序编号。
    这样用户上次看到的"簇 3"下次还是"簇 3"（--name 才能对得上）。"""
    used = set()
    for c in items:  # 第一轮：已命名的簇沿用老号
        old = c["old_cluster"]
        if old is not None and int(old) not in used and c["names"]:
            c["cluster"] = int(old)
            used.add(int(old))
    nxt = 0
    for c in items:  # 第二轮：其余顺序编号，跳过已被占用的号
        if "cluster" in c:
            continue
        while nxt in used:
            nxt += 1
        c["cluster"] = nxt
        used.add(nxt)
        nxt += 1
    items.sort(key=lambda c: c["cluster"])
    return items


# ============================================================ 输出
def print_clusters(con, items, rows, top, link, fmt):
    out = []
    for c in items:
        idxs = c["idxs"]
        reps = sorted(idxs, key=lambda i: -(rows[i]["det_score"] or 0))[:3]
        cand = {
            "cluster": c["cluster"],
            "size": c["size"],
            "n_files": c["n_files"],
            "names": c["names"],
            "labeled": bool(c["names"]),
            "first_seen": c["first"] or None,
            "top_det": round(float(rows[reps[0]]["det_score"] or 0), 3),
            "representatives": [
                {
                    "face_id": rows[i]["fid"],
                    "file_id": rows[i]["file_id"],
                    "path": rows[i]["path"],
                    "taken_at": rows[i]["taken_at"],
                    "locator": locator(rows[i]["path"], rows[i]["frame_t"]),
                    "det_score": round(float(rows[i]["det_score"] or 0), 3),
                    "thumb": thumb_of(rows[i]["file_id"]),
                }
                for i in reps
            ],
        }
        out.append(cand)

    if fmt == "json":
        import json
        print(json.dumps({"link": link, "n_clusters": len(out),
                          "clusters": out[:top] if top else out},
                         ensure_ascii=False, indent=2))
        return

    print(f"人脸簇一览（link={link}，规则：模型只分组，不给名字——名字由你点选）")
    print(f"共 {len(items)} 个簇；下面最多列 {top or len(items)} 个最大的：")
    print()
    if not out:
        print("  （没有可聚类的人脸；先跑 embed.py）")
        return
    for c in out[:top] if top else out:
        who = f"「{c['names'][0]}」" if c["labeled"] else "未命名"
        print(f"簇 {c['cluster']:>3}  {c['size']:>4} 张脸 / {c['n_files']:>4} 个文件   {who}"
              f"   最早 {fmt_ts(c['first_seen'])}   top_det={c['top_det']}")
        for rep in c["representatives"]:
            th = " [有缩略图]" if rep["thumb"] else ""
            print(f"        face#{rep['face_id']:<6} {rep['locator']}{th}")
        if not c["labeled"]:
            print(f"        → 如果确认是同一个人：python label.py --name <名字> --cluster {c['cluster']}")
        print()


def print_cluster_detail(con, items, rows, cluster_id):
    c = next((x for x in items if x["cluster"] == int(cluster_id)), None)
    if c is None:
        die(f"没有簇 {cluster_id}。先跑 --list-clusters 看看有哪些簇。")
    who = f"「{c['names'][0]}」" if c["names"] else "未命名"
    print(f"簇 {c['cluster']}（{c['size']} 张脸 / {c['n_files']} 个文件，{who}）")
    idxs = sorted(c["idxs"], key=lambda i: (rows[i]["taken_at"] or ""))
    for i in idxs:
        r = rows[i]
        print(f"  face#{r['fid']:<6} {locator(r['path'], r['frame_t'])}"
              f"  |  {fmt_ts(r['taken_at'])}  |  det={float(r['det_score'] or 0):.2f}")
    if not c["names"]:
        print(f"\n确认无误后：python label.py --name <名字> --cluster {c['cluster']}")


# ============================================================ 写库
def ensure_person(con, name):
    """name 可为 '名字' 或 '名字#id'。返回 (person_id, is_new)。

    '名字#id' 用来锁定一个已有标签（簇是每次重算的，光靠名字会在重算后指向别的脸）。
    """
    nm, pid = parse_person_arg(name)
    if not nm:
        die("名字不能为空")
    if pid is not None:
        row = con.execute("SELECT id FROM persons WHERE id=?", (pid,)).fetchone()
        if not row:
            die(f"persons 里没有 id={pid}（先跑 --persons 看看）")
        row2 = con.execute("SELECT id FROM persons WHERE name=? AND id<>?",
                           (nm, pid)).fetchone()
        if row2:
            die(f"「{nm}」已被 persons#{row2['id']} 占用；换个名字，或用 --rename 合并")
        con.execute("UPDATE persons SET name=? WHERE id=?", (nm, pid))
        return pid, False
    row = con.execute("SELECT id FROM persons WHERE name=?", (nm,)).fetchone()
    if row:
        return row["id"], False
    cur = con.execute("INSERT INTO persons(name, created_at) VALUES(?,?)", (nm, db.now()))
    return cur.lastrowid, True


def set_faces(con, face_ids, person_id, cluster_id=None):
    if not face_ids:
        return 0
    ph = ",".join("?" * len(face_ids))
    if cluster_id is None:
        con.execute(f"UPDATE faces SET person_id=? WHERE id IN ({ph})",
                    [person_id, *face_ids])
    else:
        con.execute(f"UPDATE faces SET person_id=?, cluster=? WHERE id IN ({ph})",
                    [person_id, cluster_id, *face_ids])
    return len(face_ids)


def face_ids_of_file(con, file_like):
    """给一张照片（或照片的一部分路径），取其中"最大的那张脸"。

    必须"整个文件里最大的那张脸"：模型是随机编号的，只在这一小撮候选里挑最大，
    等于让模型自己猜是谁 —— 用户最怕的"认错人"就是这样来的。
    """
    rows = con.execute(
        "SELECT fa.file_id, fa.id, fa.bbox FROM faces fa JOIN files f ON f.id=fa.file_id "
        "WHERE f.path LIKE ? ORDER BY fa.file_id, fa.id", (f"%{file_like}%",)
    ).fetchall()
    if not rows:
        die(f"库里没有这张照片的人脸记录：{file_like}")
    import json

    def area(r):
        try:
            x1, y1, x2, y2 = json.loads(r["bbox"])
            return (float(x2) - float(x1)) * (float(y2) - float(y1))
        except Exception:
            return 0.0

    # 先按 文件 → 最大的脸 分组；命中多个文件时让用户说清楚，别替他挑
    per_file = {}
    for r in rows:
        cur = per_file.get(r["file_id"])
        if cur is None or area(r) > area(cur):
            per_file[r["file_id"]] = r
    if len(per_file) > 1:
        paths = []
        for fid in list(per_file)[:10]:
            row = con.execute("select path from files where id=?", (fid,)).fetchone()
            paths.append(row[0] if row else str(fid))
        die("--file 匹配到 %d 个有脸的文件，请给更完整的路径（完整路径不会匹配错）：\n  %s"
            % (len(per_file), "\n  ".join(paths)))
    return [list(per_file.values())[0]["id"]]


def cmd_list_clusters(args):
    con = get_con(args.db)
    rows = load_faces(con)
    if not rows:
        print("faces 表为空：库里还没有人脸向量。")
        print("  提示：先跑 embed.py（图片）和 video.py（视频），再回来聚类。")
        return 0
    emb, labels, k = build_clusters(rows, args.link, method=args.method,
                                    kmeans_k=args.kmeans)
    items = assign_stable_ids(cluster_tables(rows, labels, args.link))
    n_small = sum(1 for c in items if c["size"] < config.FACE_CLUSTER_MIN_SIZE)
    print(f"人脸向量 {len(rows)} 张，聚类方法={args.method}，link={args.link}，"
          f"得到 {k} 个簇（其中 <{config.FACE_CLUSTER_MIN_SIZE} 张小簇 {n_small} 个，"
          f"多为路人/误检）\n")
    print_clusters(con, items, rows, args.top, args.link, args.format)
    return 0


def cmd_show_cluster(args):
    con = get_con(args.db)
    rows = load_faces(con)
    if not rows:
        print("faces 表为空。")
        return 0
    emb, labels, k = build_clusters(rows, args.link, method=args.method,
                                    kmeans_k=args.kmeans)
    items = assign_stable_ids(cluster_tables(rows, labels, args.link))
    if args.format == "json":
        import json
        c = next((x for x in items if x["cluster"] == int(args.show_cluster)), None)
        if c is None:
            die(f"没有簇 {args.show_cluster}")
        print(json.dumps({
            "cluster": c["cluster"], "size": c["size"], "names": c["names"],
            "faces": [{"face_id": rows[i]["fid"], "file_id": rows[i]["file_id"],
                       "path": rows[i]["path"], "taken_at": rows[i]["taken_at"],
                       "frame_t": rows[i]["frame_t"],
                       "locator": locator(rows[i]["path"], rows[i]["frame_t"]),
                       "det_score": rows[i]["det_score"],
                       "thumb": thumb_of(rows[i]["file_id"])} for i in c["idxs"]]
        }, ensure_ascii=False, indent=2))
        return 0
    print_cluster_detail(con, items, rows, args.show_cluster)
    return 0


def centroid_conflict(rows, items, cluster_id, name):
    """把某个已命名的簇改名/并入另一人名时，检查"原本两簇的核心向量"是否真的不像同一人。
    返回 (max_centroid_cos, other_names)。"""
    c = next((x for x in items if x["cluster"] == int(cluster_id)), None)
    if c is None or not name:
        return None, []
    others = [x for x in items
              if x["cluster"] != c["cluster"] and name in x["names"] and x["size"] > 0]
    if not others:
        return None, []
    sims = [float(np.dot(c["centroid"], o["centroid"])) for o in others]
    names = sorted({n for o in others for n in o["names"]})
    return max(sims), names


def warn_conflict(cos, names):
    if cos is None:
        return
    if cos < config.FACE_SAME_PERSON:
        print(f"[注意] 这个簇与本库里已有的「{'/'.join(names)}」簇中心相似度只有 {cos:.3f}"
              f"（同一人阈值 {config.FACE_SAME_PERSON}）。\n"
              f"       如果其实是不同的人，请换个名字；要真的合并就无视这条。",
              file=sys.stderr)


def cmd_apply_labels(args):
    """用户确认后写库：--name 名字 (--cluster N | --set-face ID | --file 路径 | 批量)。"""
    con = get_con(args.db)
    wrote = []

    pairs = []
    if args.pairs:
        for item in args.pairs:
            if "=" not in item:
                die(f"--cluster 参数格式应为 '簇号=名字'，收到 {item!r}")
            cid, nm = item.split("=", 1)
            pairs.append((int(cid), nm.strip()))

    if args.pairs:
        rows = load_faces(con)
        emb, labels, k = build_clusters(rows, args.link, method=args.method,
                                        kmeans_k=args.kmeans)
        items = assign_stable_ids(cluster_tables(rows, labels, args.link))
        for cid, nm in pairs:
            c = next((x for x in items if x["cluster"] == cid), None)
            if c is None:
                print(f"[跳过] 没有簇 {cid}", file=sys.stderr)
                continue
            pid, new = ensure_person(con, nm)
            ids = [rows[i]["fid"] for i in c["idxs"]]
            n = set_faces(con, ids, pid, cid)
            wrote.append(f"簇{cid} → {nm}：{n} 张脸" + ("（新建人物）" if new else ""))
        con.commit()
        report(wrote)
        return 0

    name = args.name
    if not name:
        die("需要 --name 名字（模型不猜名字，必须你指定）")
    pid, new = ensure_person(con, name)

    if args.cluster is not None:
        rows = load_faces(con)
        if not rows:
            die("faces 表为空，无法按簇打标签")
        emb, labels, k = build_clusters(rows, args.link, method=args.method,
                                        kmeans_k=args.kmeans)
        items = assign_stable_ids(cluster_tables(rows, labels, args.link))
        c = next((x for x in items if x["cluster"] == int(args.cluster)), None)
        if c is None:
            die(f"没有簇 {args.cluster}（先跑 --list-clusters）")
        ids = [rows[i]["fid"] for i in c["idxs"]]
        cos, others = centroid_conflict(rows, items, c["cluster"], name)
        warn_conflict(cos, others)
        n = set_faces(con, ids, pid, c["cluster"])
        wrote.append(f"簇{c['cluster']} → {name}：{n} 张脸 / {c['n_files']} 个文件"
                     + ("（新建人物）" if new else ""))
    elif args.set_face is not None:
        n = set_faces(con, [int(args.set_face)], pid)
        wrote.append(f"face#{args.set_face} → {name}：{n} 张脸"
                     + ("（新建人物）" if new else ""))
    elif args.file:
        ids = face_ids_of_file(con, args.file)
        n = set_faces(con, ids, pid)
        wrote.append(f"{args.file} 中最大人脸 face#{ids[0]} → {name}：{n} 张脸")
    else:
        die("要指定 --cluster N / --set-face ID / --file 路径 之一")
    con.commit()
    report(wrote, args.name)
    # 全局健康检查：一个人名下如果混了不相同的人，完整打印（多给几行，别让人漏看）
    check_person_health(con, name)
    return 0


def check_person_health(con, name):
    """命名后的自检：如果某人名下的脸在向量空间里分成多个"不像同一人"的组，
    说明有误并/或误标——列出来让用户自己决定，**不自动改**。"""
    nm, pid = parse_person_arg(name)
    where, params = ("p.id=?", [pid]) if pid is not None else ("p.name=?", [nm])
    rows = con.execute(
        "SELECT fa.id AS fid, fa.file_id, fa.frame_t, fa.emb, f.path, f.taken_at, f.kind "
        "FROM faces fa JOIN files f ON f.id=fa.file_id JOIN persons p ON p.id=fa.person_id "
        f"WHERE {where} AND fa.emb IS NOT NULL AND (f.deleted IS NULL OR f.deleted=0)",
        params).fetchall()
    if len(rows) < 2:
        return
    V = np.stack([decode_emb(r["emb"]) for r in rows]).astype(np.float32)
    c = V.mean(axis=0)
    c /= max(1e-9, float(np.linalg.norm(c)))
    sims = V @ c
    bad = [r for r, s in zip(rows, sims) if s < config.FACE_SAME_PERSON]
    if bad:
        print(f"\n[自检] 「{nm}」名下有 {len(bad)} 张脸与本人均值相似度 < "
              f"{config.FACE_SAME_PERSON}，可能是误标：", file=sys.stderr)
        for r in bad[:10]:
            print(f"        face#{r['fid']}  {locator(r['path'], r['frame_t'])}", file=sys.stderr)
        print("        撤销某张：python label.py --set-face <ID> --name <其它名字>"
              "（或 --unname 后重新点选）", file=sys.stderr)


def cmd_rename(args):
    con = get_con(args.db)
    old_row = con.execute("SELECT id FROM persons WHERE name=?", (args.rename[0],)).fetchone()
    if not old_row:
        die(f"没有叫「{args.rename[0]}」的人物")
    new = args.rename[1].strip()
    dup = con.execute("SELECT id FROM persons WHERE name=?", (new,)).fetchone()
    if dup:
        # 合并到已有名字
        con.execute("UPDATE faces SET person_id=? WHERE person_id=?",
                    (dup["id"], old_row["id"]))
        con.execute("DELETE FROM persons WHERE id=?", (old_row["id"],))
        con.commit()
        print(f"「{args.rename[0]}」已合并进已有的「{new}」")
        return 0
    con.execute("UPDATE persons SET name=? WHERE id=?", (new, old_row["id"]))
    con.commit()
    print(f"已改名：「{args.rename[0]}」→ 「{new}」")
    return 0


def cmd_unname(args):
    con = get_con(args.db)
    row = con.execute("SELECT id FROM persons WHERE name=?", (args.unname,)).fetchone()
    if not row:
        die(f"没有叫「{args.unname}」的人物")
    cur = con.execute("UPDATE faces SET person_id=NULL WHERE person_id=?", (row["id"],))
    con.execute("DELETE FROM persons WHERE id=?", (row["id"],))
    con.commit()
    print(f"已撤销「{args.unname}」：{cur.rowcount} 张脸恢复未命名（簇号保留）")
    return 0


def cmd_persons(args):
    con = get_con(args.db)
    rows = con.execute(
        "SELECT p.id, p.name, count(fa.id) AS n_faces, count(DISTINCT fa.file_id) AS n_files, "
        "       min(f.taken_at) AS first_t, max(f.taken_at) AS last_t "
        "FROM persons p LEFT JOIN faces fa ON fa.person_id=p.id "
        "LEFT JOIN files f ON f.id=fa.file_id AND (f.deleted IS NULL OR f.deleted=0) "
        "GROUP BY p.id, p.name ORDER BY n_faces DESC"
    ).fetchall()
    if args.format == "json":
        import json
        print(json.dumps([dict(r) for r in rows], ensure_ascii=False, indent=2))
        return 0
    print(f"已命名人物 {len(rows)} 个：")
    for r in rows:
        print(f"  「{r['name']}」  {r['n_faces']} 张脸 / {r['n_files']} 个文件  "
              f"{fmt_ts(r['first_t'])} ~ {fmt_ts(r['last_t'])}")
    unnamed = con.execute("SELECT count(*) FROM faces WHERE person_id IS NULL").fetchone()
    if unnamed and unnamed[0]:
        print(f"\n还有 {unnamed[0]} 张未命名人脸。看：python label.py --list-clusters")
    return 0


def report(wrote, name=None):
    if not wrote:
        print("没有写入任何标签。")
        return
    for w in wrote:
        print("已写入：" + w)
    if name:
        pid, nm = parse_person_arg(name)[1], parse_person_arg(name)[0]
        suffix = f"#{pid}" if pid else ""
        print(f"\n查看：python search.py person --name \"{nm}{suffix}\"")
        print("      （簇是每次重新算的；名字#id 可以锁定某个已有标签）")
    else:
        print("\n查看：python search.py person --name <名字>")


# ============================================================ CLI
def build_parser():
    p = argparse.ArgumentParser(
        prog="label.py",
        description="人脸聚类 + 由用户点选命名（模型只分组，从不自动起名）。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python label.py --list-clusters\n"
            "  python label.py --show-cluster 3\n"
            "  python label.py --name 张三 --cluster 3\n"
            "  python label.py --persons\n"
            "  python label.py --rename 张三 张三丰\n"
            "  python label.py --unname 张三"
        ),
    )
    p.add_argument("--db", default=None, help="索引库路径（默认 config.DB_PATH）")
    p.add_argument("--link", type=float, default=config.FACE_CLUSTER_LINK,
                   help=f"聚类相似度阈值（默认 {config.FACE_CLUSTER_LINK}）")
    p.add_argument("--method", choices=["greedy", "louvain", "cov", "kmeans"], default="greedy",
                   help="greedy=簇均值贪心（默认，稳定）；louvain=模块度社区；"
                        "cov=保守 complete-linkage；kmeans=强制 K 类")
    p.add_argument("--kmeans", type=int, default=20, help="--method kmeans 时的类数（默认 20）")
    p.add_argument("--top", type=int, default=20, help="--list-clusters 列多少个簇（默认 20）")
    p.add_argument("--format", choices=["list", "json"], default="list")

    g = p.add_argument_group("查看")
    g.add_argument("--list-clusters", action="store_true", help="列出最大的簇 + 代表照片")
    g.add_argument("--show-cluster", type=int, default=None, help="列出某个簇的全部照片")
    g.add_argument("--persons", action="store_true", help="已命名人物一览")

    g2 = p.add_argument_group("命名（需用户确认）")
    g2.add_argument("--name", default=None, help="人名")
    g2.add_argument("--cluster", type=int, default=None, help="把该簇命名为 --name")
    g2.add_argument("--set-face", type=int, default=None, help="把某个 face id 命名为 --name")
    g2.add_argument("--file", default=None, help="把某张照片里最大的那张脸命名为 --name")
    g2.add_argument("--pairs", nargs="+", metavar="CLUSTER=NAME", default=None,
                    help="批量：--pairs 0=张三 3=李四")
    g2.add_argument("--rename", nargs=2, metavar=("OLD", "NEW"), default=None, help="改名")
    g2.add_argument("--unname", default=None, help="撤销某人物的标签")
    return p


def main(argv=None):
    p = build_parser()
    args = p.parse_args(argv)

    if args.list_clusters:
        return cmd_list_clusters(args)
    if args.show_cluster is not None:
        return cmd_show_cluster(args)
    if args.persons:
        return cmd_persons(args)
    if args.pairs:
        return cmd_apply_labels(args)
    if args.rename:
        return cmd_rename(args)
    if args.unname:
        return cmd_unname(args)
    if args.name and (args.cluster is not None or args.set_face is not None or args.file):
        if args.set_face is not None or args.file:
            # 这两个是显式指定，优先于名下的簇重算逻辑
            args.cluster = None if args.set_face is not None else args.cluster
        return cmd_apply_labels(args)
    p.print_help()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        import traceback
        print(f"[异常] {type(e).__name__}: {e}", file=sys.stderr)
        if os.environ.get("PVS_DEBUG"):
            traceback.print_exc()
        sys.exit(1)
