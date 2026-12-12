#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""扫描器：NAS 目录遍历 + 增量变更判定（sha1 身份 / 移动跟随 / 软删除）。

设计铁律（用户反复强调）：
- 文件身份 = sha1，path 只是"地址"。移动/改名/整理相册 → 只改 path，不重算人脸/CLIP 向量。
- sha1 相同但 mtime 变了（同步工具改写时间戳）→ 仍算"跟随"，只更新时间戳。
- sha1 变了（同名覆盖）→ 先删除该 file_id 的 faces/embeddings/transcripts/segments，
  再标记 status='new'、indexed_at=NULL 交给下游重建。
- 软删除：本轮没见到的 path miss_count+1，连续 2 次没见到才 deleted=1（防 NAS 掉线清空索引）。
- 索引库绝不写 NAS：只写 config.INDEX_DIR 下的 photo.db。

用法：
    python scanner.py --dry-run                 # 只统计不写库
    python scanner.py --limit 50                # 只处理按 path 排序的前 50 个（快速试跑）
    python scanner.py                           # 全量
"""
import argparse
import hashlib
import os
import sqlite3
import sys
import time
from pathlib import Path

# Windows 控制台中文
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # 老版本 / 已重定向的特殊环境
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
import naslens.config as config  # noqa: E402
import naslens.db as db  # noqa: E402

ALL_EXTS = set(config.IMAGE_EXTS) | set(config.RAW_EXTS) | set(config.VIDEO_EXTS)
VIDEO_ONLY = set(config.VIDEO_EXTS)
SKIP_DIRS = set(config.SKIP_DIRS)
DEFAULT_ROOT = config.DEFAULT_ROOTS[0]

CHUNK = 1 << 20          # sha1 读块 1 MiB
COMMIT_EVERY = 500       # 批量提交
PROGRESS_EVERY = 200     # 进度打印


# --------------------------------------------------------------------------
# 遍历
# --------------------------------------------------------------------------
def classify(ext: str) -> str:
    return "video" if ext in VIDEO_ONLY else "image"


def walk(root: Path):
    """递归列出候选媒体文件，跳过 SKIP_DIRS。返回 (path_str, stat) 列表。"""
    out = []
    root_s = str(root)
    for dirpath, dirnames, filenames in os.walk(root_s):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in ALL_EXTS:
                continue
            fp = os.path.join(dirpath, fn)
            try:
                st = os.stat(fp)
            except OSError as e:
                print(f"[warn] stat 失败，跳过: {fp} ({e})", file=sys.stderr)
                continue
            out.append((fp, st))
    return out


def sha1_of(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------
# 纯统计（dry-run）—— 与 apply_diff 共用同一判定函数，保证预览 = 实际
# --------------------------------------------------------------------------
class Counter:
    def __init__(self):
        self.scanned = 0
        self.new = 0          # 库里没有 → 新文件
        self.moved = 0        # 新 path，但 sha1 已在库里（移动或副本）
        self.changed = 0      # 同 path，内容被替换（sha1 变了）
        self.touched = 0      # 同 path，sha1 未变，仅 mtime/size 变化
        self.missing = 0      # 库里在、本轮没见到
        self.unchanged = 0    # 无变化
        self.soft_deleted = 0  # 本轮因 miss_count>=2 正式置 deleted=1

    def as_dict(self):
        return dict(
            scanned=self.scanned, new=self.new, moved=self.moved,
            changed=self.changed, touched=self.touched, missing=self.missing,
            unchanged=self.unchanged, soft_deleted=self.soft_deleted,
        )


def scan(root: Path, limit=None, dry_run=False, con=None, db_path=None):
    """遍历 + 增量判定。dry_run=True 时不写库。返回 (Counter, details)。"""
    started = time.time()
    root_s = str(root)
    cnt = Counter()
    details = {"new": [], "moved": [], "changed": [], "touched": [],
               "missing": [], "soft_deleted": []}

    files = walk(root)
    # 稳定排序：--limit 多次运行必须看到同一批文件（幂等的前提）
    files.sort(key=lambda x: x[0].lower())
    total_on_disk = len(files)
    rank = {fp.lower(): i for i, (fp, _st) in enumerate(files)}
    truncated = False
    n_limit = total_on_disk
    if limit and limit < total_on_disk:
        n_limit = limit
        files = files[:limit]
        truncated = True

    if con is None:
        con = db.init(db_path)

    # 预载库内现有记录（path → row）
    existing = {r["path"]: r for r in con.execute(
        "SELECT id, path, relpath, size, mtime, sha1, kind, status,"
        " indexed_at, miss_count, deleted FROM files")}
    # sha1 → 一条已 done 的记录（用于移动跟随 / 副本判定）
    # 注意：不能优先取 deleted=1 的记录 —— 否则"删了副本 A、留下 B"之后，
    # 再次复制出 A 时会被判成"移动"并继承 A 的 status，而 A 的向量早已被清掉，
    # 结果这条记录永远不会被 embed.py 选中（永久无向量、又显示 done）。
    sha1_owner = {}
    for r in con.execute(
            "SELECT id, path, sha1, status, indexed_at, mtime FROM files"
            " WHERE sha1 IS NOT NULL ORDER BY deleted ASC, id ASC"):
        if r["sha1"] not in sha1_owner:
            sha1_owner[r["sha1"]] = r

    seen_paths = set()
    pending = 0   # 已产生写操作、未提交计数

    def commit_if_needed():
        nonlocal pending
        if not dry_run and pending >= COMMIT_EVERY:
            con.commit()
            pending = 0

    for i, (fp, st) in enumerate(files, 1):
        cnt.scanned += 1
        seen_paths.add(fp)
        row = existing.get(fp)
        size = int(st.st_size)
        mtime = float(st.st_mtime)
        ext = os.path.splitext(fp)[1].lower()
        kind = classify(ext)
        now = db.now()

        # ---- 情况 A：库里有这个 path ----
        if row is not None:
            same_stamp = (row["size"] == size
                          and row["mtime"] is not None
                          and abs(row["mtime"] - mtime) < 1e-6)
            if same_stamp and row["sha1"]:
                cnt.unchanged += 1
                if not dry_run and (row["miss_count"] or row["deleted"]):
                    con.execute(
                        "UPDATE files SET miss_count=0, deleted=0, updated_at=?"
                        " WHERE id=?", (now, row["id"]))
                    pending += 1
                commit_if_needed()
                if i % PROGRESS_EVERY == 0:
                    _progress(i, len(files), cnt)
                continue

            sha1 = sha1_of(fp)
            if sha1 == row["sha1"]:
                # 时间戳/大小变化但内容没变 → 跟随，不动 taken_at / 向量
                cnt.touched += 1
                details["touched"].append(fp)
                if not dry_run:
                    con.execute(
                        "UPDATE files SET size=?, mtime=?, miss_count=0, deleted=0,"
                        " updated_at=? WHERE id=?", (size, mtime, now, row["id"]))
                    pending += 1
            else:
                # 同名覆盖 → 内容被替换，必须删旧语义数据并重新索引
                cnt.changed += 1
                details["changed"].append(fp)
                if not dry_run:
                    purge_semantics(con, row["id"])
                    con.execute(
                        "UPDATE files SET size=?, mtime=?, sha1=?, kind=?,"
                        " taken_at=NULL, taken_src=NULL, gps_lat=NULL, gps_lon=NULL,"
                        " camera_make=NULL, camera_model=NULL, width=NULL, height=NULL,"
                        " duration=NULL, status='new', indexed_at=NULL, err=NULL,"
                        " miss_count=0, deleted=0, updated_at=? WHERE id=?",
                        (size, mtime, sha1, kind, now, row["id"]))
                    pending += 1
                    sha1_owner.pop(row["sha1"], None)
                    sha1_owner[sha1] = {"id": row["id"], "path": fp, "sha1": sha1,
                                        "status": "new", "indexed_at": None,
                                        "mtime": mtime}
            commit_if_needed()
            if i % PROGRESS_EVERY == 0:
                _progress(i, len(files), cnt)
            continue

        # ---- 情况 B：库里没有这个 path ----
        sha1 = sha1_of(fp)
        owner = sha1_owner.get(sha1)
        if owner is not None and owner["path"] != fp:
            # 同 sha1 已在别处存在 → 移动 / 副本：插新记录，继承 indexed_at 不重算
            cnt.moved += 1
            details["moved"].append(fp)
            if not dry_run:
                _insert_moved(con, root_s, fp, size, mtime, sha1, kind, owner, now)
                pending += 1
        else:
            cnt.new += 1
            details["new"].append(fp)
            if not dry_run:
                con.execute(
                    "INSERT INTO files (root, path, relpath, name, ext, size, mtime,"
                    " sha1, kind, miss_count, deleted, status, created_at, updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,0,0,'new',?,?)"
                    " ON CONFLICT(path) DO NOTHING",
                    (root_s, fp, _rel(fp, root_s), os.path.basename(fp), ext,
                     size, mtime, sha1, kind, now, now))
                pending += 1
                if not dry_run:
                    sha1_owner.setdefault(sha1, {"id": None, "path": fp, "sha1": sha1,
                                                 "status": "new", "indexed_at": None,
                                                 "mtime": mtime})
        commit_if_needed()
        if i % PROGRESS_EVERY == 0:
            _progress(i, len(files), cnt)

    # ---- 缺失 / 软删除 ----
    # 局部扫描（--limit / 子目录 root）时，本轮没遍历到的范围绝不能算"缺失"，
    # 否则 NAS 掉线或部分扫描会把索引误清空。判定规则：
    #   1) 记录必须在本 root 之下（大小写不敏感前缀）；
    #   2) 被 --limit 截断时，只有"排序位置 < 本次 limit"的已知 path 才算本轮考察过
    #      （--limit 1 时一条也不算缺失）；在盘上仍存在但因 limit 没轮到的 path 不算缺失。
    root_lower = root_s.rstrip("\\/").lower() + "\\"

    # ---- NAS 掉线保护（硬约束：nas-offline 不能清空索引）----
    # 本 root 下有记录、但本轮在盘上一个媒体文件都没看到（目录列表是空的/被截断）
    # 说明多半是挂载失败、权限掉了或盘符未就绪 —— 这时绝不能把 miss_count+1。
    # 空目录是"本轮没有信息"，不是"文件被删"。
    in_scope = [p for p in existing if p.lower().startswith(root_lower)]
    if total_on_disk == 0 and in_scope:
        print(f"[跳过缺失判定] {root_s} 上本轮一个媒体文件都没看到，但库里有 "
              f"{len(in_scope)} 条记录 —— 疑似 NAS 掉线/权限异常，本轮不累计 miss_count。",
              file=sys.stderr)
        in_scope = []

    for p, row in existing.items():
        if p in seen_paths:
            continue
        pl = p.lower()
        if not pl.startswith(root_lower):
            continue  # 不属于本次扫描范围
        if p not in in_scope:
            continue  # NAS 掉线保护已跳过
        if truncated:
            r = rank.get(pl)
            if r is None or r >= n_limit:
                continue  # 本轮 --limit 根本没轮到它
        cnt.missing += 1
        details["missing"].append(p)
        new_miss = (row["miss_count"] or 0) + 1
        will_delete = 1 if new_miss >= 2 else 0
        if will_delete and not row["deleted"]:
            cnt.soft_deleted += 1
            details["soft_deleted"].append(p)
        if not dry_run:
            con.execute(
                "UPDATE files SET miss_count=?, deleted=?, updated_at=? WHERE id=?",
                (new_miss, will_delete, db.now(), row["id"]))

    if not dry_run:
        con.commit()
        con.execute(
            "INSERT INTO scan_log (started_at, ended_at, root, n_scanned, n_new,"
            " n_moved, n_changed, n_missing, note) VALUES (?,?,?,?,?,?,?,?,?)",
            (started, db.now(), root_s, cnt.scanned, cnt.new, cnt.moved,
             cnt.changed, cnt.missing,
             ("dry-run? no; limit=%s; touched=%d; soft_deleted=%d; unchanged=%d"
              % (limit, cnt.touched, cnt.soft_deleted, cnt.unchanged))
             if not dry_run else "dry-run"))
        con.commit()

    cnt.elapsed = time.time() - started
    cnt.total_on_disk = total_on_disk
    cnt.processed = len(files)
    return cnt, details


def _rel(fp: str, root_s: str) -> str:
    try:
        return str(Path(fp).relative_to(Path(root_s)))
    except ValueError:
        return fp


def _progress(i, n, cnt):
    print(f"[进度] {i}/{n}  新={cnt.new} 移动={cnt.moved} 变化={cnt.changed}"
          f" 时间戳={cnt.touched}", file=sys.stderr, flush=True)


def purge_semantics(con, file_id):
    """内容被替换：删掉旧 file_id 的全部语义数据（向量/人脸/字幕/分段）。"""
    for tbl in ("faces", "embeddings", "transcripts", "segments"):
        con.execute(f"DELETE FROM {tbl} WHERE file_id=?", (file_id,))


def _insert_moved(con, root_s, fp, size, mtime, sha1, kind, owner, now, rel=None):
    """移动/副本：插一条新记录，sha1 相同；status/indexed_at 继承原记录，不重算向量。

    语义数据（faces / embeddings / transcripts / segments）**不克隆**——它们是
    内容级资产，按 sha1 共享。同一 sha1 有多份副本时若各克隆一份：
      - 人脸库会按副本数量翻倍，聚类会把同一个人拆成多个簇（用户最怕这个）；
      - 检索结果会出现同一张照片几十次。
    所以这里只给新 path 打 status='done' + indexed_at 标记"已完成"，检索时按 sha1 归并，
    取该 sha1 任意一条有向量的记录即可。
    """
    src_status = owner["status"] if owner["status"] else "new"
    src_indexed = owner["indexed_at"]
    status = "done" if (src_status == "done" or src_indexed is not None) else "new"
    con.execute(
        "INSERT INTO files (root, path, relpath, name, ext, size, mtime, sha1, kind,"
        " status, indexed_at, miss_count, deleted, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,0,0,?,?)"
        " ON CONFLICT(path) DO NOTHING",
        (root_s, fp, rel if rel is not None else _rel(fp, root_s), os.path.basename(fp),
         os.path.splitext(fp)[1].lower(), size, mtime, sha1, kind,
         status, src_indexed if status == "done" else None, now, now))


# --------------------------------------------------------------------------
# 打印
# --------------------------------------------------------------------------
def report(cnt, details, preview=5):
    print()
    print("=" * 62)
    print(f"扫描文件数        : {cnt.scanned}"
          f"   (盘上共 {cnt.total_on_disk}，本次处理 {cnt.processed})")
    print(f"  新文件  new     : {cnt.new}")
    print(f"  移动/副本 moved : {cnt.moved}")
    print(f"  内容替换 changed: {cnt.changed}")
    print(f"  仅时间戳 touched: {cnt.touched}")
    print(f"  缺失    missing : {cnt.missing}   (其中本轮转 deleted=1: {cnt.soft_deleted})")
    print(f"  无变化 unchanged: {cnt.unchanged}")
    print(f"耗时              : {cnt.elapsed:.2f} s")
    print("=" * 62)
    for key, label in (("new", "新"), ("moved", "移动"), ("changed", "替换"),
                       ("touched", "时间戳"), ("soft_deleted", "软删除")):
        lst = details.get(key) or []
        if lst:
            print(f"[{label}] 示例前 {min(preview, len(lst))} 条：")
            for p in lst[:preview]:
                print("   ", p)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="照片/视频索引扫描器（增量、sha1 身份、软删除、移动跟随）")
    ap.add_argument("--root", default=DEFAULT_ROOT,
                    help="扫描根，默认取 config.DEFAULT_ROOTS[0]")
    ap.add_argument("--limit", type=int, default=None,
                    help="只处理按 path 排序的前 N 个文件（试跑用）")
    ap.add_argument("--dry-run", action="store_true",
                    help="只统计并打印将要发生的变更，不写库")
    ap.add_argument("--db", default=None, help="数据库路径，默认 config.DB_PATH")
    ap.add_argument("--preview", type=int, default=5, help="每类示例打印条数")
    args = ap.parse_args(argv)

    root = Path(args.root)
    if not root.exists():
        print(f"[错误] 扫描根不存在：{root}（NAS 映射盘没挂上？）", file=sys.stderr)
        return 2

    mode = "DRY-RUN（不写库）" if args.dry_run else "写库"
    print(f"扫描根 : {root}")
    print(f"数据库 : {args.db or config.DB_PATH}")
    print(f"模式   : {mode}" + (f"  limit={args.limit}" if args.limit else ""))
    sys.stdout.flush()

    con = db.init(args.db)
    cnt, details = scan(root, limit=args.limit, dry_run=args.dry_run,
                        con=con, db_path=args.db)
    report(cnt, details, preview=args.preview)
    if args.dry_run:
        print("（dry-run：以上均为预览，未写入数据库）")
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
