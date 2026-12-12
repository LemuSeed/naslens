"""流水线顺序说明 + 阶段依赖自检。

背景（2026-12-10 实际踩到的 bug）：
  embed.py 跑完会把 files.status 置为 'done'、indexed_at 置为时间戳；
  而 meta.py 的选取条件是 status='new' 或 (taken_at IS NULL AND taken_src IS NULL)。
  如果在已有 taken_at 的记录上先跑 embed 再跑 meta，meta 就再也选不中它们 ——
  EXIF 拍摄时间 / GPS / 缩略图会永久缺失（当时 877/898 张都缺）。

正确顺序（index.ps1 的 all / daily 已按此实现）：
  scan -> meta -> embed -> video

video.py 自带兜底：它会把 known_ts 标记为"元数据已完成"，因此 meta 对视频
不会再挑一次；只有 metadata 真正未完成的记录才会被 meta 重挑。

本脚本提供 `python guard.py --check` 供 index.ps1 或人工核对当前库是否
存在"已建语义索引但元数据缺失"的记录。
"""
import argparse
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import naslens.config as config  # noqa: E402

STAGE_ORDER = ["scan", "meta", "embed", "video"]

SQL_MISSING_META = """
select count(*) from files
where deleted = 0
  and indexed_at is not null
  and taken_at is null
  and taken_src is null
"""

SQL_MISSING_THUMB = "select id from files where deleted=0"

# 人脸"硬过滤"只能验查询侧；这里补一条**入库侧**的护栏：
# 同一个人名下如果有脸和本人均值相似度 < FACE_SAME_PERSON，说明有误标/误并，
# 在用户已确认的名字上就是"认错人"。人眼看不出来，但 SQL 能看出来。
SQL_LABEL_HEALTH = """
select p.id, p.name, fa.id, fa.file_id, fa.emb
from faces fa
join files f on f.id = fa.file_id
join persons p on p.id = fa.person_id
where fa.emb is not null and (f.deleted is null or f.deleted = 0)
order by p.id, fa.id
"""


def check_face_labels(con):
    """检查已命名人物名下有没有"不像本人"的脸。返回 True 表示没问题。"""
    try:
        import numpy as np
    except Exception:  # noqa: BLE001
        print("[guard] 跳过人脸标签自检（numpy 不可用）")
        return True
    groups = {}
    for r in con.execute(SQL_LABEL_HEALTH):
        groups.setdefault((r[0], r[1]), []).append((r[2], r[3], r[4]))
    bad_total = 0
    for (pid, name), items in groups.items():
        if len(items) < 2:
            continue
        V = np.stack([np.frombuffer(e, dtype=np.float32) for (_fid, _fl, e) in items])
        c = V.mean(axis=0)
        n = float(np.linalg.norm(c))
        if n <= 0:
            continue
        sims = V @ (c / n)
        bad = [it for it, s in zip(items, sims) if float(s) < config.FACE_SAME_PERSON]
        if bad:
            bad_total += len(bad)
            print(f"[guard] 警告：人物「{name}」(persons#{pid}) 名下有 {len(bad)}/{len(items)} 张脸"
                  f"与本人均值相似度 < {config.FACE_SAME_PERSON}（可能是认错人/误标）：")
            for fid, fl, _e in bad[:10]:
                row = con.execute("select path from files where id=?", (fl,)).fetchone()
                print(f"        face#{fid}  {row[0] if row else fl}")
            print(f"        复核/撤销：python label.py --list-clusters / --unname \"{name}\"")
    if bad_total:
        return False
    print(f"[guard] 人脸标签自检 OK（{len(groups)} 个已命名人物）")
    return True


def check(db_path=None):
    p = Path(db_path or config.DB_PATH)
    if not p.exists():
        print("索引库不存在，跳过自检:", p)
        return 0
    con = sqlite3.connect(str(p))
    missing = con.execute(SQL_MISSING_META).fetchone()[0]
    total = con.execute("select count(*) from files where deleted=0").fetchone()[0]
    ok = True
    if missing:
        ok = False
        print(f"[guard] 警告：{missing}/{total} 条记录已建语义索引但缺 EXIF 元数据。")
        print("[guard] 这通常是 meta 在 embed 之后才跑导致的。修复：python meta.py")
    else:
        print(f"[guard] 元数据完整性 OK（{total} 条记录）")

    # 缩略图缺失检查
    import naslens.config as cfg

    have = {int(f.stem) for f in cfg.THUMB_DIR.glob("*.jpg")} if cfg.THUMB_DIR.exists() else set()
    ids = {r[0] for r in con.execute(SQL_MISSING_THUMB)}
    lack = len(ids - have)
    if lack:
        print(f"[guard] 提示：{lack} 条记录缺缩略图（不影响检索，只影响预览）")

    # 人脸标签护栏（"不能认错人"）
    if not check_face_labels(con):
        ok = False
    return 0 if ok else 1


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="流水线阶段依赖自检")
    ap.add_argument("--check", action="store_true", help="检查元数据完整性")
    ap.add_argument("--order", action="store_true", help="打印正确阶段顺序")
    ap.add_argument("--db", default=None)
    args = ap.parse_args()
    if args.order:
        print(" -> ".join(STAGE_ORDER))
        print("meta 必须在 embed/video 之前，否则 EXIF 元数据会永久缺失。")
        return 0
    return check(args.db)


if __name__ == "__main__":
    sys.exit(main())
