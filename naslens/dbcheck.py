"""索引库自检 / 修复工具。

用途：
  python dbcheck.py                 # 体检：报告统计不一致、指纹重复、孤儿记录
  python dbcheck.py --fix-kinds     # 修复 kind 为空的记录（按扩展名补）
  python dbcheck.py --reset         # 清空数据库（危险，先问人）

为什么不放进 index.ps1：体检是排障用，不该在每次定时任务里跑。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import naslens.config as config  # noqa: E402
import naslens.db as db  # noqa: E402


def probe(con):
    print("=" * 56)
    print("索引库体检")
    print("=" * 56)

    rows = con.execute("select count(*) from files").fetchone()[0]
    print(f"files 总行数            : {rows}")

    kinds = con.execute(
        "select coalesce(nullif(kind,''),'(空)') k, count(*) from files group by k"
    ).fetchall()
    for k, c in kinds:
        flag = "  <-- 需要 --fix-kinds" if k in ("(空)", "") else ""
        print(f"  kind={k:<10}       : {c}{flag}")

    print("\n状态分布：")
    for s, c in con.execute(
        "select coalesce(status,'(null)'), count(*) from files group by status"
    ):
        print(f"  status={s:<10}      : {c}")

    dup = con.execute(
        "select sha1, count(*) c from files where sha1 is not null and deleted=0 "
        "group by sha1 having c > 1"
    ).fetchall()
    print(f"\n重复指纹组（同 sha1 多路径）: {len(dup)}")
    for sha, c in dup[:8]:
        paths = con.execute(
            "select path from files where sha1=? and deleted=0", (sha,)
        ).fetchall()
        print(f"  {c} 份:")
        for (p,) in paths[:4]:
            print(f"    {p}")
        if c > 4:
            print(f"    ... 另有 {c - 4} 份")

    orphan_f = con.execute(
        "select count(*) from faces where file_id not in (select id from files)"
    ).fetchone()[0]
    orphan_e = con.execute(
        "select count(*) from embeddings where file_id not in (select id from files)"
    ).fetchone()[0]
    print(f"\n孤儿人脸                : {orphan_f}")
    print(f"孤儿向量                : {orphan_e}")

    no_meta = con.execute(
        "select count(*) from files where taken_at is null and deleted=0"
    ).fetchone()[0]
    print(f"缺拍摄时间              : {no_meta}")

    indexed = con.execute(
        "select count(*) from files where indexed_at is not null and deleted=0"
    ).fetchone()[0]
    print(f"已建语义索引            : {indexed} / {rows}")
    print("=" * 56)
    return 0


def fix_kinds(con):
    img = sorted(config.IMAGE_EXTS | config.RAW_EXTS)
    vid = sorted(config.VIDEO_EXTS)
    n_img = 0
    n_vid = 0
    for r in con.execute(
        "select id, path, ext from files where kind is null or kind=''"
    ).fetchall():
        ext = (r["ext"] or Path(r["path"]).suffix).lower()
        if ext in vid:
            con.execute("update files set kind='video' where id=?", (r["id"],))
            n_vid += 1
        else:
            con.execute("update files set kind='image' where id=?", (r["id"],))
            n_img += 1
    con.commit()
    print(f"已修复 kind：image={n_img} video={n_vid}")
    return 0


def reset(con, yes):
    if not yes:
        print("这会清空整个索引库。确认请加 --yes")
        return 1
    for t in ("segments", "transcripts", "embeddings", "faces", "persons", "files", "scan_log"):
        con.execute(f"delete from {t}")
    con.commit()
    con.execute("vacuum")
    print("索引库已清空（thumbs/models 目录未动，可用 --purge-files 手动清理）")
    return 0


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix-kinds", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    con = db.init()
    if args.reset:
        return reset(con, args.yes)
    if args.fix_kinds:
        fix_kinds(con)
    return probe(con)


if __name__ == "__main__":
    sys.exit(main())
