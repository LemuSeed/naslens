"""人脸质量闸门回填。

2026-12-10 对抗性验收发现：ArcFace 的可靠区间约 112x112 正脸，
库里存在两类失败样本——
  1. 假脸：一碗粥的碗沿被 det_10g 当成脸（39x46px, det=0.569），能自我匹配到 0.897
  2. 远照/小脸：合影里 25-33px 的脸，余弦 0.24~0.5，会被聚类串进同一个人

修复策略：**小脸仍然入库（信息不丢），但标记 reliable=0，默认不参与身份判断**。
本脚本给已有 faces 行回填 px_short / reliable，不需要重跑模型（bbox 里就有尺寸）。

用法：
  python faces_gate.py --backfill          # 回填现有行
  python faces_gate.py --report            # 看分布，不改库
  python faces_gate.py --purge-bogus       # 只*标记*不可靠（不删），列出被降级的样本
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import naslens.config as config  # noqa: E402


def _px_short(bbox_json):
    try:
        b = json.loads(bbox_json)
        return int(round(min(b[2] - b[0], b[3] - b[1])))
    except Exception:
        return None


def _reliable(px, det):
    return 1 if (px is not None
                 and px >= config.FACE_RELIABLE_PIXELS
                 and det >= config.FACE_RELIABLE_SCORE) else 0


def report(con):
    rows = con.execute(
        "select id, file_id, bbox, det_score, px_short, reliable from faces"
    ).fetchall()
    if not rows:
        print("库里没有 face 记录")
        return 0
    print(f"人脸总数: {len(rows)}")
    print("\n>>> 建议闸门 FACE_RELIABLE_PIXELS =", config.FACE_RELIABLE_PIXELS,
          " FACE_RELIABLE_SCORE =", config.FACE_RELIABLE_SCORE)
    buckets = {"<32px": 0, "32-64px": 0, "64-112px": 0, ">=112px": 0}
    for _i, _f, bbox, det, px_cur, rel in rows:
        px = px_cur if px_cur is not None else _px_short(bbox)
        if px is None:
            continue
        if px < 32:
            buckets["<32px"] += 1
        elif px < 64:
            buckets["32-64px"] += 1
        elif px < 112:
            buckets["64-112px"] += 1
        else:
            buckets[">=112px"] += 1
    for k, v in buckets.items():
        print(f"  框短边 {k:<10}: {v:>4} 张")
    would_unreliable = sum(
        1 for _i, _f, bbox, det, px_cur, _r in rows
        if not _reliable(px_cur if px_cur is not None else _px_short(bbox), det)
    )
    print(f"\n按闸门判定为『不可靠』(reliable=0): {would_unreliable} 张"
          f"（仍入库，但默认不参与身份判断/聚类）")
    print(f"『可靠』: {len(rows) - would_unreliable} 张")
    return 0


def backfill(con):
    rows = con.execute(
        "select id, bbox, det_score from faces"
    ).fetchall()
    n = 0
    downgraded = []
    for fid, bbox, det in rows:
        px = _px_short(bbox)
        rel = _reliable(px, float(det or 0))
        con.execute("update faces set px_short=?, reliable=? where id=?", (px, rel, fid))
        if rel == 0:
            downgraded.append((fid, px, det))
        n += 1
    con.commit()
    print(f"已回填 {n} 行；其中降级为不可靠 {len(downgraded)} 行")
    if downgraded:
        print("\n被降级的样本（会保留但不再参与认人）：")
        for fid, px, det in sorted(downgraded, key=lambda x: x[1] or 0)[:20]:
            row = con.execute(
                "select x.path from faces f join files x on x.id=f.file_id where f.id=?",
                (fid,),
            ).fetchone()
            path = row[0] if row else "?"
            print(f"  face#{fid:<4} {px or '?':>4}px det={det:.3f}  {path}")
    return 0


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--purge-bogus", action="store_true", help="同 --backfill（只降级不删除）")
    ap.add_argument("--db", default=str(config.DB_PATH))
    args = ap.parse_args()

    con = sqlite3.connect(args.db)
    con.execute("PRAGMA journal_mode=WAL")
    cols = {r[1] for r in con.execute("PRAGMA table_info(faces)")}
    if "px_short" not in cols or "reliable" not in cols:
        print("faces 表缺 px_short/reliable 列，先跑一次 db.init() 触发迁移")
        import naslens.db as dbmod
        dbmod.init(args.db).close()
        con = sqlite3.connect(args.db)

    if args.backfill or args.purge_bogus:
        return backfill(con)
    return report(con)


if __name__ == "__main__":
    sys.exit(main())
