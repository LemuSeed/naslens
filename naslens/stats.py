"""索引库统计（供 index.ps1 status 阶段与命令行调用）。"""
import argparse
import datetime
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import naslens.config as config  # noqa: E402

# SQL 片段：放在常量里，避免 f-string 引号嵌套导致的转义地狱。
Q_TOTAL = "select count(*) from files where deleted=0"
Q_IMG = "select count(*) from files where deleted=0 and kind='image'"
Q_VID = "select count(*) from files where deleted=0 and kind='video'"
Q_INDEXED = "select count(*) from files where deleted=0 and indexed_at is not null"
Q_PENDING = (
    "select count(*) from files where deleted=0 "
    "and indexed_at is null and status!='error'"
)
Q_ERR = "select count(*) from files where deleted=0 and status='error'"
Q_DEL = "select count(*) from files where deleted=1"
Q_TAKEN = "select count(*) from files where deleted=0 and taken_at is not null"
Q_GPS = "select count(*) from files where deleted=0 and gps_lat is not null"
Q_FACES = "select count(*) from faces"
Q_FACES_IMG = "select count(*) from faces where frame_t is null"
Q_FACES_VID = "select count(*) from faces where frame_t is not null"
Q_PERSONS = "select count(*) from persons"
Q_EMB_IMG = "select count(*) from embeddings where kind='image'"
Q_EMB_VID = "select count(*) from embeddings where kind='video'"
# 按文件数统计（一个文件 = 一份内容）："已建语义索引"应看文件，不是看向量行数。
# 视频按"有 CLIP 帧向量或人脸或转写"算已索引，照片按"有图片向量"算。
Q_INDEXED_IMG = (
    "select count(*) from files where deleted=0 and kind='image' and id in "
    "(select file_id from embeddings where kind='image')"
)
Q_INDEXED_VID = (
    "select count(*) from files where deleted=0 and kind='video' and ("
    "id in (select file_id from embeddings where kind='video') "
    "or id in (select file_id from faces where frame_t is not null) "
    "or id in (select file_id from transcripts))"
)
Q_TR = "select count(*) from transcripts"
Q_SEG = "select count(*) from segments"


def fmt_bytes(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {u}"
        n /= 1024
    return f"{n:.1f} TB"


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(config.DB_PATH))
    args = ap.parse_args()

    db = Path(args.db)
    if not db.exists():
        print("索引库不存在:", db)
        print("提示：先运行 index.ps1 -Stage scan 建立索引。")
        return 0

    con = sqlite3.connect(str(db))

    def has(t):
        return con.execute(
            "select count(*) from sqlite_master where type='table' and name=?", (t,)
        ).fetchone()[0] > 0

    def q(sql):
        try:
            return con.execute(sql).fetchone()[0]
        except Exception:
            return 0

    print("=" * 52)
    print("照片视频检索索引 · 状态")
    print("=" * 52)
    print(f"索引库        : {db}")
    if has("files"):
        print(f"文件总数      : {q(Q_TOTAL)}")
        print(f"  其中照片    : {q(Q_IMG)}")
        print(f"  其中视频    : {q(Q_VID)}")
        print(f"已建语义索引  : {q(Q_INDEXED)}")
        print(f"待处理        : {q(Q_PENDING)}")
        print(f"处理出错      : {q(Q_ERR)}")
        print(f"已软删除      : {q(Q_DEL)}")
        print(f"有拍摄时间的  : {q(Q_TAKEN)}")
        print(f"有 GPS 的     : {q(Q_GPS)}")
    if has("faces"):
        print(f"人脸总数      : {q(Q_FACES)}（照片 {q(Q_FACES_IMG)} / 视频帧 {q(Q_FACES_VID)}）")
    if has("persons"):
        print(f"已命名人物    : {q(Q_PERSONS)}")
        for row in con.execute(
            "select p.name, count(*) c from persons p join faces f "
            "on f.person_id=p.id group by p.id order by c desc limit 10"
        ):
            print(f"    - {row[0]}: {row[1]} 张")
    if has("embeddings"):
        img_idx = str(q(Q_INDEXED_IMG))
        vid_idx = str(q(Q_INDEXED_VID)) if has("faces") and has("transcripts") else "?"
        print(f"图片向量      : {q(Q_EMB_IMG)}  （图像 / 文件 {img_idx} 个）")
        print(f"视频帧向量    : {q(Q_EMB_VID)}  （有帧向量/人脸/转写的视频 {vid_idx} 个）")
    if has("transcripts"):
        print(f"视频转写      : {q(Q_TR)}")
    if has("segments"):
        print(f"转写片段      : {q(Q_SEG)}")
    if has("scan_log"):
        row = con.execute(
            "select started_at, n_scanned, n_new from scan_log order by id desc limit 1"
        ).fetchone()
        if row:
            ts = datetime.datetime.fromtimestamp(row[0]).strftime("%Y-%m-%d %H:%M:%S")
            print(f"最近一次扫描  : {ts}（扫描 {row[1]}，新增 {row[2]}）")

    total = sum(f.stat().st_size for f in Path(config.INDEX_DIR).rglob("*") if f.is_file())
    print(f"索引占用磁盘  : {fmt_bytes(total)}")
    print("=" * 52)
    return 0


if __name__ == "__main__":
    sys.exit(main())
