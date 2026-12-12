"""SQLite 索引库。

设计要点（与讨论一致）：
- 文件身份 = sha1（路径只是"地址"）；移动/改名只换 path，不重算向量。
- 软删除：连续两次扫描都见不到才 deleted=1。
- 视频帧与照片向量同表（embeddings.kind = 'image' | 'video'）。
"""
import sqlite3
import time
from pathlib import Path

import naslens.config as config

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS files (
    id           INTEGER PRIMARY KEY,
    root         TEXT NOT NULL,          -- 扫描根（X:\）
    path         TEXT NOT NULL UNIQUE,   -- 当前路径（地址）
    relpath      TEXT,
    name         TEXT,
    ext          TEXT,
    size         INTEGER,
    mtime        REAL,
    sha1         TEXT,
    kind         TEXT NOT NULL,          -- image | video
    -- 元数据
    taken_at     TEXT,                   -- EXIF DateTimeOriginal，优先
    taken_src    TEXT,                   -- exif | exif_gps | file
    gps_lat      REAL,
    gps_lon      REAL,
    camera_make  TEXT,
    camera_model TEXT,
    width        INTEGER,
    height       INTEGER,
    duration     REAL,                   -- 视频秒数
    -- 状态
    deleted      INTEGER DEFAULT 0,      -- 软删除
    miss_count   INTEGER DEFAULT 0,      -- 连续未见次数
    indexed_at   REAL,                   -- 语义索引完成时间（NULL=未完成）
    status       TEXT DEFAULT 'new',     -- new | done | error | skip
    err          TEXT,
    err_retry    INTEGER DEFAULT 0,      -- 失败次数（坏文件重试 N 次后不再占 --limit 名额）
    created_at   REAL DEFAULT 0,
    updated_at   REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_files_sha1     ON files(sha1);
CREATE INDEX IF NOT EXISTS idx_files_taken    ON files(taken_at);
CREATE INDEX IF NOT EXISTS idx_files_kind     ON files(kind);
CREATE INDEX IF NOT EXISTS idx_files_status   ON files(status);
CREATE INDEX IF NOT EXISTS idx_files_deleted  ON files(deleted);

CREATE TABLE IF NOT EXISTS persons (
    id         INTEGER PRIMARY KEY,
    name       TEXT UNIQUE,
    created_at REAL
);

CREATE TABLE IF NOT EXISTS faces (
    id        INTEGER PRIMARY KEY,
    file_id   INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    frame_t   REAL,                     -- 视频帧时间（秒），图片为 NULL
    bbox      TEXT,                     -- x1,y1,x2,y2
    det_score REAL,
    emb       BLOB,                     -- float32 512 维（ArcFace）
    person_id INTEGER REFERENCES persons(id),
    cluster   INTEGER,                  -- 自动聚类簇号
    px_short  INTEGER,                  -- 原始图中人脸框短边像素（质量闸门用）
    reliable  INTEGER DEFAULT 1         -- 1=可靠脸（可参与身份判断）0=小脸/低置信，仅供展示
);
CREATE INDEX IF NOT EXISTS idx_faces_file   ON faces(file_id);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);
CREATE INDEX IF NOT EXISTS idx_faces_cluster ON faces(cluster);

CREATE TABLE IF NOT EXISTS embeddings (
    id        INTEGER PRIMARY KEY,
    file_id   INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    kind      TEXT NOT NULL,            -- image | video
    frame_t   REAL,                     -- 视频帧秒数
    model     TEXT,                     -- clip 模型标识
    emb       BLOB                      -- float32 512 维
);
CREATE INDEX IF NOT EXISTS idx_emb_file ON embeddings(file_id);

CREATE TABLE IF NOT EXISTS transcripts (
    id        INTEGER PRIMARY KEY,
    file_id   INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    lang      TEXT,
    text      TEXT
);
CREATE INDEX IF NOT EXISTS idx_tr_file ON transcripts(file_id);

CREATE TABLE IF NOT EXISTS segments (
    id        INTEGER PRIMARY KEY,
    file_id   INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    start_t   REAL,
    end_t     REAL,
    text      TEXT
);
CREATE INDEX IF NOT EXISTS idx_seg_file ON segments(file_id);

CREATE TABLE IF NOT EXISTS scan_log (
    id         INTEGER PRIMARY KEY,
    started_at REAL,
    ended_at   REAL,
    root       TEXT,
    n_scanned  INTEGER,
    n_new      INTEGER,
    n_moved    INTEGER,
    n_changed  INTEGER,
    n_missing  INTEGER,
    note       TEXT
);
"""

# 索引必须建在**迁移之后**：老库的 faces 表没有 reliable 列，
# 若把 idx_faces_reliable 放进上面的 SCHEMA，executescript 会在迁移前执行它而报
# "no such column: reliable"。所以索引单独放在这里，由 init() 在 _migrate() 之后执行。
SCHEMA_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_faces_reliable ON faces(reliable);
"""


def connect(db_path=None):
    p = Path(db_path or config.DB_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p), timeout=60)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA synchronous=NORMAL")
    return con


# 老库补列：CREATE TABLE IF NOT EXISTS 不会给已存在的表加列，这里显式迁移。
_MIGRATIONS = [
    ("files", "err_retry", "INTEGER DEFAULT 0"),
    # 人脸质量闸门（2026-12-10 对抗性验收后新增）
    ("faces", "px_short", "INTEGER"),
    ("faces", "reliable", "INTEGER DEFAULT 1"),
]


def _migrate(con):
    for table, col, decl in _MIGRATIONS:
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(%s)" % table)}
        except sqlite3.Error:
            continue
        if col in cols:
            continue
        try:
            con.execute("ALTER TABLE %s ADD COLUMN %s %s" % (table, col, decl))
        except sqlite3.Error:
            pass


def init(db_path=None):
    con = connect(db_path)
    con.executescript(SCHEMA)
    _migrate(con)
    # 索引必须在迁移之后建（依赖迁移新增的列）
    con.executescript(SCHEMA_INDEXES)
    con.commit()
    return con


def now():
    return time.time()
