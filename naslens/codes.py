"""编号解析层：把 OCR 文本里的"机柜号/设备号/端口/工单号"抽成结构化字段。

## 为什么需要这一层

OCR 抓到的是一段连续文本，例如：
    `Cold/Front | 0201 | LA-VAS-PA3050-1 | LAVM_C37_02 | Gi1/0/1`
原来搜 `LA_C10_1` 只能做**字符串模糊匹配**，OCR 一读错（`V→W`、末位丢失、点被吃掉）就搜不到。

这一层先把文本**切成编号 token**，再按已知命名规则**拆成字段**：
    LA_C10_1  →  {site: LA, kind: C, rack: 10, sub: 1}
    64PP0602  →  {prefix: 64PP, block: 06, pos: 02}
    0201      →  {rack: 0201, type: cab}
    CAS-2731792 → {type: ticket, id: 2731792}
    Gi1/0/1   →  {type: port, if: Gi1/0/1}

检索时就能做：`--site LA --kind C --rack 10`，**不再依赖字符串是否完整**。

## 表结构（本模块自己维护，不动 db.py）
    code_fields(
        id, file_id, frame_t,
        code      TEXT,   -- 原始 token（规范化后）
        code_type TEXT,   -- rack | device | port | ticket | ip | other
        site      TEXT,   -- LA / LOA / TW / EZ ...
        kind      TEXT,   -- C / PP / ...
        rack      TEXT,   -- 柜号
        sub       TEXT,   -- 子序号
        raw       TEXT    -- 匹配到的原始片段
    )

用法：
    python codes.py --index          # 解析已有 OCR 文本，写入 code_fields
    python codes.py --index --redo   # 全量重解析
    python codes.py --find "LA_C10_1"    # 结构化检索
    python codes.py --find "C10" --site LA
    python codes.py --stats          # 看抽到了多少、按类型分布
"""
import argparse
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import naslens.config as config  # noqa: E402

SCHEMA = """
CREATE TABLE IF NOT EXISTS code_fields (
    id        INTEGER PRIMARY KEY,
    file_id   INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    frame_t   REAL,
    code      TEXT,
    code_type TEXT,
    site      TEXT,
    kind      TEXT,
    rack      TEXT,
    sub       TEXT,
    raw       TEXT,
    created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_cf_file ON code_fields(file_id);
CREATE INDEX IF NOT EXISTS idx_cf_code ON code_fields(code);
CREATE INDEX IF NOT EXISTS idx_cf_site ON code_fields(site);
CREATE INDEX IF NOT EXISTS idx_cf_type ON code_fields(code_type);
"""


def ensure_schema(con):
    """建表 + 迁移：code_fields 加 backend 列，区分 OCR 来源（rapidocr / rapidocr_zoom）。"""
    con.executescript(SCHEMA)
    cols = [r[1] for r in con.execute("PRAGMA table_info(code_fields)")]
    if "backend" not in cols:
        con.execute("ALTER TABLE code_fields ADD COLUMN backend TEXT")
    con.execute("CREATE INDEX IF NOT EXISTS idx_cf_backend "
                "ON code_fields(backend, file_id)")
    # 老数据默认归到 rapidocr
    con.execute("UPDATE code_fields SET backend='rapidocr' WHERE backend IS NULL")
    con.commit()
    return con

# ---------------------------------------------------------------- 规则
# 按顺序尝试；先命中先算（越具体越靠前）。
# 注意：**不能用 \b 收尾**——OCR 常把编号和后文粘连（`LA_C1002_1Gi0/0/1`、`C76_2Gi4/6`），
# \b 会判失败。这里用"后面不能紧跟数字"这种更弱但更可靠的条件。
RULES = [
    # 机房+机柜+子号：LA_C1002_1 / LA-EZ-C10-1 / LA_C72_2 / LOA_1_64PP0602 / LA3_J46_1X1
    ("cabinet", re.compile(
        r"(?P<site>LOA|LAC|TWG|CIS|CHT|LA|TW|EZ)(?P<sep>[\s_\-\.]*)(?P<kind>[A-Z]{1,3})?"
        r"(?P<sep2>[\s_\-\.]*)(?P<rack>\d{1,4})(?:(?P<sep3>[\s_\-\.])(?P<sub>\d{1,3}))?",
        re.I)),
    # 两位字母+四位数字：X1OLDF_1 / X2LOA_3（光传输设备机位标记，2026-12-12 补）
    # 注意必须放在 device 规则**之前**，否则 `X1OLDF` 里的 `1O` 会被 device 抢先吃掉。
    ("device_pos", re.compile(
        r"(?P<pfx>[XY]\d)(?P<word>[A-Z]{3,6})_?(?P<num>\d{1,3})(?!\d)", re.I)),
    # 两位数字+两位字母+四位数字：64PP0602
    ("device", re.compile(r"(\d{2}[A-Z]{2}\d{4})(?!\d)", re.I)),
    # 机柜门牌三位段：0201（排除年份 2022 之类的上下文靠调用方过滤）
    ("rack_sign", re.compile(r"(?<!\d)(0[0-9]{3})(?!\d)")),
    # 工单号：CAS-2731792
    ("ticket", re.compile(r"(CAS[\s\-]*\d{6,})", re.I)),
    # 交换机端口：Gi1/0/1、Eth1/2、Te0/1
    ("port", re.compile(r"((?:Gi|Eth|Fa|Te|Po|GE)\d{0,2}(?:/\d{1,3}){1,3})", re.I)),
    # IP
    ("ip", re.compile(r"((?:\d{1,3}\.){3}\d{1,3})")),
]

# 编号里 kind 不能是这些（否则 LA-STORAGE 之类会被当成机柜）
KIND_BLACKLIST = {"STORAGE", "VAS", "SERVER", "SERVERS", "LANSERVER", "SW", "FW",
                  "VM", "DC", "ROOM", "RACK", "CORE", "LAN", "WAN", "AND", "THE"}

# 设备型号（真机柜/网络设备）
MODEL_PAT = re.compile(
    r"\b(PA-?\d{3,4}|SRX\d{3,4}|ASR\d{3,4}|N9K|C\d{4}|3750|2960|3850|"
    r"BIG-IP|SIP40|MSA[\s]?\d{4}|DL380|WaveStar|SPS-CHASSIS)\b", re.I)


def norm(s):
    return re.sub(r"\s+", "", str(s or "")).upper()


_RULES_BY_NAME = {name: pat for name, pat in RULES}


def _rule(name):
    """按名字取规则（不要再用 RULES[n] 下标，插规则时会错位）。"""
    return _RULES_BY_NAME[name]


def parse_text(text):
    """从一段 OCR 文本里抽出结构化编号。返回 [{code, code_type, site, kind, rack, sub, raw}]"""
    out = []
    seen = set()
    t = str(text or "")
    if not t.strip():
        return out

    for m in RULES[0][1].finditer(t):
        site = norm(m.group("site"))
        kind = norm(m.group("kind") or "")
        rack = m.group("rack")
        sub = m.group("sub") or ""
        raw = m.group(0)
        # 长度过滤：kind 太长多半是把单词当成机柜系列了
        if len(kind) > 3:
            continue
        if not rack:
            continue
        if kind in KIND_BLACKLIST:
            continue
        # 过度切分过滤：`LA_4_300`、`LA_1_430` 这类"1~2 位数字 + 3 位数字"几乎都是
        # OCR 文本里的数字被误当柜号（如 `LA 4 300` 出自 `LA4 300GB`）。
        # 真正的机柜号很少这么长，且不会出现"单字符柜号 + 三位子号"。
        if len(rack) <= 2 and len(sub) >= 3:
            continue
        if not kind and len(rack) == 1 and not sub:
            continue
        code = f"{site}{'_' + kind if kind else ''}_{rack}" + (f"_{sub}" if sub else "")
        key = (code, "cabinet")
        if key in seen:
            continue
        seen.add(key)
        out.append({"code": code, "code_type": "cabinet", "site": site,
                    "kind": kind, "rack": rack, "sub": sub, "raw": raw})
        # LA_EZ_C10_1 会被解析成 EZ_C_10_1，把外层 LA 也补一条（便于按 LA 站点检索）
        if site == "EZ" and re.search(r"LA[\s_\-.]+EZ", t, re.I):
            alt = "LA_EZ_C_" + rack + (f"_{sub}" if sub else "")
            if (alt, "cabinet") not in seen:
                seen.add((alt, "cabinet"))
                out.append({"code": alt, "code_type": "cabinet", "site": "LA",
                            "kind": "EZ_C", "rack": rack, "sub": sub, "raw": raw})

    for m in _rule("device_pos").finditer(t):
        code = norm(m.group(0)).replace(" ", "")
        key = (code, "device_pos")
        if key in seen:
            continue
        seen.add(key)
        out.append({"code": code, "code_type": "device_pos", "site": "",
                    "kind": norm(m.group("word")), "rack": norm(m.group("pfx")),
                    "sub": m.group("num"), "raw": m.group(0)})

    for m in _rule("device").finditer(t):
        code = norm(m.group(1))
        key = (code, "device")
        if key in seen:
            continue
        seen.add(key)
        out.append({"code": code, "code_type": "device", "site": "",
                    "kind": code[:4], "rack": code[4:6], "sub": code[6:],
                    "raw": m.group(0)})

    for m in _rule("rack_sign").finditer(t):
        code = m.group(1)
        key = (code, "rack_sign")
        if key in seen:
            continue
        seen.add(key)
        out.append({"code": code, "code_type": "rack_sign", "site": "",
                    "kind": "", "rack": code, "sub": "", "raw": m.group(0)})

    for m in _rule("ticket").finditer(t):
        code = norm(m.group(1)).replace(" ", "")
        key = (code, "ticket")
        if key in seen:
            continue
        seen.add(key)
        out.append({"code": code, "code_type": "ticket", "site": "",
                    "kind": "", "rack": re.sub(r"\D", "", code), "sub": "",
                    "raw": m.group(0)})

    for m in _rule("port").finditer(t):
        code = norm(m.group(1))
        key = (code, "port")
        if key in seen:
            continue
        seen.add(key)
        out.append({"code": code, "code_type": "port", "site": "",
                    "kind": "", "rack": "", "sub": "", "raw": m.group(0)})

    for m in _rule("ip").finditer(t):
        code = m.group(1)
        try:
            if not all(0 <= int(p) <= 255 for p in code.split(".")):
                continue
        except ValueError:
            continue
        key = (code, "ip")
        if key in seen:
            continue
        seen.add(key)
        out.append({"code": code, "code_type": "ip", "site": "",
                    "kind": "", "rack": "", "sub": "", "raw": m.group(0)})

    for m in MODEL_PAT.finditer(t):
        code = norm(m.group(0))
        key = (code, "model")
        if key in seen:
            continue
        seen.add(key)
        out.append({"code": code, "code_type": "model", "site": "",
                    "kind": "", "rack": "", "sub": "", "raw": m.group(0)})

    return out


# ---------------------------------------------------------------- 入库
def cmd_index(args):
    con = sqlite3.connect(str(config.DB_PATH))
    ensure_schema(con)

    backend = getattr(args, "backend", None)   # None = 所有后端
    if args.redo:
        if backend:
            con.execute("delete from code_fields where backend=?", (backend,))
        else:
            con.execute("delete from code_fields")
        con.commit()

    # 已解析的 (file_id, backend) 组合
    done = {(r[0], r[1]) for r in con.execute(
        "select distinct file_id, backend from code_fields")}
    sql = ("select o.file_id, o.text, o.frame_t, f.path, o.backend from ocr_text o "
           "join files f on f.id=o.file_id where f.deleted=0")
    params = ()
    if backend:
        sql += " and o.backend=?"
        params = (backend,)
    rows = [r for r in con.execute(sql, params).fetchall()
            if (r[0], r[4]) not in done]
    if args.limit:
        rows = rows[: args.limit]
    print(f"待解析 {len(rows)} 条 OCR 记录（已解析 {len(done)} 个 (文件,后端) 组合）")
    if not rows:
        return 0

    import time
    now = time.time()
    n_codes = 0
    for fid, text, ft, _path, be in rows:
        for c in parse_text(text):
            con.execute(
                "insert into code_fields(file_id, frame_t, code, code_type, site, kind,"
                " rack, sub, raw, created_at, backend) "
                "values (?,?,?,?,?,?,?,?,?,?,?)",
                (fid, ft, c["code"], c["code_type"], c["site"], c["kind"],
                 c["rack"], c["sub"], c["raw"], now, be),
            )
            n_codes += 1
    con.commit()
    print(f"解析完成：{len(rows)} 条 → {n_codes} 个编号")
    return cmd_stats(args)


def cmd_stats(args):
    con = sqlite3.connect(str(config.DB_PATH))
    ensure_schema(con)
    print("\n=== 按 OCR 后端统计 ===")
    for be, n in con.execute(
        "select backend, count(*) from code_fields group by backend order by 1"
    ):
        print(f"  {be or '(null)':16} {n}")
    print(f"  {'合计':16} {list(con.execute('select count(*) from code_fields'))[0][0]}")

    print("\n=== 编号类型分布 ===")
    for t, n in con.execute(
        "select code_type, count(*) from code_fields group by code_type order by 2 desc"
    ):
        print(f"  {t:12} {n}")
    print("\n=== 去重后的独立编号数 ===")
    print("  ", list(con.execute(
        "select count(*) from (select distinct code, code_type from code_fields)"))[0][0])
    print("\n=== 机房前缀（top 10）===")
    for s, n in con.execute(
        "select site, count(*) from code_fields where site!='' "
        "group by site order by 2 desc limit 10"
    ):
        print(f"  {s:8} {n}")
    print("\n=== 出现最多的编号（top 15）===")
    for c, t, n in con.execute(
        "select code, code_type, count(*) from code_fields group by code, code_type "
        "order by 3 desc limit 15"
    ):
        print(f"  {c:22} {t:10} x{n}")
    return 0


# ---------------------------------------------------------------- 检索
def cmd_find(args):
    con = sqlite3.connect(str(config.DB_PATH))
    ensure_schema(con)

    where = ["(f.deleted IS NULL OR f.deleted=0)"]
    params = []
    be = getattr(args, "backend", None)
    if be:
        where.append("cf.backend = ?")
        params.append(be)
    if args.find:
        kw = norm(args.find)
        # 规范化比对：去掉所有分隔符再比，`LA_C10` 也能命中 `LA_C_10_1`
        where.append("(replace(replace(replace(upper(cf.code),'_',''),'-',''),'.','') LIKE ?"
                     " OR upper(cf.raw) LIKE ?)")
        params += [f"%{re.sub(r'[_.\-]', '', kw)}%", f"%{kw}%"]
    for field in ("site", "kind", "rack", "sub", "type"):
        v = getattr(args, field, None)
        if v:
            col = "code_type" if field == "type" else field
            where.append(f"upper(cf.{col}) = ?")
            params.append(norm(v))

    sql = ("select cf.file_id, cf.code, cf.code_type, cf.site, cf.kind, cf.rack, cf.sub,"
           " cf.raw, f.path, f.taken_at, f.kind "
           "from code_fields cf join files f on f.id=cf.file_id "
           "where " + " AND ".join(where) +
           " order by f.taken_at, cf.code")
    rows = con.execute(sql, params).fetchall()

    # 同一文件多编号时合并展示
    by_file = {}
    for r in rows:
        by_file.setdefault(r[0], []).append(r)

    print(f"结构化检索命中 {len(by_file)} 个文件（{len(rows)} 条编号记录）")
    items = []
    for fid, recs in by_file.items():
        path, taken, kind = recs[0][8], recs[0][9], recs[0][10]
        codes = ", ".join(sorted({x[1] for x in recs}))
        print(f"  {taken or '-'}  {path}")
        print(f"      编号: {codes[:140]}")
        items.append({"path": path, "taken_at": taken, "kind": kind,
                      "note": "编号: " + codes[:160]})

    if getattr(args, "html", False) and items:
        try:
            import naslens.gallery as gallery
            out = (config.INDEX_DIR.parent / "dsh-workspace5" / "out" / "photo-search"
                   / f"codes_{re.sub(r'[^0-9A-Za-z_-]+', '_', args.find or 'x')}.html")
            gallery.build(items, str(out), title=f"编号检索：{args.find or 'x'}（{len(items)} 项）")
            print(f"\n点击查看缩略图相册：{out}")
        except Exception as e:  # noqa: BLE001
            print(f"[警告] HTML 相册生成失败：{type(e).__name__}: {e}", file=sys.stderr)
    return 0


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="编号结构化解码与检索")
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", default=None, choices=["rapidocr", "rapidocr_zoom"],
                    help="只解析/检索某个 OCR 后端；不填 = 全部（检索默认合并两套）")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--find", default=None)
    ap.add_argument("--site", default=None, help="机房前缀，如 LA / LOA / TW")
    ap.add_argument("--type", default=None,
                    choices=["cabinet", "rack_sign", "device", "ticket", "port", "ip", "model"])
    ap.add_argument("--rack", default=None)
    ap.add_argument("--sub", default=None)
    ap.add_argument("--kind", default=None, help="机柜系列字母，如 C / PP")
    ap.add_argument("--html", action="store_true")
    args = ap.parse_args()

    if args.index:
        return cmd_index(args)
    if args.stats:
        return cmd_stats(args)
    if args.find or args.site or args.rack or args.type:
        return cmd_find(args)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
