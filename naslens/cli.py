"""naslens 统一命令行入口。

把原来散在 15 个脚本里的子命令收拢成一套：

  naslens scan   --root <路径>          目录扫描 + 增量判定
  naslens meta                           EXIF / GPS / 缩略图
  naslens embed                          人脸 + 图文向量（SigLIP2）
  naslens video                          视频抽帧 + 音轨转写
  naslens ocr    [--zoom]                画面文字（机柜号/资产标签）
  naslens codes                          编号结构化解析
  naslens find text|similar|face|code|audio|combine|person
  naslens label  --list|--name          人脸聚类与命名
  naslens stats | doctor                状态 / 体检
  naslens serve                         启动原图服务

任何子命令都支持 --html 输出便于点击的相册（find 系列）。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _run(module: str, argv: list[str]) -> int:
    """以子进程方式调用现有脚本，保持每个脚本 CLI 不变（省事且不破坏行为）。"""
    script = HERE / f"{module}.py"
    if not script.exists():
        print(f"[naslens] 找不到模块: {script}", file=sys.stderr)
        return 2
    cmd = [sys.executable, str(script), *argv]
    return subprocess.call(cmd)


STAGE_MAP = {
    "scan": "scanner",
    "meta": "meta",
    "embed": "embed",
    "video": "video",
    "ocr": "ocr",
    "codes": "codes",
    "stats": "stats",
    "doctor": "dbcheck",
}


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass

    raw = list(sys.argv[1:] if argv is None else argv)

    # serve / similar / label / find / 各阶段：都把剩余参数原样透传，
    # 避免 argparse 的 REMAINDER 在子解析器里吞参数（--port 之类会报 unrecognized）。
    if raw and raw[0] in ("serve", "similar", "label", "find", "scan", "meta",
                          "embed", "video", "ocr", "codes", "stats", "doctor"):
        cmd, rest = raw[0], raw[1:]
        return _dispatch(cmd, rest)

    ap = argparse.ArgumentParser(
        prog="naslens",
        description="本地 NAS 照片/视频检索：描述找图、以图搜图、认人、按编号找照片。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--version", action="version", version="naslens 1.0.0")
    ap.add_argument("command", nargs="?", help="scan|meta|embed|video|ocr|codes|"
                                               "find|label|similar|stats|doctor|serve")
    ap.parse_args(raw)
    ap.print_help()
    return 0


def _dispatch(cmd: str, rest: list[str]) -> int:
    if cmd == "serve":
        import naslens.serve as serve

        return serve.main(rest)
    if cmd in ("similar", "label"):
        return _run(cmd, rest)
    if cmd == "find":
        return _find(rest)
    if cmd in STAGE_MAP:
        return _run(STAGE_MAP[cmd], rest)
    print(f"未知命令: {cmd}", file=sys.stderr)
    return 2


def _find(rest):
    """find 子命令：把第一个词映射到具体检索脚本。"""
    if not rest:
        print("用法: naslens find text|similar|face|code|audio|combine|person ...", file=sys.stderr)
        return 2
    kind, tail = rest[0], rest[1:]
    mapping = {
        "text": ("search", ["text", *tail]),
        "face": ("search", ["face", *tail]),
        "combine": ("search", ["combine", *tail]),
        "person": ("search", ["person", *tail]),
        "audio": ("search", ["audio", *tail]),
        "similar": ("similar", tail),
        "code": ("codes", ["--find", *tail]),
    }
    if kind not in mapping:
        print(f"未知检索类型: {kind}（可选 {', '.join(mapping)}）", file=sys.stderr)
        return 2
    mod, argv = mapping[kind]
    return _run(mod, argv)


def _run_builtin_serve(rest):
    import naslens.serve as serve

    return serve.main(rest)


if __name__ == "__main__":
    sys.exit(main())
