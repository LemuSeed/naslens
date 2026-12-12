"""naslens — 本地 NAS 照片/视频检索。

一句话找图 · 以图搜图 · 认人 · 按机柜编号/资产标签搜照片 · 视频按帧和音轨搜。
全部跑在本地，不上传任何数据。

典型用法（都在你的 shell 里）：

    # 1) 首次：建索引（只读 NAS，索引存在本机）
    python -m naslens.cli scan    --root "\\\\nas\\photos"
    python -m naslens.cli meta
    python -m naslens.cli embed
    python -m naslens.cli video

    # 2) 检索
    python -m naslens.cli find text "a black and white cat"
    python -m naslens.cli find similar photo.jpg
    python -m naslens.cli find face person.jpg
    python -m naslens.cli find code "LA_C1002_1"

    # 3) 打开相册（原图可看可下载）
    python -m naslens.serve        # 然后打开生成的 HTML
"""
__version__ = "1.0.0"
__all__ = ["config", "db", "scanner", "meta", "embed", "search", "video",
           "ocr", "codes", "label", "similar", "gallery", "serve",
           "stats", "dbcheck", "guard", "faces_gate"]
