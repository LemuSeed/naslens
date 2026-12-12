/**
 * naslens-dsh
 *
 * 为什么不直接用 file:// 链接：
 *   浏览器禁止 file:// 页面跳转到其它 file:// 路径，且 DSH 页面是 http(s)，
 *   更不可能直接读取本地磁盘。所以由本机 DSH 服务代读原图。
 *
 * 路由（同源，直接用 <img src> / <a download> 即可）：
 *   GET /pvs-file/orig/<file_id>      → 原始文件（inline，浏览器能播/能看）
 *   GET /pvs-file/dl/<file_id>        → 原始文件（attachment，强制下载）
 *   GET /pvs-file/health              → 自检
 *
 * 安全：
 *   · 只允许索引库 files 表里的路径（按 file_id 查库），不接受任意路径参数
 *   · 校验解析后的绝对路径必须落在 config 允许的根目录内（默认 X:\）
 *   · 不写 NAS，只读
 */

import { createReadStream } from 'node:fs'
import { readFile, stat, mkdir, rename } from 'node:fs/promises'
import { spawn } from 'node:child_process'
import { createHash } from 'node:crypto'
import { tmpdir } from 'node:os'
import { extname, isAbsolute, join, normalize, resolve, sep } from 'node:path'

export const name = 'naslens-dsh'

export const inject = ['webServer']

/**
 * Config defaults, spread into whatever the profile row supplies.
 *
 * Cordis treats ANY truthy `Config` export as a schema and calls
 * `Config['~standard'].validate(config)`. A bare object literal therefore
 * crashed activation with "Cannot read properties of undefined (reading
 * 'validate')" — so the export must speak Standard Schema v1.
 *
 * This is deliberately a plain validator rather than a Schemastery schema: a
 * linked bundle such as this one cannot import `@deepseek-ai/schemastery`
 * (the name does not resolve from the plugin's own directory), and DSH only
 * feeds row config into plugins whose schema it recognises natively, so any
 * other schema leaves the user's `indexPath`/`allowedRoots` silently unused.
 */
const DEFAULTS = {
  enabled: true,
  basePath: '/pvs-file',
  indexPath: process.env.NASLENS_DB || '',
  allowedRoots: [],
}

/**
 * Merge the configured values over {@link DEFAULTS}.
 * @param {unknown} config raw row config.
 * @returns {object} a validated config object.
 */
function validateConfig(config) {
  const issues = []
  const input = config !== null && typeof config === 'object' ? config : {}
  const value = { ...DEFAULTS }
  for (const [key, fallback] of Object.entries(DEFAULTS)) {
    if (input[key] === undefined) continue
    if (typeof input[key] === typeof fallback) value[key] = input[key]
    else issues.push({ message: `${key}: expected ${typeof fallback} but got ${typeof input[key]}`, path: [key] })
  }
  return issues.length > 0 ? { issues } : { value }
}

/** Standard Schema v1 object consumed by cordis as the plugin config schema. */
export const Config = {
  '~standard': { version: 1, vendor: 'naslens-dsh', validate: validateConfig },
}

const MIME = {
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.heic': 'image/heic',
  '.heif': 'image/heif',
  '.tif': 'image/tiff',
  '.tiff': 'image/tiff',
  '.mov': 'video/quicktime',
  '.mp4': 'video/mp4',
  '.m4v': 'video/x-m4v',
  '.avi': 'video/x-msvideo',
  '.mkv': 'video/x-matroska',
  '.3gp': 'video/3gpp',
}

function contentTypeFor(path) {
  return MIME[extname(path).toLowerCase()] ?? 'application/octet-stream'
}

/**
 * 相册页面通常是以 file:// 打开的，此时 fetch('/pvs-file/health') 的相对路径解析失败，
 * 只能用绝对地址 http://127.0.0.1:3085/pvs-file/... 访问 —— 而这是跨源请求。
 * <img> 标签不需要 CORS，但 fetch() 需要，否则前端无法探测服务状态。
 * 这里放开 CORS：只读、只暴露本机索引里的文件，不含写操作。
 */
const CORS_HEADERS = {
  'access-control-allow-origin': '*',
  'access-control-allow-methods': 'GET, HEAD, OPTIONS',
  'access-control-allow-headers': 'accept, content-type, range',
  'access-control-expose-headers': 'content-length, content-type, content-disposition',
}


/**
 * HEIC/HEIF → JPEG（浏览器通用可显示）。
 *
 * 转码器优先级：
 *   1. Python + pillow-heif（可用 NASLENS_PYTHON 指定解释器；否则按 PATH 查找）
 *   2. ImageMagick magick（若有）
 * 失败返回 null，由调用方回退成原始字节。
 * 支持 ?w= 指定长边，默认 2000（够看清，又不至于几 MB）。
 */
const pythonExeCandidates = [
  process.env.NASLENS_PYTHON,
  process.env.PYTHON,
  'python3',
  'python',
].filter(Boolean)

const PY_CONVERT = `
import sys, io
src, dst, maxEdge = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass
from PIL import Image, ImageOps
with Image.open(src) as im:
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((maxEdge, maxEdge))
    im.save(dst, "JPEG", quality=88, optimize=True)
print("ok")
`

async function transcodeHeicToJpeg(absPath, params) {
  const wanted = Number(params.get('w') || 2000)
  const maxEdge = Number.isFinite(wanted) && wanted > 0 ? Math.min(Math.floor(wanted), 6000) : 2000
  const cacheDir = join(tmpdir(), 'pvs-heic-cache')
  try {
    await mkdir(cacheDir, { recursive: true })
  } catch {
    /* ignore */
  }
  const key = createHash('sha1').update(`${absPath}|${maxEdge}`).digest('hex')
  const cached = join(cacheDir, `${key}.jpg`)

  try {
    const st = await stat(cached)
    if (st.isFile() && st.size > 0) return await readFile(cached)
  } catch {
    /* not cached */
  }

  for (const py of pythonExeCandidates) {
    const out = join(cacheDir, `${key}.tmp.jpg`)
    try {
      await new Promise((resolve, reject) => {
        const child = spawn(py, ['-c', PY_CONVERT, absPath, out, String(maxEdge)], {
          windowsHide: true,
          stdio: 'ignore',
        })
        const timer = setTimeout(() => {
          try {
            child.kill()
          } catch {
            /* ignore */
          }
          reject(new Error('timeout'))
        }, 30000)
        child.on('error', (e) => {
          clearTimeout(timer)
          reject(e)
        })
        child.on('exit', (code) => {
          clearTimeout(timer)
          code === 0 ? resolve() : reject(new Error(`exit ${code}`))
        })
      })
      const buf = await readFile(out)
      if (buf.length > 0) {
        await rename(out, cached).catch(() => {})
        return buf
      }
    } catch {
      /* try next */
    }
  }
  return null
}


function sendJson(res, status, payload) {
  res.writeHead(status, {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
    ...CORS_HEADERS,
  })
  res.end(JSON.stringify(payload))
}

function underAllowedRoot(absPath, roots) {
  const norm = normalize(absPath).toLowerCase()
  return roots.some((root) => {
    if (!root) return false
    const r = normalize(root).toLowerCase().replace(/[\\/]+$/, '')
    return norm === r || norm.startsWith(r + sep) || norm.startsWith(r + '/')
  })
}

export function apply(ctx, config) {
  if (!config.enabled) {
    ctx.logger?.info?.('naslens-dsh: disabled by config')
    return
  }

  const rawBase = String(config.basePath ?? '/pvs-file').replace(/\/+$/, '')
  const basePath = rawBase.startsWith('/') ? rawBase : '/' + rawBase
  const dbPath = String(config.indexPath ?? '')
  let roots = Array.isArray(config.allowedRoots) ? config.allowedRoots.map(String).filter(Boolean) : []

  let DatabaseSync = null
  let dbError = ''
  let sqliteReady = null

  // node:sqlite 是 Node 22+ 内置模块，无需任何依赖。
  // 注意：应用注册是同步的，动态 import 返回 Promise，这里缓存 Promise 并在
  // 请求处理时 await，避免在同步的 apply() 里写顶层 await（ESM 会直接语法报错）。
  const ensureSqlite = () => {
    if (!sqliteReady) {
      sqliteReady = import('node:sqlite')
        .then((mod) => {
          DatabaseSync = mod.DatabaseSync
          return true
        })
        .catch((error) => {
          dbError = String(error?.message ?? error)
          ctx.logger?.warn?.(
            `naslens-dsh: node:sqlite unavailable (${dbError}); /pvs-file disabled`,
          )
          return false
        })
    }
    return sqliteReady
  }

  const openDb = () => {
    if (!DatabaseSync) throw new Error(`node:sqlite unavailable: ${dbError}`)
    return new DatabaseSync(dbPath, { readOnly: true })
  }

  const lookupPath = (fileId) => {
    const db = openDb()
    try {
      const row = db
        .prepare('select id, path, kind from files where id = ? and deleted = 0')
        .get(Number(fileId))
      return row ?? null
    } finally {
      db.close()
    }
  }

  ctx.effect(
    () =>
      ctx.webServer.register({
        kind: 'prefix',
        path: basePath,
        handler: async (req, res) => {
          try {
            const url = new URL(String(req.url ?? '/'), 'http://pvs.invalid')
            const rest = url.pathname.slice(basePath.length).replace(/^\/+/, '')

            if (req.method !== 'GET' && req.method !== 'HEAD') {
              res.writeHead(405, { allow: 'GET, HEAD, OPTIONS', ...CORS_HEADERS }).end()
              return
            }

            if (rest === '' || rest === 'health') {
              let dbOk = false
              let total = 0
              let probe = ''
              try {
                await ensureSqlite()
                const db = openDb()
                try {
                  total = db.prepare('select count(*) as n from files where deleted = 0').get().n
                  dbOk = true
                } finally {
                  db.close()
                }
              } catch (error) {
                probe = String(error?.message ?? error)
              }
              sendJson(res, dbOk ? 200 : 503, {
                ok: dbOk,
                plugin: name,
                basePath,
                indexPath: dbPath,
                allowedRoots: roots,
                indexedFiles: total,
                error: probe || undefined,
              })
              return
            }

            const match = /^(orig|dl)\/(\d+)$/.exec(rest)
            if (!match) {
              sendJson(res, 404, { ok: false, error: `unknown route: ${rest}` })
              return
            }
            const [, mode, rawId] = match

            let row
            try {
              await ensureSqlite()
              row = lookupPath(rawId)
            } catch (error) {
              sendJson(res, 503, { ok: false, error: String(error?.message ?? error) })
              return
            }
            if (!row?.path) {
              sendJson(res, 404, { ok: false, error: `file_id ${rawId} not in index` })
              return
            }

            const absPath = isAbsolute(row.path) ? resolve(row.path) : resolve(String(row.path))
            if (!underAllowedRoot(absPath, roots)) {
              sendJson(res, 403, {
                ok: false,
                error: 'path outside allowed roots',
                path: absPath,
              })
              return
            }

            let info
            try {
              info = await stat(absPath)
            } catch (error) {
              sendJson(res, 404, {
                ok: false,
                error: `file missing on disk (NAS offline?): ${String(error?.message ?? error)}`,
                path: absPath,
              })
              return
            }
            if (!info.isFile()) {
              sendJson(res, 404, { ok: false, error: 'not a regular file', path: absPath })
              return
            }

            const fileName = absPath.split(/[\\/]/).pop() || `file-${rawId}`
            const ext = extname(absPath).toLowerCase()
            const isHeic = ext === '.heic' || ext === '.heif'
            // 浏览器（Chrome/Edge 默认）不解码 HEIC：orig 路由直接吐原文件会白屏。
            // 所以 orig（预览）对 HEIC 走服务端转码 → JPEG；dl（下载）永远给原始字节。
            const wantsConvert = mode === 'orig' && isHeic && url.searchParams.get('raw') !== '1'

            if (wantsConvert) {
              const jpeg = await transcodeHeicToJpeg(absPath, url.searchParams)
              if (jpeg) {
                res.writeHead(200, {
                  'content-type': 'image/jpeg',
                  'content-length': String(jpeg.length),
                  'cache-control': 'private, max-age=3600',
                  'x-pvs-source': 'heic-to-jpeg',
                  ...CORS_HEADERS,
                })
                if (req.method === 'HEAD') res.end()
                else res.end(jpeg)
                return
              }
              // 转码失败 → 回退成原始字节（至少能另存）
            }

            const headers = {
              'content-type': contentTypeFor(absPath),
              'content-length': String(info.size),
              'cache-control': 'private, max-age=3600',
              'accept-ranges': 'bytes',
              ...CORS_HEADERS,
            }
            if (mode === 'dl' || isHeic) {
              headers['content-disposition'] =
                `attachment; filename*=UTF-8''${encodeURIComponent(fileName)}`
            } else {
              headers['content-disposition'] =
                `inline; filename*=UTF-8''${encodeURIComponent(fileName)}`
            }

            res.writeHead(200, headers)
            if (req.method === 'HEAD') {
              res.end()
              return
            }
            const stream = createReadStream(absPath)
            stream.on('error', () => {
              try {
                res.destroy()
              } catch {
                /* ignore */
              }
            })
            stream.pipe(res)
          } catch (error) {
            sendJson(res, 500, { ok: false, error: String(error?.message ?? error) })
          }
        },
      }),
    'photo-search-host routes',
  )

  ctx.logger?.info?.(`naslens-dsh: route ${basePath} (index ${dbPath})`)
}
