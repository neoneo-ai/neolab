/**
 * share-package.ts — 分享包：产物 + 参考素材 + 清单打进一个 zip；解包时把内嵌出处的
 * 素材路径改写成新本机路径后重嵌 —— 产物自己又是完整契约，零旁车。
 *
 * 包是 **neolab 的导入包**，标识两处、缺一不认：
 * - manifest 里 `app: "neolab-studio"`（解包侧验标记 —— 不是本功能出的包显式拒，
 *   不拿「随便一个 zip」冒充分享包）；
 * - 文件名 `<产物名>-neolab.zip`（下载下来一眼认得）。
 *
 * 包布局：
 *   manifest.json          { v:1, app:"neolab-studio", artifact:{file}, materials:[{origPath,file,kind}], missing:[…] }
 *   <产物原名>              产物本体（出处照旧内嵌着）
 *   materials/<安全名>      打包时收得到的参考素材（同一磁盘文件只收一份）
 *
 * 口径：
 * - 素材按「request 指到哪」收：素材位是磁盘路径（引擎只吃那个），文件不在盘上的
 *   进 missing 点名 —— 不装都收进去了；
 * - 解包落点：素材 → 输入根 `<包名>/…`，产物 → 产物根（撞名加序号后缀，不覆盖）；
 *   manifest 用完即弃 —— 契约在产物里；
 * - 重嵌失败（盒级手术放弃等）→ 报告里 rewritten=false 说破，产物照常落
 *   （只是这台机器上素材恢复不了，复用时 toast 自会点名）；
 * - 本模块不碰根表：路由层把 id 解成路径、把落点根注入进来（单发可测）。
 */
import fs from 'node:fs/promises'
import path from 'node:path'
import { SUPPORTED_EXTS, readProvenance } from './provenance.ts'
import { rewriteMp4Provenance, rewritePngProvenance } from './provenance-rewrite.ts'
import { ZipError, zipRead, zipWrite } from './zip.ts'

export class ShareError extends Error {
  constructor(readonly code: string, message: string, readonly status = 400) {
    super(message)
    this.name = 'ShareError'
  }
}

/** manifest 的包标识：解包侧验这一位，不是 neolab 分享包显式拒。 */
export const PACKAGE_APP = 'neolab-studio'

const MATERIAL_KEYS = ['refs', 'ref_images', 'ref_videos', 'ref_audios', 'first_frame', 'last_frame'] as const
export type MaterialKey = (typeof MATERIAL_KEYS)[number]

const KEY_KIND: Record<MaterialKey, string> = {
  refs: 'image', ref_images: 'image', first_frame: 'image', last_frame: 'image',
  ref_videos: 'video', ref_audios: 'audio',
}

export interface ShareManifest {
  v: 1
  app: string
  artifact: { file: string }
  materials: Array<{ origPath: string; file: string; kind: string }>
  missing: Array<{ path: string; name: string; kind: string }>
}

/** 安全名：basename + 不安全字符换下划线 + stem 截 48 + 扩展名保留（包只运字节，
 *  扩展名白名单不是这里的事 —— 素材能不能吃由引擎在引用那一刻说了算）。 */
function safeName(raw: string): string {
  const base = String(raw || '').replace(/\\/g, '/').split('/').pop()?.trim() || ''
  const dot = base.lastIndexOf('.')
  const stem = (dot >= 0 ? base.slice(0, dot) : base).replace(/[<>:"/\\|?*\u0000-\u001f]/g, '_').slice(0, 48) || 'file'
  const ext = dot >= 0 ? base.slice(dot) : ''
  return `${stem}${ext}`
}

function baseNameOf(raw: string): string {
  const parts = String(raw || '').replace(/\\/g, '/').split('/').filter(Boolean)
  return parts[parts.length - 1] || ''
}

async function statFile(p: string): Promise<boolean> {
  try { return (await fs.stat(p)).isFile() } catch { return false }
}

async function statDir(p: string): Promise<boolean> {
  try { return (await fs.stat(p)).isDirectory() } catch { return false }
}

/** 目录内不撞名的落点：撞了加 -1 / -2 …（不覆盖既有文件）。 */
async function uniquePath(dir: string, name: string): Promise<string> {
  const safe = safeName(name) || 'file'
  const dot = safe.lastIndexOf('.')
  const stem = dot > 0 ? safe.slice(0, dot) : safe
  const ext = dot > 0 ? safe.slice(dot) : ''
  let candidate = path.join(dir, safe)
  for (let i = 1; await statFile(candidate); i += 1) {
    candidate = path.join(dir, `${stem}-${i}${ext}`)
  }
  return candidate
}

/** 扫请求的素材位：值有单值字符串（首尾帧）与列表（refs / ref_*）两种形状。 */
function materialValues(request: Record<string, unknown>): Array<{ key: MaterialKey; value: string }> {
  const out: Array<{ key: MaterialKey; value: string }> = []
  for (const key of MATERIAL_KEYS) {
    const v = request[key]
    const list = typeof v === 'string' ? [v] : Array.isArray(v) ? v.map((x) => String(x ?? '')) : []
    for (const value of list) {
      const trimmed = value.trim()
      if (trimmed) out.push({ key, value: trimmed })
    }
  }
  return out
}

export interface BuiltPackage {
  zip: Buffer
  filename: string
  manifest: ShareManifest
}

/** 打包：读产物内嵌出处 → 收素材位 → zip。不在盘上的素材进 missing（路由层拿它进
 *  响应头点名）。resolve 是「id 形」素材值的兜底归一（路由层手里有根表；本模块不碰）。 */
export async function buildSharePackage(
  target: string,
  opts: { resolve?: (value: string) => Promise<string | null> } = {},
): Promise<BuiltPackage> {
  const data = await fs.readFile(target)
  const env = await readProvenance(target)
  if (!env) {
    throw new ShareError('share_package_no_provenance',
      `产物没有可读出的内嵌出处，没法打包：${baseNameOf(target)}`, 404)
  }
  const artifactName = safeName(baseNameOf(target))
  const missing: ShareManifest['missing'] = []
  const seen = new Set<string>()
  // 按磁盘文件收：同一文件被多个素材位指着也只收一份，origPath 各自记
  const collected: Array<{ disk: string; file: string; values: Array<{ key: MaterialKey; value: string }> }> = []
  const usedFiles = new Set<string>()
  for (const { key, value } of materialValues(env.request)) {
    if (seen.has(value)) continue
    seen.add(value)
    let disk: string | null = null
    try {
      const abs = path.resolve(value)
      if (await statFile(abs)) disk = abs
    } catch { disk = null }
    if (!disk && opts.resolve) disk = await opts.resolve(value)
    if (!disk) {
      missing.push({ path: value, name: baseNameOf(value) || value, kind: KEY_KIND[key] })
      continue
    }
    const hit = collected.find((c) => c.disk === disk)
    if (hit) {
      hit.values.push({ key, value })
      continue
    }
    let file = safeName(baseNameOf(disk))
    for (let i = 1; usedFiles.has(file); i += 1) {
      const dot = file.lastIndexOf('.')
      const stem = dot > 0 ? file.slice(0, dot) : file
      const ext = dot > 0 ? file.slice(dot) : ''
      file = `${stem}-${i}${ext}`
    }
    usedFiles.add(file)
    collected.push({ disk, file, values: [{ key, value }] })
  }
  const materials: ShareManifest['materials'] = []
  for (const c of collected) {
    for (const v of c.values) materials.push({ origPath: v.value, file: c.file, kind: KEY_KIND[v.key] })
  }
  const manifest: ShareManifest = { v: 1, app: PACKAGE_APP, artifact: { file: artifactName }, materials, missing }
  const entries = [
    { name: 'manifest.json', data: Buffer.from(JSON.stringify(manifest, null, 2), 'utf8') },
    { name: artifactName, data },
  ]
  for (const c of collected) {
    entries.push({ name: `materials/${c.file}`, data: await fs.readFile(c.disk) })
  }
  const stem = artifactName.slice(0, artifactName.length - path.extname(artifactName).length) || 'package'
  return { zip: zipWrite(entries), filename: `${stem}-neolab.zip`, manifest }
}

export interface ImportReport {
  /** 产物根里的落点名 */
  artifact: string
  /** 素材落点包名（输入根下的子目录） */
  pack: string
  /** 素材落了几件 */
  materials: number
  /** 当时就没打包的素材名（复用/运行时要重选） */
  missing: string[]
  /** 内嵌出处是否改写重嵌成功（false = 这台机器上素材恢复不了，报告说破） */
  rewritten: boolean
}

/** 把 request 素材位里的原路径逐条换成新本机路径：换得了的换，换不了的照旧
 *  （复用时 toast 自会说破）。返回换掉几条。 */
export function remapRequest(request: Record<string, unknown>, mapping: Map<string, string>): number {
  let hits = 0
  for (const key of MATERIAL_KEYS) {
    const v = request[key]
    if (typeof v === 'string') {
      const hit = mapping.get(v.trim())
      if (hit) { request[key] = hit; hits += 1 }
    } else if (Array.isArray(v)) {
      request[key] = v.map((x) => {
        const hit = typeof x === 'string' ? mapping.get(x.trim()) : undefined
        if (hit) hits += 1
        return hit ?? x
      })
    }
  }
  return hits
}

/** 解包：素材 → 输入根 <包名>、产物 → 产物根（撞名加后缀）、内嵌出处改写重嵌。
 *  manifest 验 `app` 标记 —— 不是 neolab 分享包显式拒；manifest 用完即弃（契约在产物里）。 */
export async function importSharePackage(
  zip: Buffer, hint: string, roots: { input: string; output: string },
): Promise<ImportReport> {
  let entries
  try {
    entries = zipRead(zip)
  } catch (exc) {
    throw new ShareError('share_package_invalid',
      `包读不开：${exc instanceof ZipError ? exc.message : String(exc)}`)
  }
  const manifestEntry = entries.find((e) => e.name === 'manifest.json')
  if (!manifestEntry) {
    throw new ShareError('share_package_invalid', '包里没有 manifest.json：这不是 neolab 分享包')
  }
  let manifest: ShareManifest
  try {
    manifest = JSON.parse(manifestEntry.data.toString('utf8')) as ShareManifest
  } catch {
    throw new ShareError('share_package_invalid', 'manifest.json 不是合法 JSON')
  }
  if (!manifest || manifest.v !== 1 || manifest.app !== PACKAGE_APP || !manifest.artifact?.file) {
    throw new ShareError('share_package_invalid', '不是 neolab 分享包（manifest 缺 v/app 标识或形状不对）')
  }
  const artifactEntry = entries.find((e) => e.name === manifest.artifact.file)
  if (!artifactEntry) {
    throw new ShareError('share_package_invalid', `manifest 点名的产物 ${manifest.artifact.file} 不在包里`)
  }
  const ext = path.extname(manifest.artifact.file).toLowerCase()
  if (!SUPPORTED_EXTS.has(ext)) {
    throw new ShareError('share_package_invalid', `产物扩展名嵌不住出处：${ext || '(无扩展名)'}`)
  }
  await fs.mkdir(roots.output, { recursive: true })
  // 素材落点包名：zip 名净化，撞了加序号（不覆盖上一包）
  const packBase = safeName(baseNameOf(hint).replace(/\.zip$/i, '')) || 'package'
  let pack = packBase
  for (let i = 1; await statDir(path.join(roots.input, pack)); i += 1) pack = `${packBase}-${i}`
  const packDir = path.join(roots.input, pack)
  await fs.mkdir(packDir, { recursive: true })
  const mapping = new Map<string, string>()
  // 按包内文件名去重：同一份素材被多个素材位指着（refs 与 first_frame 同文件）只落一份，
  // origPath 各自进映射 —— 落两份就是同一张图在输入根里出现两次
  const placedFiles = new Map<string, string>()
  for (const m of manifest.materials ?? []) {
    const entry = entries.find((e) => e.name === `materials/${m.file}`)
    if (!entry) continue // manifest 说有、包里却没有 = 坏包：跳过（复用时 toast 自会说破）
    let dest = placedFiles.get(m.file)
    if (!dest) {
      dest = await uniquePath(packDir, safeName(m.file))
      await fs.writeFile(dest, entry.data)
      placedFiles.set(m.file, dest)
    }
    const orig = String(m.origPath ?? '').trim()
    if (orig) mapping.set(orig, dest)
  }
  // 产物落点：产物根平铺、撞名加后缀
  const artifactDest = await uniquePath(roots.output, safeName(baseNameOf(manifest.artifact.file)))
  await fs.writeFile(artifactDest, artifactEntry.data)
  // 改写重嵌：request 里的原磁盘路径 → 新本机路径；改不了产物照常落、报告说破
  let rewritten = false
  const env = await readProvenance(artifactDest)
  if (env) {
    const request = { ...env.request }
    remapRequest(request, mapping)
    const payload = JSON.stringify({ v: env.v, request })
    const out = ext === '.png'
      ? rewritePngProvenance(artifactEntry.data, payload)
      : rewriteMp4Provenance(artifactEntry.data, payload)
    if (out) {
      const tmp = `${artifactDest}.tmp`
      await fs.writeFile(tmp, out)
      await fs.rename(tmp, artifactDest)
      rewritten = true
    }
  }
  return {
    artifact: path.basename(artifactDest),
    pack,
    materials: placedFiles.size,
    missing: (manifest.missing ?? []).map((m) => m.name).filter(Boolean),
    rewritten,
  }
}