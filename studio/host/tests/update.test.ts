import { afterEach, describe, expect, it } from 'vitest'
import fs from 'node:fs'
import { Readable } from 'node:stream'
import {
  compareSemver, checkUpdate, downloadInstaller, downloadProgress,
  resetUpdateState, type UpdateInfo,
} from '../src/core/update.ts'

const realFetch = globalThis.fetch

function jsonResponse(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: new Headers(),
    json: async () => body,
  } as unknown as Response
}

function streamResponse(chunks: Buffer[], contentLength: number): Response {
  return {
    ok: true,
    status: 200,
    headers: new Headers({ 'content-length': String(contentLength) }),
    body: Readable.from(chunks),
  } as unknown as Response
}

function info(partial: Partial<UpdateInfo> = {}): UpdateInfo {
  return {
    current: '0.1.0', latest: '0.2.0', has_update: true,
    url: '', asset_url: 'https://example.com/setup.exe',
    asset_name: 'test-setup.exe', published_at: '', notes: '',
    ...partial,
  }
}

describe('update（host 驱动更新机制：版本比对 + release 检查 + 下载进度）', () => {
  afterEach(() => {
    globalThis.fetch = realFetch
    resetUpdateState()
  })

  it('compareSemver：数值逐位比，缺位按 0，v 前缀不计', () => {
    expect(compareSemver('0.1.1', '0.1.0')).toBe(1)
    expect(compareSemver('0.1.0', '0.1.1')).toBe(-1)
    expect(compareSemver('0.1.0', '0.1.0')).toBe(0)
    expect(compareSemver('1.0.0', '0.9.9')).toBe(1)
    expect(compareSemver('0.1', '0.1.0')).toBe(0)
    expect(compareSemver('v0.2.0', '0.1.0')).toBe(1)
    expect(compareSemver('0.1.0-rc1', '0.1.0')).toBe(0)
  })

  it('checkUpdate：解析最新 release 并与本机版本比（has_update 判 + 安装包资产认 setup*.exe）', async () => {
    globalThis.fetch = async () => jsonResponse({
      tag_name: 'v0.2.0',
      html_url: 'https://github.com/neoneo-ai/neolab/releases/tag/v0.2.0',
      published_at: '2026-12-31T00:00:00Z',
      body: 'release notes',
      assets: [
        { name: 'NeoStudio-portable.zip', browser_download_url: 'https://example.com/portable.zip' },
        { name: 'Neo.Studio_0.2.0_x64-setup.exe', browser_download_url: 'https://example.com/setup.exe' },
      ],
    })
    const got = await checkUpdate(true)
    expect(got.latest).toBe('0.2.0')
    expect(got.current).toBe('0.1.0')
    expect(got.has_update).toBe(true)
    // 资产排序里 zip 在前也认得出 setup*.exe（不拿 zip 当安装包）
    expect(got.asset_url).toBe('https://example.com/setup.exe')
    expect(got.asset_name).toBe('Neo.Studio_0.2.0_x64-setup.exe')
    expect(got.url).toBe('https://github.com/neoneo-ai/neolab/releases/tag/v0.2.0')
  })

  it('checkUpdate：本机已是最新 → has_update=false', async () => {
    globalThis.fetch = async () => jsonResponse({ tag_name: 'v0.1.0', assets: [] })
    const got = await checkUpdate(true)
    expect(got.has_update).toBe(false)
    expect(got.latest).toBe('0.1.0')
  })

  it('checkUpdate：404 → 显式 update_repo_unreachable（私有仓 / 离线，不静默）', async () => {
    globalThis.fetch = async () => jsonResponse({ message: 'Not Found' }, 404)
    await expect(checkUpdate(true)).rejects.toMatchObject({ code: 'update_repo_unreachable' })
  })

  it('checkUpdate：网络不可达 → update_check_failed', async () => {
    globalThis.fetch = async () => { throw new Error('ECONNREFUSED') }
    await expect(checkUpdate(true)).rejects.toMatchObject({ code: 'update_check_failed' })
  })

  it('checkUpdate：结果缓存 1 小时 —— 不 force 不重打 GitHub，force 破缓存', async () => {
    let calls = 0
    globalThis.fetch = async () => { calls += 1; return jsonResponse({ tag_name: 'v0.2.0', assets: [] }) }
    await checkUpdate(true)
    expect(calls).toBe(1)
    await checkUpdate(false)
    expect(calls).toBe(1)
    await checkUpdate(true)
    expect(calls).toBe(2)
  })

  it('downloadInstaller：流式落临时目录，进度内存态翻 done（received 如实）', async () => {
    const chunk = Buffer.alloc(1024, 7)
    globalThis.fetch = async () => streamResponse([chunk, chunk], 2048)
    const p = await downloadInstaller(info())
    expect(p.phase).toBe('done')
    expect(p.received).toBe(2048)
    expect(fs.existsSync(p.path)).toBe(true)
    expect(fs.statSync(p.path).size).toBe(2048)
    expect(downloadProgress().phase).toBe('done')
    fs.rmSync(p.path)
  })

  it('downloadInstaller：Release 上没有安装包资产 → update_asset_missing（显式，不假装）', async () => {
    globalThis.fetch = async () => streamResponse([], 0)
    const p = await downloadInstaller(info({ asset_url: '', asset_name: '' }))
    expect(p.phase).toBe('failed')
    expect(p.error).toBe('update_asset_missing')
  })

  it('downloadInstaller：装中再发 = 回当前态不叠发；done 再发不重下', async () => {
    const chunk = Buffer.alloc(512, 3)
    let calls = 0
    globalThis.fetch = async () => { calls += 1; return streamResponse([chunk], 512) }
    const first = downloadInstaller(info())
    const during = downloadInstaller(info())
    expect((await during).phase).toBe('downloading')
    expect((await first).phase).toBe('done')
    expect(calls).toBe(1)
    // done 之后再发：文件在盘，直接回 done，不再打 GitHub
    const again = await downloadInstaller(info())
    expect(again.phase).toBe('done')
    expect(calls).toBe(1)
    fs.rmSync(again.path)
  })
})