/**
 * 配对路由：GET `/studio/pair`（面板数据）+ POST `/studio/pair/token`（出一枚一次性令牌）
 * + GET `/pair`（手机侧扫码落地页）。Python 参照实现 service.py 的对应三条。
 *
 * 落地页不依赖前端构建（手机浏览器直开）；错误码原样写在页面上，不粉饰成「配对失败」。
 * `/pair` 这条路径本身公开（不在 API_PATHS 里）—— 验的是二维码里的一次性令牌。
 */
import type { Context } from '@deepseek-ai/cordis'
import type { FastifyReply } from 'fastify'
import { studioOf } from '../kernel/seam.ts'
import { sendErr, sendJson } from '../kernel/http.ts'
import { PairingError, lanCandidates, primaryLanIp } from '../core/pairing.ts'

// 配对落地页配色与结构取自原桌面端 studio/web/studio/pair.html（逐字照搬）。
// 参考端把「过期 / 无效 / 没用过」并成一条提示，我们保留错误码原样上屏 —— 排障时要看得见码。
const PAIR_PAGE_STYLE = (
  ':root{color-scheme:dark}*{box-sizing:border-box}'
  + 'body{margin:0;min-height:100vh;display:flex;flex-direction:column;'
  + 'font-family:system-ui,-apple-system,\'PingFang SC\',\'Microsoft YaHei\',sans-serif;'
  + 'background:#0b0d12;color:#e8ecf4;'
  + 'padding:26px 20px calc(26px + env(safe-area-inset-bottom))}'
  + 'h1{font-size:21px;margin:0 0 6px}'
  + '.sub{color:#9fb0c8;font-size:14px;line-height:1.6;margin:0 0 22px}'
  + '.card{border:1px solid #22283a;border-radius:14px;background:#12151f;padding:18px}'
  + '.state{font-size:15px;line-height:1.7}'
  + '.state b{display:block;font-size:17px;margin-bottom:6px}'
  + '.ok b{color:#7ee2a8}.bad b{color:#ff9a8a}'
  + 'code{display:inline-block;margin-top:8px;padding:2px 8px;border-radius:6px;'
  + 'background:#1a1e28;border:1px solid #2a3040;color:#ff9a8a;font-size:12px;'
  + 'font-family:ui-monospace,Consolas,monospace;word-break:break-all}'
  + '.enter{display:block;margin-top:18px;padding:14px 18px;border-radius:12px;'
  + 'background:#2b6ef2;color:#fff;text-align:center;text-decoration:none;font-size:17px}'
  + '.link{margin-top:16px;font-size:12px;color:#7d8aa5;word-break:break-all}'
)

/** Python html.escape(quote=True) 同口径：& < > " ' 五枚。 */
function escapeHtml(text: string): string {
  return String(text ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#x27;')
}

/**
 * 配对落地页：成功给「进入 Neo Studio」入口并 1 秒内跳带握手 token 的地址；
 * 失败把错误码原样写在页面上。
 */
function pairPage(reply: FastifyReply, code: string, message: string, status: number, target = ''): void {
  const ok = code === 'pair_ok'
  const head = ok ? '配对成功' : '二维码已过期或链接无效'
  let jump = ''
  if (target) {
    const safe = escapeHtml(target)
    jump = `<a class="enter" href="${safe}">进入 Neo Studio</a>`
      + `<meta http-equiv="refresh" content="1;url=${safe}">`
      + `<script>location.replace(${JSON.stringify(target)});</script>`
  }
  const page = (
    '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
    + '<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">'
    + `<title>连接 Neo Studio</title><style>${PAIR_PAGE_STYLE}</style></head><body>`
    + '<h1>连接 Neo Studio</h1>'
    + '<p class="sub">手机与电脑需连同一个 WiFi。</p>'
    + '<div class="card">'
    + `<div class="state ${ok ? 'ok' : 'bad'}"><b>${head}</b>`
    + `${escapeHtml(message)}<br><code>${escapeHtml(code)}</code></div>`
    + `${jump}`
    + '<div class="link">配对链接即凭据，过期或用过之后需要回电脑重新出码。</div>'
    + '</div></body></html>'
  )
  reply.status(status).header('Cache-Control', 'no-store').type('text/html; charset=utf-8').send(page)
}

export const pairingPlugin = {
  name: 'studio-pairing',
  inject: ['studio'],
  apply(ctx: Context): void {
    const svc = studioOf(ctx)

    // 配对面板数据：出码基址 + 长期直链 + 网卡顺序（局域网没开就明说）。
    svc.http.get('/studio/pair', async (_req, reply) => {
      const loopback = svc.host === '127.0.0.1'
      const lanIps = loopback ? [] : await lanCandidates()
      const lanIp = lanIps.length ? lanIps[0] : ''
      const base = lanIp || '127.0.0.1'
      sendJson(reply, {
        listen: loopback ? 'loopback' : 'lan',
        lan_ip: lanIp,
        lan_ips: lanIps,
        loopback_url: `http://127.0.0.1:${svc.port}/`,
        pair_base: `http://${base}:${svc.port}/pair`,
        direct_url: `http://${base}:${svc.port}/?neo_token=${svc.token}`,
        ttl: svc.pairing.ttl,
        note: lanIp
          ? '同一局域网的设备扫码即可 · 令牌 5 分钟过期、用过即作废'
          : '局域网监听未开启：只有本机能访问',
      })
    })

    // 出一枚一次性配对令牌（二维码内容）。局域网没开 = 显式拒绝，不退回 127.0.0.1 的假码。
    svc.http.post('/studio/pair/token', async (_req, reply) => {
      if (svc.host === '127.0.0.1') {
        sendErr(reply, 'pair_listen_disabled',
          '局域网监听未开启：设置里把监听切成全部网卡并保存后重开服务', 409)
        return
      }
      const lanIp = await primaryLanIp()
      if (!lanIp) {
        sendErr(reply, 'pair_no_lan_ip', '找不到可出码的局域网地址（本机没有私网 IPv4）', 409)
        return
      }
      const issued = svc.pairing.issue()
      issued.lan_ip = lanIp
      issued.pair_url = `http://${lanIp}:${svc.port}/pair?token=${String(issued.pair_token)}`
      sendJson(reply, issued, 201)
    })

    // 手机侧扫码落地页：验中一次性令牌才交出长期握手 token（这条路径本身公开）。
    svc.http.get('/pair', (req, reply) => {
      const query = new URLSearchParams(String(req.url ?? '').split('?')[1] ?? '')
      const token = query.get('token') ?? ''
      try {
        svc.pairing.redeem(token)
      } catch (exc) {
        if (exc instanceof PairingError) {
          pairPage(reply, exc.code, exc.message, 403)
          return
        }
        throw exc
      }
      const hostHeader = String(req.headers.host ?? '')
      const hostIp = hostHeader.split(':')[0] || '127.0.0.1'
      const target = `http://${hostIp}:${svc.port}/?neo_token=${svc.token}`
      pairPage(reply, 'pair_ok', '配对成功，正在进入', 200, target)
    })
  },
}