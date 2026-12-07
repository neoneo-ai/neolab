// 临时探针：用 Edge headless + CDP 量生成页真实档位（chip 壳 / 件边框 / 参数壳关键值 / 模型面板分档）。
const PORT = 9333;
const BASE = `http://127.0.0.1:${PORT}`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const MEASURE = `(() => {
  const cs = (el) => getComputedStyle(el);
  const out = {};
  const chips = Array.from(document.querySelectorAll('.ns-gen-chips .ns-chip'));
  // 1) 初始（一次都不点）：参数壳上的关键值要就是家族出厂档
  const param = chips.find((c) => c.textContent.indexOf('步') >= 0);
  out.paramValueAtInit = param ? param.querySelector('.ns-chip-value').textContent : null;
  // 2) 一体胶囊：壳一副边，壳里的件不许自己画框（UA button 边框是那些格子的由来）
  const group = document.querySelector('.ns-gen-chips .ns-chip-group');
  if (group) {
    out.group = { w: group.offsetWidth, h: group.offsetHeight, fs: cs(group).fontSize,
      radius: cs(group).borderTopLeftRadius, border: cs(group).borderTopWidth };
    out.parts = Array.from(group.querySelectorAll('.ns-chip-part')).map((p) => {
      const s = cs(p);
      return { cls: p.className.replace('ns-chip-part', '').trim(), w: p.offsetWidth,
        bt: s.borderTopWidth, br: s.borderRightWidth, bb: s.borderBottomWidth, bl: s.borderLeftWidth,
        ap: s.appearance };
    });
  }
  // 3) 模型面板分档：核心行 + VAE 两格一行 + 扩展默认收起
  const model = chips[0];
  if (model) {
    model.click();
    const rows = document.querySelector('.ns-model-rows');
    if (rows) {
      const vis = (n) => Array.from(rows.querySelectorAll(n)).filter((x) => !x.hidden && x.offsetParent !== null);
      out.rowsBeforeAdv = vis('.ns-model-row').length;
      const pair = rows.querySelector('.ns-model-pair');
      out.pairRows = pair ? pair.querySelectorAll('.ns-model-row').length : 0;
      const adv = rows.querySelector('.ns-model-adv');
      out.advHidden = adv ? adv.hidden : null;
      out.advRows = adv ? adv.querySelectorAll('.ns-model-row').length : 0;
      out.advVisible = adv ? adv.offsetParent !== null : null;
      const toggle = rows.querySelector('.ns-model-adv-toggle');
      out.toggleText = toggle ? toggle.textContent.trim() : null;
      if (toggle) { toggle.click(); out.advVisibleAfterClick = adv.offsetParent !== null; }
      out.auxTitle = rows.querySelector('.ns-model-aux-title') ? rows.querySelector('.ns-model-aux-title').textContent.trim() : null;
      out.auxFs = rows.querySelector('.ns-model-aux-title') ? cs(rows.querySelector('.ns-model-aux-title')).fontSize : null;
    }
    model.click();
  }
  out.chipWidths = chips.map((c) => c.offsetWidth);
  // 4) chip 行摆得下吗：整行（含生成钮）宽度不许越过输入卡内边
  const row = document.querySelector('.ns-gen-chips');
  const card = row ? (row.closest('.ns-gen-input') || row.parentElement) : null;
  if (row && card) {
    const cb = card.getBoundingClientRect();
    const cp = cs(card);
    const gapPx = parseFloat(cs(row).columnGap || cs(row).gap) || 0;
    const run = document.querySelector('.ns-gen-run');
    const kids = Array.from(row.children);
    const chipsW = kids.reduce((s, c) => s + c.offsetWidth, 0) + gapPx * Math.max(0, kids.length - 1);
    const need = Math.round(chipsW + gapPx + (run ? run.offsetWidth : 0));
    out.row = { clientW: Math.round(row.clientWidth), scrollW: Math.round(row.scrollWidth),
      rowH: Math.round(row.offsetHeight), chipsW: Math.round(chipsW),
      overflowX: cs(row).overflowX, flexWrap: cs(row).flexWrap, gap: cs(row).gap };
    out.cardInnerW = Math.round(cb.width - parseFloat(cp.paddingLeft) - parseFloat(cp.paddingRight));
    out.runBtnW = run ? Math.round(run.offsetWidth) : null;
    out.needW = need;
    out.fitGapPx = out.cardInnerW - need;   // 负数就是摆不下
  }
  return JSON.stringify(out);
})()`;

async function main() {
  let ver = null;
  for (let i = 0; i < 40 && !ver; i++) {
    try { ver = await (await fetch(BASE + "/json/version")).json(); } catch { await sleep(400); }
  }
  if (!ver) throw new Error("devtools 端口没起来");
  const url = `http://127.0.0.1:8765/index.html?cb=${Date.now()}#/image`;
  const target = await (await fetch(BASE + "/json/new?" + encodeURIComponent(url), { method: "PUT" })).json();
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener("open", r));
  let id = 0;
  const pending = new Map();
  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
  });
  const send = (method, params = {}) => new Promise((res) => {
    const n = ++id;
    pending.set(n, res);
    ws.send(JSON.stringify({ id: n, method, params }));
  });
  const evalJs = async (expression) => {
    const r = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    if (r.result?.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails));
    return r.result?.result?.value;
  };
  await send("Page.enable");
  await send("Runtime.enable");
  const results = {};
  for (const page of ["image", "video"]) {
    await send("Page.navigate", { url: `http://127.0.0.1:8765/index.html?cb=${Date.now()}#/ ${page}`.replace(" ", "") });
    let data = null;
    for (let i = 0; i < 40 && !data; i++) {
      await sleep(300);
      try {
        const raw = await evalJs(`document.querySelectorAll('.ns-gen-chips').length`);
        if (raw === 1) data = JSON.parse(await evalJs(MEASURE));
      } catch { /* 页面还在起 */ }
    }
    results[page] = data ?? "NO DATA";
  }
  console.log(JSON.stringify(results, null, 2));
  ws.close();
}
main().catch((e) => { console.error("PROBE FAIL", e?.message ?? e); process.exit(1); });
