/**
 * M13 3D 姿势判据（纯逻辑 + 页面契约）：桥的名单与入站闸 / 控制图挑档 / 落盘名闸 /
 * 桥请求的回复与超时 / 姿势→编辑页的交接 / 注册表与样式接线。
 *
 * 口径钉在 lib/pose-bridge.ts 与 lib/pose-handoff.ts 两层（DOM 与请求在 views/pose.ts，不进 Node）：
 *   1) 桥的名单与后端 app/neostudio/pose.py 的 BRIDGE_MESSAGES 逐字同名 —— 名单是姿势包、宿主、
 *      后端测试三处共用的契约，改一处就要三处崩；
 *   2) 入站闸：来源不是本页这张 iframe 不收，origin 不同源不收，桥外的 postMessage 不收；
 *   3) 控制图挑档：骨架 > 深度 > 法线 > 线稿 > 剪影，只有 shaded 的那一批没有控制图；
 *   4) 落盘名闸与后端 _clean_scene_name / _clean_export_label 同一口径（Windows 禁字符、点号收尾）；
 *   5) 桥请求：回复只认回复端口，不回包走超时（一次点击不许把面板锁死）；
 *   6) 交接：取一次就没了、过期不取、坐标归一成 gallery/Pose/<文件>；
 *   7) 接线：注册表把姿势页置为 ready 且不出顶栏页签、main 映射 renderPose、引擎六条接口齐、
 *      编辑页认交接、样式类在 styles.css 里都有、姿势包目录不被 .gitignore 吃掉。
 * 真伺服与导出落盘由 tests/test_pose.py 跑；本文件只钉纯逻辑与页面契约。
 * 跑法：npm run test:js
 */
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  BRIDGE, BRIDGE_MESSAGES, CALL_TIMEOUT_MS, CONTROL_FORMAT_ORDER, CONTROL_LOCK_PROMPT,
  MAX_SET_FILES, PHOTO3D_ENGINE_KEY, PHOTO3D_ENGINE_STATIC, POSE_DIST_URL, POSE_SANDBOX,
  acceptBridgeMessage, controlFileFor, controlFormatFor, exportLabel, isPoseStatusShape, isShadedOnly,
  parsePoseCaps, requestViaChannel, sceneNameOk, unwrapCallReply,
} from "../../.tmp-m7/lib/pose-bridge.js";

/* 宿主面板档（hostUi=true）的纯口径：库筛选 / 分组 / 分页 / 道具名解析 / 标准素体白名单 */
import {
  DEFAULT_CHAR_KEY, DEFAULT_LOOK_KEY, DEFAULT_VIEW_KEY, LIB_PAGE, PROP_PAGE_KEY, PROP_PAGE_SIZE,
  libFilter, libGroups, libPage, libTagsOf, originClass, originLabel, previewOf, propPage,
  propSourceOf, propSourceRows, resolvePropChoice, standardCharOptions,
} from "../../.tmp-m7/lib/pose-bridge.js";

import {
  POSE_HANDOFF_TTL_MS, clearPoseHandoff, peekPoseHandoff, poseAssetId, poseTargetMp,
  setPoseHandoff, takePoseHandoff,
} from "../../.tmp-m7/lib/pose-handoff.js";

const repoRoot = new URL("../../../", import.meta.url);
const read = (rel) => readFileSync(new URL(rel, repoRoot), "utf8");
/* 姿势页拆成子目录（与画布页同一形态：context/widgets/chrome/library/props/meta/export/page），
   页面契约钉的是整页那一族，逐文件读一遍并成一份再判 */
const readPose = () => ["context", "widgets", "chrome", "library", "props", "meta", "export", "page"]
  .map((name) => read(`web/src/views/pose/${name}.ts`))
  .join("\n");

/* ---------- 1) 桥的名单：与后端逐字同名 ---------- */
{
  const py = read("app/neostudio/pose.py");
  for (const msg of BRIDGE_MESSAGES) {
    assert.ok(py.includes(`"${msg}"`), `后端桥名单缺 ${msg}`);
  }
  assert.equal(BRIDGE_MESSAGES.length, 7);
  assert.equal(BRIDGE.ready, "pose:ready");
  assert.equal(BRIDGE.theme, "pose:theme");
  assert.equal(BRIDGE.call, "pose:call");
  assert.equal(BRIDGE.saveScene, "pose:save-scene");
  assert.equal(BRIDGE.openScene, "pose:open-scene");
  assert.equal(BRIDGE.exportImage, "pose:export-image");
  assert.equal(BRIDGE.state, "pose:state");
  // 入口页必须有目录深度：产物是 base:'./' 的相对 import
  assert.equal(POSE_DIST_URL, "/pose-dist/index.html");
  assert.equal(POSE_SANDBOX, "allow-scripts allow-same-origin allow-downloads");
  assert.equal(MAX_SET_FILES, 12);
  assert.equal(CALL_TIMEOUT_MS, 15000);
  assert.equal(PHOTO3D_ENGINE_STATIC, "skeleton");
  assert.ok(PHOTO3D_ENGINE_KEY.length > 0);
}

/* ---------- 2) 入站闸：来源 + origin + 名单，三条都过才收 ---------- */
{
  const frameWin = { name: "frame" };
  const origin = "http://127.0.0.1:8765";
  assert.equal(acceptBridgeMessage({ source: frameWin, origin, data: { type: BRIDGE.ready } }, frameWin, origin), true);
  assert.equal(acceptBridgeMessage({ source: {}, origin, data: { type: BRIDGE.ready } }, frameWin, origin), false,
    "来源不是本页这张 iframe 就不收");
  assert.equal(acceptBridgeMessage({ source: frameWin, origin: "http://evil.test", data: { type: BRIDGE.ready } }, frameWin, origin), false,
    "origin 不同源就不收");
  assert.equal(acceptBridgeMessage({ source: frameWin, origin, data: { type: "who:knows" } }, frameWin, origin), false,
    "桥外的消息不收");
  assert.equal(acceptBridgeMessage({ source: frameWin, origin, data: {} }, frameWin, origin), false);
  assert.equal(acceptBridgeMessage({ source: frameWin, origin, data: { type: BRIDGE.state } }, null, origin), false,
    "画布还没挂上（没有帧窗口）时一条都不收");
}

/* ---------- 3) 桥的能力位：键位与后端 BRIDGE_CAPS 同名，缺项落 False ---------- */
{
  const py = read("app/neostudio/pose.py");
  const caps = parsePoseCaps({ caps: { pose: true, export: true, scene: true, hostUi: true } });
  for (const key of Object.keys(caps)) {
    assert.ok(py.includes(`"${key}"`), `后端 BRIDGE_CAPS 没有这一键：${key}`);
  }
  /* hostUi 是宿主面板档的总闸，不许在这一份测试里写死成 False：后端声明 True → 宿主原样镜像进
     pose:theme → 页面 ui/hostMode.js 把 <html data-host-ui> 钉住，产物 CSS 的
     html[data-host-ui] 规则收起 #toolbar / #rigPanel / 各 aside / #hint。
     旧后端进程带着 hostUi=False 回来时，页面会把入口页首帧自己打上的标记**撤掉** ——
     左侧那套单机 demo 工具栏盖回画布，两份控件抢同一块画布（这一条就是那条回归的钉子）。 */
  assert.equal(caps.hostUi, true, "宿主面板档：hostUi 必须原样镜像后端给的 True");
  assert.ok(/"hostUi":\s*True/.test(py), "后端 BRIDGE_CAPS 没声明 hostUi=True，页面不会收起自己的控件");
  assert.equal(parsePoseCaps({ caps: {} }).hostUi, false, "旧后端不带这一键时落 False，不许崩");
  assert.equal(caps.photo3d, false);

/* ---------- 4) 控制图挑档与落盘名闸 ---------- */
{
  assert.deepEqual(CONTROL_FORMAT_ORDER, ["skeleton", "depth", "normal", "lineart", "silhouette"]);
  assert.equal(controlFormatFor(["shaded", "depth", "skeleton"]), "skeleton");
  assert.equal(controlFormatFor(["shaded", "depth"]), "depth");
  assert.equal(controlFormatFor(["shaded"]), "");
  assert.equal(isShadedOnly(["shaded"]), true, "只有渲染图的那一批没有控制图");
  assert.equal(isShadedOnly(["shaded", "lineart"]), false);
  // 落盘顺序 = 请求顺序，控制图取同下标
  assert.equal(controlFileFor(["depth", "skeleton"], ["pose_depth.png", "pose_skeleton.png"]), "pose_skeleton.png");
  assert.equal(controlFileFor(["depth"], []), "");
  assert.equal(controlFileFor(["shaded"], ["pose_shaded.png"]), "");
  assert.ok(CONTROL_LOCK_PROMPT.depth.includes("depth structure"));
  assert.equal(CONTROL_LOCK_PROMPT.skeleton, undefined, "骨架句由编辑页姿势模式自己认，两处不各存一份");

  assert.equal(sceneNameOk("坐姿 参考"), true);
  assert.equal(sceneNameOk("a".repeat(64)), true);
  assert.equal(sceneNameOk("a".repeat(65)), false);
  assert.equal(sceneNameOk(""), false);
  assert.equal(sceneNameOk("   "), false);
  assert.equal(sceneNameOk("坐姿.."), false, "点号收尾在 Windows 上是坑");
  assert.equal(sceneNameOk("a:b"), false);
  assert.equal(sceneNameOk("a/b"), false);
  assert.equal(sceneNameOk("a\\b"), false);
  assert.equal(sceneNameOk("a<b"), false);
  assert.equal(sceneNameOk("a|b"), false);
  assert.equal(sceneNameOk("a?b"), false);
  assert.equal(sceneNameOk("a\nb"), false);

  assert.equal(exportLabel("pose_01"), "pose_01");
  assert.equal(exportLabel(""), "pose", "空标签落默认名");
  // 带路径的标签只取最后一段（与后端 _clean_export_label 同一口径：不让标签把落点带出 Pose 目录）
  assert.equal(exportLabel("a/b"), "b");
  assert.equal(exportLabel("deep/path/sword"), "sword");
  assert.equal(exportLabel("x".repeat(65)), "pose");
  assert.equal(exportLabel("a:b"), "pose");
}

/* ---------- 5) 桥请求：回复只认回复端口，不回包走超时 ---------- */
{
  const posted = [];
  const mk = (type, payload) => {
    const port1 = { onmessage: null, onmessageerror: null };
    const port2 = { id: "p2" };
    const timers = [];
    const promise = requestViaChannel({
      post: (t, p, port) => posted.push({ t, p, port }),
      channel: { port1, port2 },
      timeout: (fn, ms) => { timers.push({ fn, ms }); return timers.length; },
      clear: () => {},
      type, payload,
    });
    return { promise, port1, port2, timers };
  };

  const a = mk(BRIDGE.saveScene, {});
  assert.deepEqual(posted.at(-1).t, BRIDGE.saveScene);
  assert.equal(posted.at(-1).port, a.port2, "请求要带回复端口：回复只落在这条端口上");
  a.port1.onmessage({ data: { scene: { v: 1 } } });
  const got = await a.promise;
  assert.deepEqual(got, { scene: { v: 1 } });

  const b = mk(BRIDGE.call, { action: "snapshot" });
  assert.equal(b.timers.length, 1);
  assert.equal(b.timers[0].ms, CALL_TIMEOUT_MS, "页面不回包要按封顶解锁");
  b.timers[0].fn();
  await assert.rejects(b.promise, /pose_timeout/);

  const c = mk(BRIDGE.exportImage, {});
  c.port1.onmessageerror?.({});
  await assert.rejects(c.promise, /pose_reply_unreadable/);

  assert.deepEqual(unwrapCallReply({ ok: true, data: { files: [{ name: "x" }] } }), { files: [{ name: "x" }] });
  assert.deepEqual(unwrapCallReply({ ok: true }), {});
  assert.throws(() => unwrapCallReply({ ok: false, error: "没有素体" }), /没有素体/);
  assert.throws(() => unwrapCallReply(null), /pose_call_rejected/);
}

/* ---------- 6) 姿势 → 编辑页的交接：取一次就没了、过期不取 ---------- */
{
  clearPoseHandoff();
  assert.equal(takePoseHandoff(), null);
  setPoseHandoff({ mode: "pose", id: "gallery/Pose/pose_depth.png", width: 512, height: 512, prompt: "lock depth" });
  assert.equal(peekPoseHandoff()?.id, "gallery/Pose/pose_depth.png");
  const first = takePoseHandoff();
  assert.equal(first?.id, "gallery/Pose/pose_depth.png");
  assert.equal(takePoseHandoff(), null, "取一次就没了：刷新编辑页不该再塞一次");
  assert.equal(peekPoseHandoff(), null);

  setPoseHandoff({ mode: "pose", id: "gallery/Pose/a.png", width: 512, height: 512, prompt: "" });
  assert.equal(takePoseHandoff(Date.now() + POSE_HANDOFF_TTL_MS + 1000), null, "过期就不取");

  assert.equal(poseAssetId("Pose", "pose_depth.png"), "gallery/Pose/pose_depth.png");
  assert.equal(poseAssetId("", "x.png"), "gallery/Pose/x.png");
  assert.equal(poseAssetId("Pose", "gallery/Pose/x.png"), "gallery/Pose/x.png");
  assert.equal(poseAssetId("Pose", ""), "");

  assert.equal(poseTargetMp(512, 512), 0.3);
  assert.equal(poseTargetMp(1024, 1024), 1);
  assert.equal(poseTargetMp(4096, 4096), 4, "方形封顶 4MP");
  assert.equal(poseTargetMp(0, 512), 0, "尺寸读不到就不改目标像素");
}

  assert.equal(caps.mesh, false);
  assert.equal(caps.pano, false);
  assert.equal(parsePoseCaps(null).export, false, "读不到状态时按 False 落，不猜能力");
  assert.equal(parsePoseCaps({}).pose, false);

/* ---------- 7) 接线：注册表 / 路由 / 引擎接口 / 编辑页 / 样式 / 打包 ---------- */
{
  const registry = read("web/src/lib/registry.ts");
  const poseBlock = registry.slice(registry.indexOf('id: "pose"'), registry.indexOf('id: "pose"') + 320);
  assert.ok(registry.includes('id: "pose"'), "注册表没有姿势页这一条");
  assert.ok(poseBlock.includes("ready: true"), "姿势页要置为 ready，否则路由落回首页");
  assert.ok(poseBlock.includes('section: "create"'), "姿势卡要落在创作板块");
  assert.ok(!poseBlock.slice(0, 120).includes("tab:"), "姿势页不出顶栏页签（首页卡进）");

  const main = read("web/src/main.ts");
  assert.ok(main.includes("renderPose") && main.includes("pose: renderPose"), "main 没把姿势页挂进 RENDERERS");

  /* 路由查页只走 ROUTES：姿势页不出顶栏页签，拿页签那张表（PAGES）查它就是 undefined.render ——
     首页卡点下去与队列面板「到该页」都不经过页签，那一发正是「Cannot read properties of undefined
     (reading 'render')」。查页表按 ready 建、不按 tab 建，且不许留 `!` 硬断言。 */
  assert.ok(main.includes("ROUTES"), "main 没有按 ready 建的路由表（ROUTES）");
  assert.ok(!main.includes("PAGES.find("), "main 还在用顶栏页签那张表查页（卡点下去必崩）");
  assert.ok(!/RENDERERS\[[^\]]*\]!\./.test(main), "main 用 ! 硬断言查页实现——缺实现要落可见提示，不许抛 TypeError");
  assert.ok(/这一页还没有实现/.test(main), "查不到页没有可见提示");

  const engine = read("web/src/engine.ts");
  for (const api of ["poseStatus", "poseScenes", "poseScene", "poseSceneSave", "poseSceneDelete",
                     "poseExportImage", "poseExportSet"]) {
    assert.ok(engine.includes(api), `引擎客户端缺 ${api}`);
  }
  assert.ok(engine.includes("/studio/pose/status") && engine.includes("/studio/pose/export_set"));
  /* 删除走独立一条路由：把 `_delete` 混进场景对象再存一次，后端不认这个键，盘上那份原样留着 */
  assert.ok(engine.includes("/studio/pose/scene/delete"), "引擎客户端没有删除姿势那条路由");
  assert.ok(!/_delete\s*:\s*true/.test(readPose()), "姿势页还在用 `_delete` 混进场景对象当删除");
  assert.ok(read("app/neostudio/pose.py").includes('post(API + "/scene/delete")'),
            "后端没有删除姿势那条路由");

  const edit = read("web/src/views/edit.ts");
  assert.ok(edit.includes("takePoseHandoff") && edit.includes('setMode("pose")'), "编辑页不认姿势交接");
  assert.ok(edit.includes("mediaTake"), "控制图要走 take 进输入根才有 path");

  const css = read("web/src/styles.css");
  for (const cls of [".ns-pose", ".ns-pose-stage", ".ns-pose-frame", ".ns-pose-dock", ".ns-pose-dock-right",
                     ".ns-pose-pop", ".ns-pose-pop-right", ".ns-pose-btn", ".ns-pose-btn-primary",
                     ".ns-pose-name", ".ns-pose-sel", ".ns-pose-list", ".ns-pose-item", ".ns-pose-item-on",
                     ".ns-pose-formats", ".ns-pose-format", ".ns-pose-state", ".ns-pose-notice",
                     ".ns-pose-empty", ".ns-pose-hint", ".ns-pose-file", ".ns-pose-list-search",
                     /* 宿主面板档（hostUi=true）新添的两扇弹窗与筛选 chip */
                     ".ns-pose-chip", ".ns-pose-chip-on", ".ns-pose-lib-filters", ".ns-pose-lib-sep",
                     ".ns-pose-libpane", ".ns-pose-lib-preset", ".ns-pose-lib-local", ".ns-pose-lib-grid",
                     ".ns-pose-lib-card", ".ns-pose-lib-thumb", ".ns-pose-lib-noimg", ".ns-pose-lib-label",
                     ".ns-pose-lib-tags", ".ns-pose-lib-origin-badge", ".ns-pose-lib-search",
                     ".ns-pose-proppane", ".ns-pose-prop-grid", ".ns-pose-prop-card", ".ns-pose-prop-thumb",
                     ".ns-pose-prop-pager", ".ns-pose-prop-page", ".ns-pose-prop-search", ".ns-pose-prop-added",
                     ".ns-pose-pose-list", ".ns-pose-row-origin", ".ns-pose-item-label", ".ns-pose-blank",
                     ".ns-pose-item-name", ".ns-pose-item-acts", ".ns-pose-prop-page-dots"]) {
    assert.ok(css.includes(cls), `样式缺 ${cls}`);
  }

  const py = read("app/neostudio/pose.py");
  for (const route of ["/status", "/scenes", "/scene", "/export_image", "/export_set"]) {
    assert.ok(py.includes(`API + "${route}"`), `后端缺路由 ${route}`);
  }
  assert.ok(py.includes('DIST_PREFIX = "/pose-dist"') && py.includes('MODELS_PREFIX = "/models"'));
  assert.ok(py.includes('".wasm": "application/wasm"'), "wasm 类型不修就是 Chrome 拒绝执行");
  assert.ok(py.includes('".glb": "model/gltf-binary"'));
  assert.ok(py.includes("MAX_SET_FILES = 12"));

  const paths = read("app/neostudio/paths.py");
  assert.ok(paths.includes("def pose_dist_dirs") && paths.includes("def packaged_pose_dir"));
  assert.ok(paths.includes("NEO_STUDIO_PACKAGED_POSE"));

  const gitignore = read(".gitignore");
  assert.ok(!/^\/?pose\//m.test(gitignore), "姿势包是随包资产，不能被 .gitignore 吃掉");

  const build = read("packaging/build.ps1");
  assert.ok(build.includes("pose"), "打包没带姿势包");

  /* 随包副本 pose/dist 是「开箱能跑」那一级：装出去的机器没有 <数据根>/pose/dist
     （那一级由使用者自备完整包后 tools/sync_pose_dist.ps1 灌）。副本一旦落后于姿势仓库
     产物，应用直接露出姿势包自己的演示工具条 —— 2026-11-27 翻过车。
     所以：生成器必须在仓库里（副本可复现），入口页必须带宿主闸口。 */
  const packager = read("tools/build_pose_package.ps1");
  assert.ok(packager.includes("3dpose.package/1"), "随包副本生成器不写清单");
  assert.ok(packager.includes("-Check"), "生成器没有 -Check：副本烂掉没人发现");
  const pkgHtml = read("pose/dist/index.html");
  assert.ok(pkgHtml.includes("data-host-ui"), "随包副本入口页没有宿主模式闸口（装出去露姿势包工具条）");
  assert.ok(pkgHtml.includes("window.parent !== window"), "副本闸口不是「被嵌进宿主里才收」这一条");
  const manifest = JSON.parse(read("pose/dist/MANIFEST.json"));
  assert.equal(manifest.generator, "tools/build_pose_package.ps1");
  const listed = new Set(manifest.files.map((f) => f.path));
  for (const ref of pkgHtml.match(/\.\/assets\/[A-Za-z0-9._-]+/g) ?? []) {
    assert.ok(listed.has(ref.slice(2)), `入口页引用了清单里没有的 ${ref}`);
  }
}

/* ---------- 8) 姿势页版面与自动恢复（「UI 乱七八糟」与「要人工重启/重点」的回归闸） ---------- */
{
  const css = read("web/src/styles.css");

  /* 画布塌成一小块是这一页最扎眼的坏版面：#app 没有确定高度，height:100% 落空，姿势包那一堆
     fixed 面板（左工具栏 252px / 右上数据面板 300px / 时间轴 / 底部提示）全挤在一小块里互叠。
     画布页 .ns-canvas-page 修过的同一发，姿势页必须有一样的满幅规则。 */
  assert.ok(/#app:has\(\.ns-pose\)\s*\{[^}]*padding:\s*0;[^}]*max-width:\s*none/.test(css),
    "姿势页没有撤 #app 的 1180px 夹档与内边距（画布被夹在中间一列）");
  const poseShell = css.slice(css.indexOf(".ns-pose {"), css.indexOf(".ns-pose {") + 400);
  assert.ok(/height:\s*calc\(100vh - 44px\)/.test(poseShell),
    ".ns-pose 没有吃满整页（height:100% 在 #app 无确定高度时落空，画布塌成矮块）");
  assert.ok(!/\n\.ns-pose \{[^}]*height:\s*100%/.test(css), ".ns-pose 还写着 height:100%");
  assert.ok(/@media \(max-width: 720px\)[^@]*?\.ns-pose \{ height: calc\(100dvh - 44px\);/.test(css),
    "手机端姿势页没有吃动态视口（100dvh）");

  /* 两条透明工具条钉左上 / 右上（参考端形态）：hostUi=true 下姿势包自己的控件全收起，
     画布上方两角就是宿主的界面；弹层跟着从工具条往下开。 */
  const dockRule = css.slice(css.indexOf(".ns-pose-dock {"), css.indexOf(".ns-pose-dock {") + 320);
  assert.ok(/top:\s*8px/.test(dockRule) && !/bottom:\s*8px/.test(dockRule),
    "工具条还钉在右下角（宿主面板档里画布上方两角才是界面）");
  const popRule = css.slice(css.indexOf(".ns-pose-pop {"), css.indexOf(".ns-pose-pop {") + 320);
  assert.ok(/top:\s*52px/.test(popRule) && !/bottom:\s*52px/.test(popRule),
    "弹层还从下往上开（工具条钉在画布上方，弹层要往下开）");

  /* 样式文件末尾那颗多余的 } 是 M13 搬样式留下的语法垃圾：严格解析器会把它前面那一块整段丢掉 */
  const opens = (css.match(/\{/g) || []).length;
  const closes = (css.match(/\}/g) || []).length;
  assert.equal(closes, opens, "styles.css 花括号不配平（末尾多一颗 } 就是语法垃圾）");

  /* 整段姿势样式曾被粘进队列页那条 @media (max-width: 720px) 里 —— 桌面宽度下一条都不生效：
     画布没有尺寸规则、工具条与弹层裸奔。这一族必须住在顶层（手机端那一族自己开一条 @media）。 */
  const bare = css.replace(/\/\*[\s\S]*?\*\//g, "");
  const depthAt = (needle) => {
    const at = bare.indexOf(needle);
    assert.ok(at >= 0, `样式缺 ${needle}`);
    let d = 0;
    for (let i = 0; i < at; i += 1) { if (bare[i] === "{") d += 1; else if (bare[i] === "}") d -= 1; }
    return d;
  };
  for (const cls of [".ns-pose {", ".ns-pose-stage {", ".ns-pose-frame {", ".ns-pose-dock {",
                     ".ns-pose-pop {", ".ns-pose-empty {", ".ns-pose-btn {", ".ns-pose-hint"]) {
    assert.equal(depthAt(cls), 0, `${cls} 嵌在 @media 里（桌面宽度下这一条不生效）`);
  }

  /* 工具条钮 = 图标 + 文字（参考端 btn() 形态）：hostUi=true 下这条是画布上唯一的界面，
     纯图标在中文宿主里认不出「姿势库 / 道具」是哪颗；aria-label 让读屏拿得到名字 */
  const pose = readPose();
  assert.ok(/setIconLabel\(chip,/.test(pose), "工具条钮没有图标 + 文字");
  assert.ok(/"aria-label":/.test(pose), "工具条钮没有 aria-label（读屏拿不到名字）");

  /* 自动恢复：缺包 / 后端未就绪每 4 秒自动重查；桥 15 秒没响应自动重载画布一次。
     人工点「重新检查」与人工重启后端不再是唯一出路。 */
  assert.ok(/POSE_STATUS_POLL_MS = 4000/.test(pose), "缺包与后端未就绪没有自动重查的档");
  assert.ok(/startPoll\(\)/.test(pose) && /stopPoll\(\)/.test(pose), "自动重查没有起停表");
  assert.ok(/onPageLeave\(\(\) => \{[\s\S]*?stopPoll\(\);[\s\S]*?stopWatchdog\(\);/.test(pose),
    "离开页面没有停掉轮询与看门狗（路由重建会堆计时器）");
  assert.ok(/armWatchdog\(\)/.test(pose) && /readySeen = true/.test(pose),
    "桥没有看门狗（画布挂上后桥没接上，控件只会灰着等超时）");
  assert.ok(/if \(seq !== renderSeq\) return;/.test(pose),
    "轮询与手动重查会排出一队渲染：旧回复会把画布盖回提示卡");
}

/* ---------- 9) 状态回复的形状闸：旧后端进程不许被报成「姿势未安装」 ---------- */
{
  /* 旧版后端进程没有 /studio/pose/status 这条路由，请求落进 SPA 兜底拿回首页 HTML；
     engine.ts 的 call() 把非 JSON 的 body 落成 {}（`.catch(() => ({}))`），200 + {} 一路走下去
     就是 installed: undefined → 页面报「3D 姿势未安装 / 未找到姿势包」。用户照着去装包，
     装一万次也不会好——真药方是重启后端。两条病必须两句话。 */
  assert.equal(isPoseStatusShape({ installed: true, caps: {} }), true);
  assert.equal(isPoseStatusShape({ installed: false, hint: "未找到姿势包。" }), true,
    "真缺包那一发必须放行，否则缺包指引出不来");
  assert.equal(isPoseStatusShape({}), false, "SPA 兜底 + call() 落 {} 这一发要拦住（旧后端进程）");
  assert.equal(isPoseStatusShape(null), false);
  assert.equal(isPoseStatusShape(undefined), false);
  assert.equal(isPoseStatusShape("<!doctype html>"), false);
  assert.equal(isPoseStatusShape({ installed: "true" }), false, "installed 不是真布尔就是没答过这条");
  assert.equal(isPoseStatusShape({ caps: {} }), false);

  const pose = readPose();
  assert.ok(/isPoseStatusShape\(got\)/.test(pose), "姿势页没有状态回复的形状闸");
  // 形状闸必须排在缺包分支之前：排在后面就是先说了假诊断
  const shapeAt = pose.indexOf("!isPoseStatusShape(got)");
  const missingAt = pose.indexOf("if (!got.installed)");
  assert.ok(shapeAt >= 0 && missingAt >= 0 && shapeAt < missingAt,
    "形状闸排在缺包分支之后（旧后端进程会先被报成未安装）");
  assert.ok(/重启后端后每 4 秒自动重查/.test(pose), "旧后端进程那一发没说清药方是重启后端");
  assert.ok(pose.slice(shapeAt, missingAt).includes("startPoll()"),
    "旧后端进程那一发没有自动重查（重启完要自己接上）");
}

/* ---------- 10) 宿主面板档（hostUi=true）的纯口径：库筛选 / 分组 / 分页 / 道具名解析 ---------- */
{
  /* 条目形状与合并索引（data/pose/lib/index.json）一致：groups 多组、charKey 基座、origin 出处、
     preview 是各档缩略图（clay 是写实渲染那张）。出处 lib = 随仓库分发的预设，lab = 本机 pose-lab。 */
  const LIB = [
    { id: "a_walk", label: "行走", groups: ["站姿"], charKey: "bodyMale", categories: ["站姿"], tags: ["walk"],
      origin: "lib", source: "preset", people: 1, props: 0, preview: { clay: "previews/a_walk_clay.png" } },
    { id: "b_sit", label: "坐姿", groups: ["坐姿"], charKey: "bodyFemale", categories: ["坐姿"], tags: ["sit"],
      origin: "lab", source: "manual", people: 1, props: 0, preview: { skeleton: "previews/b_sit_skel.png" } },
    { id: "c_run", label: "奔跑", groups: ["站姿"], charKey: "bodyMale", categories: ["站姿"], tags: ["run"],
      origin: "lib", source: "mixamo", people: 1, props: 0, preview: { silhouette: "previews/c_run_sil.png" } },
    { id: "d_two", label: "双人", groups: ["互动"], charKey: "", categories: ["互动"], tags: ["pair"],
      origin: "lab", source: "photo3d", people: 2, props: 3, preview: {} },
  ];
  const GROUPS = [{ key: "站姿", label: "站姿" }, { key: "坐姿", label: "坐姿" }, { key: "互动", label: "互动" }];

  assert.equal(libFilter(LIB, {}).length, 4, "不带筛子时全量");
  assert.equal(libFilter(LIB, { group: "站姿" }).length, 2, "分组吃 groups（一条可挂多组）");
  assert.equal(libFilter(LIB, { charKey: "bodyFemale" }).length, 1,
    "基座筛子只认声明了这个基座的条目（charKey 为空的通用条目不算女性）");
  assert.equal(libFilter(LIB, { origin: "lib" }).length, 2, "出处筛子：预设 / 本地两档");
  assert.equal(libFilter(LIB, { q: "奔跑" }).length, 1);
  assert.equal(libFilter(LIB, { q: "walk" }).length, 1, "搜索吃 tags（小写词落在标签上）");
  assert.equal(libFilter(LIB, { q: "站姿" }).length, 2, "搜索吃分类名");
  assert.equal(libFilter(LIB, { q: "没有这个词" }).length, 0);

  const groups = libGroups(LIB, GROUPS);
  assert.equal(groups.length, 3, "一条姿态只落在排最前的那个组里（弹窗里不许出现两张同 id 的卡）");
  assert.equal(groups[0].key, "站姿", "按清单 groups 的次序排");
  assert.equal(groups[0].count, 2, "chip 上的条数从当前这批数出来");
  assert.ok(libTagsOf(LIB[0]).includes("1人"), "卡片副标题先写人数：多人场景要分得出来");
  assert.ok(libTagsOf(LIB[3]).includes("2人") && libTagsOf(LIB[3]).includes("photo3d"),
    "真实来源（photo3d / mixamo）要标出来，preset / manual 满库都是不算信息");

  /* 预览挑档：clay > skeleton > silhouette > depth —— 卡片不许被一张不存在的图撑歪 */
  assert.equal(previewOf(LIB[0]), "previews/a_walk_clay.png");
  assert.equal(previewOf(LIB[1]), "previews/b_sit_skel.png", "没有 clay 退 skeleton");
  assert.equal(previewOf(LIB[2]), "previews/c_run_sil.png", "没有 clay/skeleton 退 silhouette");
  assert.equal(previewOf(LIB[3]), "", "四档都没有就是无预览，卡片出「无预览」不挂坏图");

  /* 出处角标：预设 / 本地两档，认不出的落空（不硬造一个颜色出来） */
  assert.equal(originClass("lib"), "ship");
  assert.equal(originLabel("lib"), "预设");
  assert.equal(originLabel("lab"), "本地");
  assert.equal(originClass("nope"), "", "认不出的出处不落类名");
  assert.equal(originLabel("nope"), "");

  /* 标准素体白名单：注册表里那一堆 body_* 与自备 GLB 不进下拉；读不到 meta/list 时落空，
     下拉停在「选择素体…」—— 面板不许硬造两具页面里没有的基座 */
  const chars = standardCharOptions([
    { key: "bodyMale", label: "标准男性" },
    { key: "bodyFemale", label: "标准女性" },
    { key: "bodyChibi", label: "Q版" },
    { key: "mechX", label: "机甲" },
  ]);
  assert.deepEqual(chars.map((c) => c.key), ["bodyMale", "bodyFemale"]);
  assert.deepEqual(standardCharOptions([]), [], "读不到清单时不硬造档位");

  /* 道具名解析：全 key → 中文 label → 裸 id（带不带 .glb 同一个落点）→ 落空；空输入不猜 */
  const PROPS = [
    { key: "builtin:chair", label: "椅子" },
    { key: "glb:arrow.glb", label: "箭" },
    { key: "builtin:sword", label: "长剑（Sword）" },
  ];
  assert.equal(resolvePropChoice("builtin:chair", PROPS), "builtin:chair", "全 key 直接命中");
  assert.equal(resolvePropChoice("chair", PROPS), "builtin:chair", "裸 id 命中内置道具");
  assert.equal(resolvePropChoice("椅子", PROPS), "builtin:chair", "中文 label 命中");
  assert.equal(resolvePropChoice("arrow.glb", PROPS), "glb:arrow.glb", "带扩展名的写法");
  assert.equal(resolvePropChoice("arrow", PROPS), "glb:arrow.glb", "裸名与带扩展名同一个落点");
  assert.equal(resolvePropChoice("长剑", PROPS), "builtin:sword", "全角括号后缀归一：括号前的名字算同一个");
  assert.equal(resolvePropChoice("长剑（Sword）", PROPS), "builtin:sword");
  assert.equal(resolvePropChoice("飞盘", PROPS), null, "认不出落空，由界面说清没有这件");
  assert.equal(resolvePropChoice("", PROPS), "", "空输入不猜");
  assert.equal(resolvePropChoice("椅子", []), null, "清单还没读到时不许凭空造一条");

  /* 道具分类 chip：条数从整张道具表数出来，一件没有的档不出这一颗 */
  assert.equal(propSourceOf({ source: "builtin" }), "builtin");
  assert.equal(propSourceOf({ cloud: true }), "cloud", "云端档单独一档");
  assert.equal(propSourceOf({ source: "" }), "", "没有 source 的旧条目不落任何一档");
  const rows = propSourceRows([
    { source: "builtin" }, { source: "builtin" }, { source: "glb" }, { source: "" },
  ]);
  assert.equal(rows[0].key, "", "第一颗是「全部分类」");
  assert.ok(rows[0].label.includes("4"), "全部分类吃整表条数");
  assert.deepEqual(rows.slice(1).map((r) => r.key), ["builtin", "glb"], "空档不出 chip");

  assert.equal(libPage(LIB, 1).length, 4, "一页装不满时只出这些");
  assert.equal(libPage(LIB, 1, 2).length, 2);
  assert.equal(libPage(LIB, 3, 2).length, 0, "越界页出空，不报错");
  assert.equal(libPage(LIB, 1, LIB_PAGE).length, 4, "默认页大小一次铺完");

  assert.equal(propPage([1, 2, 3, 4, 5], 1).length, 5);
  assert.equal(propPage([1, 2, 3, 4, 5], 1, 2).length, 2);
  assert.equal(propPage([1, 2, 3, 4, 5], 3, 2).length, 1, "最后一页吃剩下的");

  assert.equal(DEFAULT_CHAR_KEY, "bodyMale");
  assert.equal(DEFAULT_LOOK_KEY, "dark");
  assert.equal(DEFAULT_VIEW_KEY, "current");
  assert.equal(LIB_PAGE, 200);
  assert.equal(PROP_PAGE_SIZE, 120);
  assert.ok(PROP_PAGE_KEY.length > 0, "道具页码要有持久化的键");
}

/* ---------- 11) 宿主面板档的接线：后端库状态 / 引擎只读接口 / 页面用弹窗与同步指引 ---------- */
{
  const py = read("app/neostudio/pose.py");
  for (const field of ['"lib_dir"', '"lib_installed"', '"lib_entries"']) {
    assert.ok(py.includes(field), `后端状态缺 ${field}`);
  }
  assert.ok(py.includes("paths.pose_lib_dir()"), "后端没有 pose_lib_dir 出处");

  const paths = read("app/neostudio/paths.py");
  assert.ok(paths.includes("def pose_lib_dir"), "paths.py 没有 pose_lib_dir");
  assert.ok(paths.includes('POSE_LIB_DIRNAME = "lib"'), "库目录名没有钉住（同步脚本与后端要同名）");

  const engine = read("web/src/engine.ts");
  assert.ok(engine.includes("poseLibIndex") && engine.includes('"/pose-lib/index.json"'), "引擎缺库索引接口");
  assert.ok(engine.includes("poseLibFile") && engine.includes("`/pose-lib/"), "引擎缺库文件接口");
  assert.ok(engine.includes("PoseLibIndex") && engine.includes("PoseLibEntry"), "引擎缺库索引类型");
  // 姿势接口只许有一处定义：engine 一份就够，studio 里再铺一份就是两条会走岔的口径
  assert.equal((engine.match(/poseStatus: \(\) =>/g) || []).length, 1, "姿势状态接口在引擎里出现两处");
  assert.equal((engine.match(/poseLibIndex: \(\) =>/g) || []).length, 1, "库索引接口在引擎里出现两处");

  const sync = read("tools/sync_pose_lib.ps1");
  assert.ok(sync.includes("poseLib.mjs") && sync.includes("merged"),
    "同步脚本没有调姿势仓库自己的合并索引生成器");
  assert.ok(sync.includes("index.json"), "同步脚本没有落 index.json");

  const pose = readPose();
  assert.ok(/hostUi=true/.test(pose), "画布没有以宿主面板档（hostUi=true）打开");
  assert.ok(/createLibraryModal/.test(pose), "姿势库 / 道具没有用共用弹窗外壳");
  assert.ok(/setTitlebarExtra/.test(pose), "两扇弹窗的搜索框没有钉在标题栏右侧");
  assert.ok(/sync_pose_lib\.ps1/.test(pose), "库未同步时没有给出同步指引");
  assert.ok(/sync_pose_dist\.ps1/.test(pose), "包不含宿主命令层时没有给出同步指引");
  assert.ok(/后端进程是旧版/.test(pose), "caps.hostUi 落 False 时没有说出「后端进程是旧版」这一味药方");

  /* 左侧那套单机 demo 工具栏的收起有三道闸，缺一道就是「demo 面板盖回画布」：
     1) 入口页首帧的 data-host-ui —— 姿势包 index.html 的内联脚本，防「先看到整套单机面板、
        等默认素体加载完建桥才跳成宿主版」那一段闪；
     2) 产物 CSS 的 html[data-host-ui] 规则 —— 真正 display:none 的那一条；
     3) 宿主 pose:theme 的 caps.hostUi —— 宿主面板档的总闸（见上面第 3 节那颗钉子）。
     data/ 不进版本库：产物没同步时这一节整段跳过，同步过的仓库三条必须齐。 */
  {
    let html = "";
    try { html = read("data/pose/dist/index.html"); } catch { html = ""; }
    if (html) {
      assert.ok(/data-host-ui/.test(html), "姿势包入口页没有首帧收起 demo 控件的 data-host-ui 标记");
      const cssRel = /href="\.?\/?(assets\/index-[^"]+\.css)"/.exec(html)?.[1] || "";
      assert.ok(cssRel, "姿势包入口页没有引到构建产物的 CSS");
      const css = read(`data/pose/dist/${cssRel.replace(/^\.\//, "")}`);
      assert.ok(/html\[data-host-ui\][^{}]*\{[^}]*display:\s*none/.test(css),
        "产物 CSS 没有 html[data-host-ui] 收起 demo 控件的规则");
    }
  }
  assert.ok(/resolvePropChoice/.test(pose), "道具名解析没有走同一把尺");
  assert.ok(/standardCharOptions/.test(pose), "角色下拉没有走标准素体白名单");
  assert.ok(/propPage|PROP_PAGE_KEY/.test(pose), "道具页码没有分页与持久化");
  assert.ok(/setPoseHandoff/.test(pose), "导出图组没有把控制图送进编辑页");
  assert.ok(/poseLibIndex/.test(pose) && /poseLibFile/.test(pose), "页面没有读库索引与预览");
  assert.ok(/BRIDGE\.saveScene/.test(pose), "保存姿势没有走桥的存档请求");
  assert.ok(/"scene\/apply"/.test(pose), "套用整场场景没有走桥动作");
  assert.ok(/"prop\/list"/.test(pose) && /"prop\/add"/.test(pose), "道具弹窗没有走桥的道具动作");
}

console.log("m13-pose: ok");
}
