> **中文**（本文，主档）· **English**: [home-cards.en.md](home-cards.en.md)

# 首页卡片：自建卡的配置与参数预设

首页那一叠卡有两份来源：**注册表派生**（直连本页的卡 + 编辑板块的模式卡，`web/src/lib/registry.ts`）
与**版式里的自建卡**（用户在「添加卡片」里配的，存在 `data/configs/home_layout.json` 的 `custom`）。

自建卡是**一份配置，不是一枚应用**：没有 `apps/` 目录、没有 manifest、没有运行时注册表、
没有通用应用页，后端只有 `/studio/home/layout` 这一条写口。参考端同一口径
（`ComfyUI-Neo-Studio/studio/home_layout.py`：卡表在版式里，targets 一张白名单，读写各一条路由）。

## 卡的形状

```json
{
  "id": "custom_1",
  "section": "create",
  "title": "Flux2 32B Krea",
  "sub": "fp8 · 30 步 · 1024×1024 · 1 颗 LoRA",
  "icon": "image",
  "target": "preset",
  "value": "image",
  "preset": {
    "page": "image",
    "seed": {
      "family": "flux2-32b-krea-k2",
      "quant": "fp8",
      "steps": 30,
      "loras": [{ "path": "kaia-lora.safetensors", "strength": 1.0 }]
    },
    "prompt": "cinematic portrait…"
  }
}
```

`target` 认这几种落点（读门 `HOME_TARGETS` / 后端 `CUSTOM_TARGETS`）：

| target | 值（`value`） | 点开的落点 | 界面还产出吗 |
| --- | --- | --- | --- |
| `page` | 页 id | `#/<页>` | 旧版式的直连卡 |
| `url` | 空（地址在 `url`） | 浏览器 / 系统打开 | 产出 |
| `preset` | 落点页（`image` / `video`） | `#/<页>?preset=<卡 id>` | 产出 |
| `edit` | 编辑模式 id | `#/edit?mode=<id>`（钉了 DiT 再带 `&preset=<卡 id>`） | 产出 |
| `recipe` / `skill` | 配方 / 技能名 | 认不出落点 → 落回首页并说明 | 不产出（源端那两发在这边没有落点） |
| `app` | 旧版应用 id | 值认得出页名就落那一页，否则落回首页并说明 | 不产出（旧版 A 档应用清单已拆除） |

**旧落点留在读门里**：从白名单里删掉一种 target，等于用户排好的卡在下次保存时被静默清掉。
界面上不再产出 `app` / `recipe` / `skill` 那一类，读回来照存、点开说清楚落到哪——
「点了没反应」与「卡不见了」都算坑。

## 参数预设（`target: "preset"`）

- `preset.page` 只认 `image` / `video`：预设要落在一副吃得下它的参数面板上（`composer.genParamChips`），别处没有这一副；
- `preset.seed` 的键名逐字照前端 `GenParamSeed`（`web/src/lib/gen-params.ts`）：多收一键就是往请求体里塞一颗内核不认的键；
- **空预设不收**：一张「只是开生成页」的卡不配占一格首页，出图页的出厂档就是它的样子；
- **超界显式不收，不夹逼**：预设是用户钉的那一发，静默改数等于按一个他没选过的参数出图；
- LoRA 颗数 ≤ 8、强度夹进 0~2、空 `path` 丢掉；角色权重 ≤ 8 格；提示词截到 2000 字（换行留着）。

后端那道门是 `host/src/core/home_layout.ts` 的预设形状门（`genSeed()` 那一组；旧参照是 `app/neostudio/home_layout.py` 的 `_preset()` / `_gen_seed()`）；
前端的读门与写门是 `web/src/lib/home-layout.ts` 的 `cleanPreset()`（形状与上限同值，数值范围只在后端判）。
**收不下预设时卡照留、预设照丢**，问题写进日志（`logger.warning`），首页不因为一份坏预设少一格。
预设只吃 `preset` / `edit` 这两发落点——外链卡上不留一格没人吃的参数。

## 编辑模式卡钉一枚 DiT（`target: "edit"` + `preset`）

一排「打开剪辑台 / 局部重绘 / 扩图」的卡，卡面全靠「开这一发用的是哪一家」分脸。编辑卡照吃同一份
`preset` 形状（后端 `_custom_cards` 对 `preset` / `edit` 过同一道 `_preset()`，不养第二道门），但界面只给
**DiT 那一格**：编辑页的模型面板吃得下家族，步数 / 尺寸 / LoRA 那些格这一页没有对应的控件，卡上就不产。

- 卡面：主标题保持那张台的名字，副标题说钉的那一家（`Z-Image Turbo`，口径 `presetCardSub`）；
  **没钉就不编**——副标题照模式自带的那句（「涂抹要重绘的区域，遮罩当第二张参考图」）；
- 落点：`#/edit?mode=<id>&preset=<卡 id>`（`cardLanding`），参数本体在版式里现读，不进地址栏；
- 编辑页（`views/edit.ts`）读到这一发才切家族，并过两道闸：这一家要在本机吃得下的那一叠里
  （`presetSeedFits`），LoRA 三发钉走别家时不硬顶（顶过去就是内核显式拒的 `lora_family_*`），
  页面把「让给它」明说一句；卡被删了、后端没收下这一发 → 读不到，家族照页上现挑的；
- 旧版式（参考端那一份）里的 `value: "clip"`（剪辑台）= 这台的多图编辑：`editModeId()` 认这一发有据可查的
  改名，落点与卡面都跟着落 `normal`——不让一张排好的旧卡永远指着不存在的模式；别的旧值照落
  「编辑模式表里没有这一发」，不猜。

## 卡面两行字说的就是钉的那一套

预设卡的图标同一枚、落点页同一页，配得多就是一模一样的那几张。卡面把这一发说完，两格都用起来：
**主标题 = 钉的那一家**（`Flux2 32B Krea`），**副标题 = 钉的那一发参数**
（**DiT 模型文件名 · DiT 档 · 步数 · 时长 · 尺寸 · LoRA 颗数**）——不再多一行标签：同一件事在卡面上说两遍就是显两个数。
**钉住了什么就要说什么**：钉了一枚 LoRA、钉了一颗 DiT 模型，卡面认得出来才算数——写不上卡面的修改等于没显示出来。

- 口径全在 `home-layout.ts`（纯逻辑，判据 `tests/js/m8-home.test.mjs`）：`presetFamilyName(seed, displayOf)`
  出主标题，`presetCardTags(seed, displayOf, withFamily)` / `presetCardSub()` 出副标题。
  **只铺 `seed` 里真存着的键**——出厂档不编数（没存时长就不许冒出一句「5 秒」）；
- 主标题没钉家族才落「出图预设 / 出片预设」（人点字写过的标题永远在最前，形状门不覆盖）；
  家族上了主标题，副标题就不重复它（`withFamily = false`）；标题被人写过、家族回到副标题那一格；
- 副标题挤不下按最不认脸的先收（`TAG_DROP_ORDER`）：**DiT 模型文件名 → 尺寸 → 时长 → DiT 档 → 步数 →
  LoRA 颗数 → 家族**（名字最长的先去，家族与 LoRA 留到最后——这两发才是分得开两张预设卡的）；
  收进 `PRESET_SUB_MAX`（**80 字**，与后端 `_MAX_SUB` 同值：60 字收不下一枚模型名，钉住的东西就写不上卡面）
  以内，落盘不被剪尾；
- DiT 模型那一格只认路径最后一发文件名并**去掉扩展名**（`models/dits/RedCraft2-…-Int8-Convrot.safetensors`
  → `RedCraft2-…-Int8-Convrot`，`modelBaseName()`）；`.ns-home-card-sub` 收两行（`-webkit-line-clamp: 2`），
  一行装不下的那一截在悬浮那一句里；
- 家族那一格说名片（`manifest.families[].display`，「Flux2 32B Krea」），不说内核签名
  （`flux2-32b-krea-k2` 是落进请求体的那一发，卡面不能改它）；引擎把解剖学写在名字后面
  （`Krea2 Turbo（自研 DiT + 4B 12-tap TE + q1 VAE）`），界面统一**去掉括号里的内容**
  （`gen-params.ts` 的 `familyShortName`：解剖学那一串整段收掉，单词的括号脱括号把词留下
  `Z-Image (Turbo)` → `Z-Image Turbo`）——收口在 `engine.ts` 读 manifest 与 caps 那两处，
  下拉、卡面、模型库、设置页从此同一张短脸；名片表在 `home-preset.ts`
  （`setFamilyNames` / `familyDisplay` / `loadFamilyNames`），读不到就落 id，卡面那一格不许空着；
- 悬浮在卡上那一句是 `presetCardDetail()`：不收字数、**DiT 模型点名到文件（带扩展名）**、其余钉住的角色权重
  一起点名（`t2v 名.safetensors`）、LoRA 点名到文件（路径只认最后一发）——
  副标题为了一行收掉的尺寸 / 时长 / DiT 档在那里都看得见；
- 摘要（`gen-params.ts` 的 `seedSummary`）不进卡面，只给弹窗那一行「已挑：…」与保存门边上。

铺这一张脸的只有两处 DOM，共用同一件：首页卡与悬浮快速入口（`views/home.ts` 的 `cardFace`——
预设卡与钉了 DiT 的编辑卡都在这一处派生）+「添加 / 编辑卡片」里那张预览卡（参数一变当场重铺主标题与
副标题）。旧版式里机器写的那两句（「出图预设 / 出片预设」「点开钉这套参数」，由 `isAutoCardLabel()` 认脸）
与**旧口径写出来的那一行参数标签**（`int8 · 8 步 · 1024×1024` 这类每一格都是标签、至少两格，中英写法都收，
由 `isAutoCardSub()` 认脸）在界面上换成现口径显示（钉住的 DiT 模型名由此写上面），
**版式里存着的字不动**（人是编辑那张卡才落盘）；人点字写的字照原样，一个字都不动。

## 点开到出图：一条 id，不抄参数

首页卡点开 → `cardLanding()` 给 `#/<页>?preset=<卡 id>` → 生成页 `readPreset(api, id, page)`
（`web/src/lib/home-preset.ts`，现读版式，一次缓存一发，落盘广播 `neo:home-layout` 作废）→
`genParamChips({ seed })` 把家族 / 角色权重 / LoRA / 尺寸 / 步数 / 种子铺进共用胶囊 →
`applyGenPreset()` 补 DiT 档与预填提示词。

深链只带卡 id：一发参数不进地址栏，也不会有一份参数在 URL 里过期。

**出厂种子 = 「不固定」，发送那一刻才掷**（`gen-params.ts:rollSeed`，2026-12-04）：胶囊里种子填 0
就是「不固定」，`composer.payload()` / `edit-modes.buildEditPayload()` 发请求前掷一颗 1..2³¹ 的真种子，
壳上的字跟着说「随机（不固定）」；人钉过的数（> 0）原样发，复现那条路不动。
为什么不能在壳里直发 0：产物名带 seed（引擎 `api.py:108` 的 `{prefix}_{family}_{w}x{h}_{seed}.png`），
出厂 0 直发就是每一发都写同名文件——连出两张，盘上只剩最后一张，队列里两张卡点开是同一张图。

**能力闸门不在这里**：卡能不能真跑起来（那一家庭在不在盘上）由生成页落地那一刻说
（`caps.py` 是唯一的离线闸门），页面铺不出这一发就明说一句「参数照出厂档」。
卡是用户的配置，界面与后端都没有资格替他收走。

## 界面上怎么配

首页「编辑」→ 板块末尾「添加卡片」→ 跳转类型选「参数预设」：

1. 打开哪一页（出图 / 出片）——换页会重铺参数面板（家族不在那一页吃得下的那一叠里就落第一颗），
   卡面主标题当场跟着这一发走：钉了哪一家就写哪一家（名片），没钉家族才落**出图预设 / 出片预设**
   （人点字写过的标题不覆盖）；
2. 挑参数：铺的就是生成页那副共用胶囊（家族 + 各角色权重 + LoRA、尺寸、时长、步数 / CFG / 种子 / DiT 档…），
   实时给一行参数摘要（「已挑：…」），卡面预览的主标题与副标题当场重铺（没人点字改过的那几行才跟着落点走）；
   参数面板**只等 manifest 就铺**（家族 / 尺寸 / 参数那几格不吃模型清单），LoRA 与角色候选以「在飞的
   那一发」交进面板（`composer.modelPanel` 的 `modelRows` 收数组也收 Promise，行一到就重铺）：
   清单是扫出来的（真机首扫几秒、冷签名缓存更久），旧口径等它到手才铺面板 = 对着「读取模型家族与
   LoRA 清单中…」干等（2026-12-03 改，口径见 [architecture.md](architecture.md) 的「模型库清单的读取路径」）；
   每次点开家族那一面还会按现值重铺候选；
3. 预填提示词（**可选，默认收起**）：这一格是一行标题点开的——这一张卡的本意是钉参数，写过的字点亮在标题上；
   框本体一直挂着，收起时保存取值读的还是那一格（`currentPreset()`），收起不许吞掉写过的字；
4. 保存 = 只改草稿里的那一张卡；落盘收口在细栏右端那枚「完成」（一次 POST `/studio/home/layout`）。

跳转类型选「编辑模式」时是另一副字段：挑那一发模式（候选从 `lib/edit-modes.ts` 那张表来，首页上已排过的
从下拉去重）+「钉一枚 DiT」（可不钉，候选 = manifest 里出图页吃得下的那一叠家族，引擎没起来就明说读不到）。
钉了就落进同一份 `preset` 形状（`{page: "image", seed: {family}}`），卡面副标题与深链跟着走（见上一节）。

## 落盘的门：卡不见了必须说出来

「点了完成，卡就没了」是最难查的一类坑——两道门各管一头，都不许静默：

- 前端保存门（`cardFormIssue`）在钮边上就说：没挑家族 / 权重 / LoRA 的预设不收（空预设等于一张什么都钉不上的卡），
  缺标题、外链不合法、编辑模式没有落点同理；
- 后端那道门是 `home_layout.py` 的 `_custom_cards`（`CUSTOM_TARGETS` 白名单 + 标题非空 + id 形态门）。
  **后端进程比代码旧时认不出新的 target**：卡被收走，`order` 里那一格留成残槽
  （前端读回时按 `custom` 重算 order，残槽不出卡、无害）。这一发现在不静默——
  `saveHomeLayout` 比对交出去与收回来的自建卡，逐张点名交回宿主，「完成」边上说
  「后端没收下这些卡：…（后端的版式门认不出这一发跳转）」；
- 改了宿主 `host/src/**/*.ts` 要**重启服务**才生效：dev 入口（tsx）与构建产物（dist）都不热更，旧进程里的白名单就是旧的。

判据：`host/tests/home_layout.test.ts`（后端门：preset 收得下、超界显式不收；旧参照是 `app/tests/test_home_layout.py`）与
`web/tests/js/m8-home.test.mjs`（形状门、卡面两行字、落盘点名）。

自建卡上有一枚铅笔：编辑打开的是同一副表单，改的是版式里的那一张卡（id 不动，`order` 里那一格保住）。
删除就是真删（卡本体、`hidden` 残留、每一条 `order` 里的格子一起清）。内置卡上那一枚是「从首页移除」——
卡本体留在注册表派生里，加回来落回原来那一格。
**这两枚控件由首页自己交**：`views/home.ts` 的 `homeCard()` 在编辑态把建好的卡交给
`homeEditor.decorateCard(node, { card })`（浏览态不铺，卡面点了就跳页）。控件只在这一处交——
不在这里交就是「首页卡不能删除和编辑」，判据钉在 `m8-home.test.mjs` 的源码守卫里。

## 规模与落点

- 自建卡 ≤ 20（`MAX_CUSTOM`），板块 ≤ 20，格子 ≤ 60；前后端同值，界面上先把到顶的门槛说清楚；
- 自建卡可以跨板块搬（内置卡的板块由注册表定死）；
- `hidden` 只装注册表派生的内置卡——界面没有「藏一张自建卡」的入口，旧版式里藏着的自建卡照出。
- **板块表就是注册表 `SECTIONS` 那一份**：顺序 = 首页从上到下（**创作 → 编辑 → 资源**）。屏上的字是
  `label`，版式里存的是 `id`——「素材」改名「资源」只动 label，旧版式的 `order/hidden` 照读，
  与 `id`/`cardId` 一样锁死（`sections: []` = 走注册表默认序，不用清版式文件）；
- 带 `section` 且 `ready` 的页各出一张直连卡（`homeCards()`，不养第二张卡表）：**模型库**在资源板块
  出一张「模型库」卡（图标 `cube`，副标题 `权重与 LoRA 的盘：家族 · 角色 · 引擎签名`），
  顶栏页签那一排不出资源四页（素材 / 提示词 / 技能 / 模型）——入口就是这些直连卡，
  卡面有版面，名就说全（2026-12-23 用户定夺）。

判据：`host/tests/home_layout.test.ts`（后端形状门与落盘）、`web/tests/js/m8-home.test.mjs`
（读门 / 写门 / 落点 / 形状门 / 预设读侧 / 编辑卡往返 / 板块顺序与模型库卡 / 「面板先开、清单随后补」的源码守卫）、
`web/tests/js/m18-model-cache.test.mjs`（清单缓存与预热：进编辑态与开弹窗都预热、不写第二份缓存）。
