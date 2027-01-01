> **中文**（本文，主档）· **English**: [canvas.en.md](canvas.en.md)

# 画布页

> 二级文档：`studio/README.md` 的「模块与能力」表只留一行摘要，细节落这一份。
> 画布上的故事板见 [storyboard.md](storyboard.md)；扩展节点登记见 [extensions.md](extensions.md)。

## 四层结构

纯前端，不依赖宿主也能铺与存：

| 层 | 管什么 |
| --- | --- |
| 节点层 | 卡面渲染（`views/canvas/nodes.ts`）；类型表在 `lib/canvas-store.ts` 的 `NODE_TYPES` |
| 连线层 | SVG 路径；端点失效的连线不画 |
| 生成层 | 节点上的运行腿（出图 / 出片 / 故事板） |
| 手势层 | 平移 / 缩放 / 框选 / 双击加节点（`views/canvas/interactions.ts`） |

撤销栈 `HISTORY_MAX = 60`；越限 `MAX_NODES = 400` / `MAX_CONNECTIONS = 800` 上屏，不静默截断。

## 离线可用

离线可铺、可存、可重开（**逐位还原**）。连线两节点各自收流。带 `recipe` 的画布不崩。

## 数据落点

画布工程走宿主 `/studio/canvas/*`，落 `<数据根>/canvas/<id>.json` + `index.json`（索引是可删的缓存，
删掉只从文件重建）。整份工程归一化时缺字段回默认值、未知键整份忽略；后端认不全前端那几张面，
**类型原样存**——在这一层挡下来就是画布一重开、生成节点变成提示词节点。

## 与素材库、结果板的接缝

- **拖素材落点**：把素材拖到画布上即落一张图片节点。
- **结果板「摆到画布」**：生成结果一键摆进当前画布。
- 素材坐标存成**媒体 id**（`input/xxx.png` / `output/xxx.png`），预览走 `engine.assetUrl`。
  旧画布文件里存的是绝对路径——直接拼必是 404 破图，所以归一不了就给空串，让卡面落占位
  而不是甩一张破图给浏览器。

## 节点类型

| type | 卡面 | 说明 |
| --- | --- | --- |
| `text` | 提示词 | 正文可双击编辑 |
| `image` | 图片 | 单张图，读不到落占位 |
| `gen` | 图像生成 | 家族一行 + 尺寸 / 时长 / 参数 / 运行一行 |
| `edit` | 图像编辑 | 同上，走编辑腿 |
| `video_in` / `audio_in` | 素材输入 | 取用素材 |
| `video` | 视频 | 成片落点（菜单里没有它） |
| `storyboard` | 故事板 | 见 [storyboard.md](storyboard.md) |
| `recipe` | 车厢 | 配方 |
| `enhance` / `reverse` | LLM 链 | 文本增强 / 图片反推 |

认不出的 type 一律回落正文面：内容看得见、type 存回去不丢。扩展登记过的那一型走覆盖层
（与内置同形，多 `render` / `run` 两枚函数位）。