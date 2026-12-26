---
name: storyboard_craft
cn_name: 故事板成片流程
tags: [故事板, 分镜, 成片, storyboard, 配方]
description: 故事板成片流程剧本：拆镜头 → 落画布 → 预检 → 批量分镜图 → 逐行成片 → 写回画布 → 存配方桥
category: task
---

# 故事板成片流程（画布故事板节点的全自动腿）

**适用**：目标涉及把想法 / 剧本 / 梗概拆成镜头表、逐行出分镜图与成片、或把镜头表存成配方。
两腿一契约：UI 腿是画布故事板节点的按钮（gen.ts 行级运行），本剧本是 agent 腿 ——
同一份 `metadata.shots` 契约与同一套解析校验规则（host 与 web 两份解析器 parity）。
工具只载硬契约（写闸 / 形状门 / 错误码），本剧本管过程知识。

## 一、自检（只读，规划相 / 常规相都能跑）

按序调用、缺件明账：

1. `studio_caps` —— 引擎状态与能力位（视频家族 / `keyframe_anchors` / LLM 密钥三枚决定这条链走不走得通）；
2. `studio_models_list`（lite）—— 本机有哪些家族 / 权重；
3. `studio_models_gaps` —— 缺件明账（缺的权重点名）；
4. `studio_canvas_list` —— 已有画布挑一张，或明说开新工程。

## 二、拆镜头

`studio_storyboard_shots`（prompt = 想法 / 剧本 / 梗概）→ `{shots, raw, model, usage}`。

- 行契约：`plot` / `size`（特写｜近景｜中景｜全景｜远景，认不出落空）/ `camera` / `duration_sec`（1-3600）；
  超 32 行截断、缺 plot 的行跳过；
- 坏形状显式 `llm_storyboard_invalid` + 原文上屏，**不静默回落散文**：把 raw 报给用户，
  不自行重试（重试是用户的决定）；
- token 消耗进回参明账（`usage`），顺手报一句。

## 三、落画布（提示词 → 故事板，连成流程头）

`studio_canvas_get`（已有画布；不给 id 即新落一份）→ 落**两枚节点 + 一条连线** → `studio_canvas_save`。
流程不是一枚节点：原始提示词是源头、故事板是拆镜头的落点，先连起来（结果节点在第七节补）。

节点形状（`nodes[]` 两枚，`connections[]` 一条；`cleanNode` 逐字透传 `type` 与 `metadata`）：

```json
{
  "nodes": [
    {
      "id": "prompt1", "type": "text", "title": "原始提示词",
      "position": { "x": 0, "y": 140 }, "width": 340, "height": 240,
      "metadata": { "content": "<想法 / 剧本 / 梗概原文，照实落>" }
    },
    {
      "id": "sb1", "type": "storyboard", "title": "故事板",
      "position": { "x": 420, "y": 80 }, "width": 360, "height": 480,
      "metadata": {
        "title": "故事板",
        "shots": [
          { "plot": "站台上，女孩回头。", "size": "中景", "camera": "缓推", "duration_sec": 5 }
        ]
      }
    }
  ],
  "connections": [
    { "id": "c-prompt-sb", "fromNodeId": "prompt1", "toNodeId": "sb1" }
  ]
}
```

- 提示词节点（`type: "text"`）内容住 `metadata.content`（正文框契约），原始想法照实落，不缩写；
- `shots[]` 每行 = `plot`（必填，空行的跳）/ `size`（特写｜近景｜中景｜全景｜远景，认不出落空）/
  `camera` / `duration_sec`（1-3600）/ `cont`（接上一行）/ `refs`（行参考，用户指定：
  `images` ≤9 / `videos` ≤3 / `audios` ≤3 —— 坐标与 frame/video 同口径）；
  行跑出来的 `frame` / `video` / `tailFrame` / `contRecord` 是运行侧写的，拆镜头那一发不用填；
- `shotsRaw` 可选、agent 腿不必落：拆镜头那一发的原文已在会话账里（`studio_storyboard_shots`
  回参带 `raw`），照抄进 `studio_canvas_save` 只把载荷翻倍、嵌套加深（深嵌套里多写闭括号
  是常见错）；画布 UI 腿（故事板节点运行钮）跑时自会写回，渲染不读它；
- 用户给某行（或全片）参考图时：坐标写进该行 `refs.images`，不塞进 plot —— 提示词是说话、
  参考图是素材，两回事；生成 request 体只吃磁盘路径（`studio_media_take` /
  `studio_media_list` 回传的 `path`），坐标只进画布节点与行账；
- 行提示词 = `景别 · 运镜。plot`（缺哪格落哪格），出图出片都吃这一份；
- 连线端点必须是已落节点的 id、且非自环（`cleanConnection` 同判据），端点不在表上的连线读进来就丢；
- 写闸 `agent_writes` 关着 → 显式拒 `agent_writes_disabled`：告诉用户去设置页开，不绕不重试；
- 撤销栈口径是前端口径（画布侧每改一格压一份），agent 侧整份保存一份账就够。

## 四、预检（烧显存前）

逐行 `studio_gen_preview`（行提示词 = 景别 · 运镜。plot）：判帧网格 / 能力位 / 素材面。
帧数 = 17n+5（n = ceil((duration_sec·fps − 5)/17)，fps 缺省 24）；越窗 → `frames_invalid`
原码回对话，不粉饰成「生成失败」。

## 五、分镜图（批量）

`studio_gen_image_batch`（prompts[] = 各行提示词，每发 ≤8，32 行 = 4 发）→ 作业回喂 →
`metadata.shots[i].frame` 写 `output/<名>` → `studio_canvas_save`。

带 `refs.images` 的行拆逐行 `studio_gen_image`（`refs` = 磁盘路径）：批的参考面是共享的，
逐行不同就拆发，不硬塞一批。参考落图腿 —— 角色 / 风格一致性进分镜图，片腿靠 first_frame
继承（见六）。家族只 qwen21 吃参考（`edit_multi_ref` 真，25 步干净且跟随参考图）；krea2 Turbo
少步档不吃参考 token（2026-12-25 真机账：带参考满屏块状噪、同几何无参考干净），能力位已关 ——
带参考的行把故事板节点图腿家族钉 qwen21，发 krea2 = 引擎显式拒（capability_unsupported），
原码回对话，不为它换家族绕过。

## 六、成片（逐行）

`studio_gen_video_batch` 的 first_frame 是**批共享**——行首帧各不相同时拆逐行
`studio_gen_video`（detach 逐发到终态再回喂）：first_frame = 行 frame 的磁盘路径、
frames = 帧网格；续接行真链优先 —— 上一行的记录 id 进 `continue_from`（引擎账
`metrics.continuation_record.id`），记录缺失 / 被逐出时上一行的尾帧当 `first_frame`
锚点（host 抽帧），两样都没有显式拒不静默回落。
无锚点的 t2v 行可共一批。写回 `metadata.shots[i].video` → `studio_canvas_save`。

步数默认不传：宿主缺省补出厂配对（pika 默认 LoRA + 出厂步数 + euler，显式位一律优先 ——
2026-12-25 真机账：不挂配对跑 20 步，几秒成片十分钟起步）。agent 只为对时长负责时才自己
传步数；传了就对那一发负责。

画布钉小档（2026-12-25 真机账）：故事板视频腿按节点默认 480×832（或 832×480）发，帧数 =
行时长落 17n+5 网格（5 秒 = 124）；1024×576 配 ≥158 帧在 24G 卡上是 OOM 边缘（实测峰值
23.9 / 24.4 GiB），175 帧直接溢。`vram_oom` 回来降一档画布重发（1024×576 → 832×480），
不拿同一足迹反复撞；连撞两档仍 OOM 就把那一发的几何与帧数明账报对话，不静默换小档糊弄。

片腿不重发行参考：首尾帧锚点与全参考是两条独立管线（引擎显式拒同时请求），参考已经进
分镜图（五）—— 带着锚点再发参考 = 引擎拒。用户点名要纯参考成片（不分镜图、ref2va）才
摘 first_frame 发 `ref_images`：那是显式决定，不是默认。

**链全片顺手记一笔**：续接发的作业 artifacts 除段片外还带 `<段名>.chain.mp4` —— 引擎把链上
各段按序拼接的合并产物（api 侧当一等产物回喂，`metrics.continuation_record.chain_full.mp4`）。
**末条续接行**的那一份就是全链合并片，记下它的名字（第七节铺流程要用）。拼接是便利产物：
失败只落账（`chain_error`）不砸作业 —— 没有就没有，不硬凑、不为它重发。

## 七、流程图（把结果铺成连线的流程）

五、六已把每行 `frame` / `video` 写进 `metadata.shots`。这一节把整条流程铺成看得见的连线图 ——
在故事板节点之外补**每行两枚节点**（分镜图 image + 成片 video）并连线，一次 `studio_canvas_save`。
故事板节点本身不动（行内缩略与坞动作照旧），只在外围补流程节点 —— 用户看画布即知做了哪些动作、
流程与结果都在。

每行两枚节点（`metadata.path` = 该行产物坐标 `output/<名>`）：

```json
{
  "nodes": [
    { "id": "frame1", "type": "image", "title": "分镜 1",
      "position": { "x": 860, "y": 0 }, "width": 340, "height": 360,
      "metadata": { "path": "output/<该行 frame 名>" } },
    { "id": "video1", "type": "video", "title": "成片 1",
      "position": { "x": 1260, "y": 0 }, "width": 340, "height": 240,
      "metadata": { "path": "output/<该行 video 名>" } }
  ],
  "connections": [
    { "id": "c-sb-frame1", "fromNodeId": "sb1", "toNodeId": "frame1" },
    { "id": "c-frame1-video1", "fromNodeId": "frame1", "toNodeId": "video1" }
  ]
}
```

- 落位四列竖排：提示词(x≈0) → 故事板(x≈420) → 分镜图(x≈860) → 成片(x≈1260)，
  每行 y 递增一个节点高，横向一眼读出流程方向；
- 连线逐行：故事板 → 该行分镜图 → 该行成片（提示词 → 故事板在第三节已落）；
- 行没有 `frame` / `video`（没跑或失败）→ 那一组节点不落，不摆空位、不连空线；
- 这一节只补节点与连线，不改 `metadata.shots`（故事板节点与运行侧的账保持原样）。

**合并成片收尾**（有续接链时）：第六节记下的全链合并片（`<段名>.chain.mp4`）落一枚 `video`
节点（标题「合并成片」、`metadata.path` = `output/<该 chain 名>`），摆在成片列右侧（x≈1660），
接在链上各续接行成片的下游 —— 每条 `cont` 行的成片节点 → 合并成片（它拼的就是这些段）。
没有续接链（全 t2v / 单行 / 合并片拼接失败）就不落这枚，不摆空位。

```json
{
  "nodes": [
    { "id": "merged", "type": "video", "title": "合并成片",
      "position": { "x": 1660, "y": 140 }, "width": 340, "height": 240,
      "metadata": { "path": "output/<第六节记下的 chain 名>" } }
  ],
  "connections": [
    { "id": "c-video1-merged", "fromNodeId": "video1", "toNodeId": "merged" },
    { "id": "c-video2-merged", "fromNodeId": "video2", "toNodeId": "merged" }
  ]
}
```

**参考图也落**（行上有 `refs.images` 时）：参考是故事板的**输入**不是输出 —— 跟提示词一样
摆在故事板上游。唯一坐标一枚（去重 —— 同一张参考服务多行只落一枚节点），`metadata.path` =
该参考坐标，标题 `参考 · <basename>`。落位与提示词同列（x≈0，摆在提示词节点下方，多枚逐枚
纵排、y 递增一个节点高）；连线只有一条：**参考 → 故事板**（与 提示词 → 故事板 同形）——
不连 故事板 → 参考（参考不是故事板的输出），也不连 参考 → 分镜图（参考进故事板即止；
它服务哪几行，故事板行上的 `refs.images` 就是账）。分镜图 / 成片 / 合并成片各列照四列落位
（x≈860 / 1260 / 1660），不因参考右移。行没参考不落，不摆空位。

```json
{
  "nodes": [
    { "id": "ref1", "type": "image", "title": "参考 · character.png",
      "position": { "x": 0, "y": 460 }, "width": 340, "height": 360,
      "metadata": { "path": "input/character.png" } }
  ],
  "connections": [
    { "id": "c-ref1-sb1", "fromNodeId": "ref1", "toNodeId": "sb1" }
  ]
}
```

## 八、配方桥（可选收尾）

`studio_recipes_save`：segments[] 逐行一段（prompt = 景别 · 运镜。plot、duration_sec、
mode、first_frame）—— 存完 `studio_recipes_load` 读回导演 spec（配方 assets/ 复制进
input/，交回引擎可用的相对名）。

## 九、纪律

- 错误码显式原样回喂（`llm_storyboard_invalid` / `frames_invalid` / `agent_writes_disabled` /
  `recipes_*`），不吞不改写；
- 不为「跑得通」静默改用户没批准的参数（时长 / 模式 / 尺寸都是行上的账）；
- 读类工具（storyboard_shots / recipes_load / canvas_get / canvas_list / caps / models_*）
  不进审计；写侧全走 canvas_save / recipes_save（`agent_writes` 总闸 + 审计 jsonl）；
- 本剧本只能引导、不能执法 —— 硬契约全在工具里，与本文不符时以工具的显式拒为准。