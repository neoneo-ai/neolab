---
name: director_craft
cn_name: 导演台场面流程
tags: [导演台, 3D, 镜头, 截图, 场面, 故事板]
description: 导演台（3D 扩展）场面流程剧本：列镜头 → 读档 / 存场 → 截图落素材库 → 喂故事板行 frame
category: task
---

# 导演台场面流程（3D 导演台扩展的 agent 腿）

**适用**：目标涉及在导演台摆 3D 场面、截图当分镜帧 / 参考图、或存取镜头。
导演台是扩展（neolab-director-ext）：3D 舞台在浏览器页里，agent 经五枚工具驱动 ——
工具在宿主侧入队命令，页轮询领取执行、结果回账。**页必须打开**（创作板块点「3D 导演台」）；
没开时工具显式拒 `director_page_unavailable`：告诉用户去开页，不自行重试。
行契约与画布形状详见姊妹剧本 `storyboard_craft`（本文只管导演台这一段）。

## 一、自检（只读）

1. `director_scene_list` —— 已有镜头清单（id / label / 更新时间 / 人数 / 道具数，新在前）；
   这是只读工具，不受写闸；
2. 写工具（save / load / screenshot）受 `agent_writes` 总闸：关着显式拒
   `agent_writes_disabled` —— 告诉用户去设置页打开，不绕不重试。

## 二、摆场面

live 场面的遥控 = `director_stage`（action = 页的动作词表；写闸；页须打开）。
先 `action="actions"` 拿全清单、`action="meta/list"` 拿素体 / 姿势预设 / 道具 / 外观词表
（**别猜键**）。摆场面一条链：

1. **演员**：`member/add`（key = 素体，素体词表在 meta/list 的 models）→ `member/list` 回读；
2. **姿势**（二选一，都只打当前素体）：
   - 库条目（上百条，可检索）：`pose/list`（q 关键词命中 label / id / 中文分类 / 英文 tags，
     group = 组键 stand|sit|kneel|lie|move|fight|calm|express|dance|hand|other，
     gender = male|female；回 matched / limit / truncated 明账 + 条目投影
     id / label / groups / categories / tags —— 默认只回 16 条，truncated 就收窄 q
     或提 limit（顶 100）；分组词表 `withCategories: true` 才带）→ `pose/apply`（id）；
   - 程序化预设（8 条）：`preset/list` → `preset/apply`（key）；
3. **走位**：`member/move`（x / z / rotationY 绝对，或 dx / dz / dRot 相对步进）→
   `member/list` 回读；
4. **道具**：`prop/add`（key）→ `prop/attach`（挂手骨）/ `prop/ground`（落地）→ `prop/list` 回读；
5. **机位**：`camera/frame`（factor>1 拉远全景 / <1 推近特写，elev>0 俯 / <0 仰）→
   `camera/read` 回读；要精确复位用 `camera/pose`（position / target / fov）；
6. **环境**：`look/set`（外观档）/ `hdri/set`（name = HDRI 库条目名，`clear` 回纯色）/
   `materials/set`（clay 黏土 previz ｜ source 源材质出片级）；
7. **动画**（可选）：`timeline/script`（节拍脚本）+ `playback/set`（播放 / 跳时刻）；
8. **出图**：`director_screenshot` → 要存档再 `director_scene_save`。

场面读写（存储层，与上面的遥控分开）：
- 载入已有镜头：`director_scene_load`（id 从清单里挑）→ 整场替换
  （角色 / 姿势 / 道具 / 机位全复原；页上 currentShot 记上这条，之后「送到画布」带链回去）；
- 存 live 舞台：`director_scene_save`（label 必填、note 可空）→ 页序列化当前场面 →
  落 `<数据根>/director/shots/`，回镜头 id；给了 `file` = 直存这份，不要页。

## 三、截图

`director_screenshot`（name 可空）→ 页当前视角的干净帧，按页上已选输出规格
（画幅比 / 分辨率倍率，是用户在页上的选择）裁切 → 落 `gallery/Director/`，
回媒体坐标 `{id, filename}`。截图截的是「当前机位」：换构图先在页上动机位
（景别 / 角度 / 命名机位都是页上按钮），再截。

## 四、喂故事板行（可选收尾）

截图的 `id`（`gallery/Director/…`）可以直接写进故事板节点行的 `frame`：
`studio_canvas_get` → 找故事板节点 → `metadata.shots[i].frame = <id>` → `studio_canvas_save`。
行级 [片] 的 first_frame 吃这一帧（素材坐标认 `gallery/` 根），与行级 [分镜图]
产物同源 —— 导演台截图与批量分镜图是两条并行的帧来源。

## 五、纪律

- 错误码显式原样回喂（`director_page_unavailable` / `director_page_timeout` /
  `director_page_action_failed` / `agent_writes_disabled` / `director_not_found` /
  `director_bad_request`），不吞不改写；
- 只读工具与只读动作（director_scene_list；director_stage 的 actions / meta/list /
  pose/list / member/list / camera/read 等）不受写闸；改场面的动作与 scene_save /
  scene_load / screenshot 同受 `agent_writes` 总闸（审计 jsonl 同一本账）；
- 本剧本只能引导、不能执法 —— 硬契约全在工具里，与本文不符时以工具的显式拒为准。