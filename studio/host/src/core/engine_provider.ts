/**
 * 引擎数据缝：模型库那几条路由要吃的引擎侧数据（模型清单 + manifest 能力位）。
 *
 * 阶段 1 批次 2 先立缝：宿主上 `engine` 恒为 null（引擎没接入 = 空清单如实报，
 * 不假装有模型）；批次 7 的 engine_link（引擎 HTTP 子进程）接入后把真数据源填进来，
 * 路由与汇总逻辑一行不用改。
 */
export interface EngineModelEntry {
  path: string
  name?: string
  role?: string
  quant?: string
  quant_form?: string
  vae_kind?: string
  adapter_variant?: string
  size_gb?: number
  engine_family?: string
}

export interface EngineProvider {
  /** 引擎文件清单（registry 扫描那一发）：路径 + 签名家族 + 码制形态。 */
  models(): Promise<EngineModelEntry[]>
  /** 引擎 manifest（能力位权威来源）；装配中 / 失败给 null。 */
  manifest(): Promise<Record<string, unknown> | null>
}