import { defineConfig } from 'vitest/config'

export default defineConfig({
  test: {
    include: ['tests/**/*.test.ts'],
    // 临时落点钉 D:（仓库口径：pytest basetemp 钉 D:\tmp\…，Node 侧同纪律）；
    // 无 D: 盘的机器回落系统临时目录（测试辅助 tests/helpers/tmp.ts 执法）。
    testTimeout: 30_000,
  },
})