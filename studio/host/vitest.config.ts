import { defineConfig } from 'vitest/config'

export default defineConfig({
  test: {
    include: ['tests/**/*.test.ts'],
    // 临时落点以系统临时目录为主（os.tmpdir，跨机可移植；测试辅助 tests/helpers/tmp.ts 执法）。
    testTimeout: 30_000,
  },
})