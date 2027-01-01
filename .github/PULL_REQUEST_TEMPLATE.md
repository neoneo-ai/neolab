## 变更 / What changed

<!-- 一段话说清改了什么、为什么。 / One paragraph: what changed and why. -->

## 判据 / Verification

- [ ] 对应 lane 测试全绿（host `npm test` / web `npm run test:js` / engine `pytest`）
- [ ] typecheck 零错
- [ ] 中文用户面文档与英文镜像同轮更新（`*.md` ↔ `*.en.md`、CHANGELOG 双语）
- [ ] PROGRESS 收口一条（判据不过也照落 FAIL 与原因，不粉饰）
- [ ] 日志英文 ASCII；文档 / 脚本不写机器本地绝对路径

<!-- English: tests green on the relevant lane, typecheck clean, bilingual mirrors updated in the same
round, a PROGRESS entry recorded (FAILs included, never papered over), logs in English ASCII, no
machine-local absolute paths in docs or scripts. -->