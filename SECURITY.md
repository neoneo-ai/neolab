# 安全策略 / Security Policy

> **中文**（主档）· **English**: 见下方英文段（同一文件，GitHub 安全标签页会直接渲染本档）。

## 上报漏洞 / Reporting a vulnerability

请通过 GitHub 的 **Security → Advisories → New draft security advisory** 提交（私有披露，修复后再公开），
或开一个 issue 注明「安全上报」并附最小复现。请勿在公开 issue 里直接贴敏感细节（如令牌、本地路径中的用户名）。

Report via GitHub's **Security → Advisories → New draft security advisory** (private disclosure, made
public after the fix), or open an issue tagged as a security report with a minimal reproduction. Avoid
pasting sensitive details (tokens, usernames in local paths) directly in public issues.

## 支持版本 / Supported versions

| 版本 | 支持 |
| --- | --- |
| 0.1.x | ✅ 当前 |
| < 0.1 | ❌ |

本项目处于早期（v0.1.0），安全修复随最新公开发布交付；不做跨大版本的回溯维护。

This project is early-stage (v0.1.0); security fixes ship with the latest public release, with no
backport maintenance across major versions.

## 范围 / Scope

- **引擎（`engine/`，Python）**：模型加载与反量化路径、CLI / HTTP 服务的输入处理。
- **Studio（`studio/`，Node/TS + Tauri 2 + Web）**：宿主路由、壳命令（文件/目录打开、外链 scheme 门）、
  前端渲染。
- **不在范围**：模型权重本身的可信度（来自 HuggingFace 等上游）、GPU 驱动层问题。

- **Engine (`engine/`, Python)**: model loading and dequantization paths, CLI / HTTP service input handling.
- **Studio (`studio/`, Node/TS + Tauri 2 + Web)**: host routes, shell commands (file/dir open, external-link
  scheme gate), frontend rendering.
- **Out of scope**: trustworthiness of model weights themselves (from HuggingFace etc.), GPU driver issues.

## 披露口径 / Disclosure

修复落地后随发布公开 advisory；致谢报告者（如愿意）。厚报不厚酬——本项目是个人自研引擎，按最佳努力交付。

Once the fix lands, the advisory is published with the release; the reporter is credited (if willing).
Best-effort, no paid bounty — this is a self-built engine.