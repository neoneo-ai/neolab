# -*- coding: utf-8 -*-
"""MCP agent 面冒烟（阶段 3.1）：纯 stdlib 讲 JSON-RPC over Streamable HTTP。

跑法（服务先起，回环免 token）：
  python scripts/smoke_agent.py [base_url]        # 缺省 http://127.0.0.1:8765

判据：
  1. initialize 握手拿到会话 id；notifications/initialized 不报错；
  2. tools/list = 注册表 12 枚只读工具；
  3. tools/call studio_info 成功且键齐；
  4. tools/call studio_media_list 与 GET /studio/media/list 同构
     （剥 success 位与 neo_token 查询参数后深度相等 —— 阶段 3 的 parity 精神）；
  5. 显式失败码同源：空名 prompts_load → isError + prompts_name_missing；
  6. 未知工具 → isError + tool_not_found（不炸服务）。

退出码 = 失败判据数（0 = 全过）。脚本保持纯 ASCII 以外的中文只进字符串字面量；
源文件本身 UTF-8 无 BOM（本目录冒烟脚本的既有口径）。
"""
import json
import re
import sys
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8765').rstrip('/')
MCP = BASE + '/mcp'

EXPECT_TOOLS = [
    'studio_info', 'studio_caps', 'studio_media_list', 'studio_media_text',
    'studio_prompts_list', 'studio_prompts_load', 'studio_recipes_list',
    'studio_canvas_list', 'studio_canvas_get', 'studio_tasks_list',
    'studio_models_list', 'studio_settings_get',
    'studio_gen_image', 'studio_gen_video', 'studio_job_get', 'studio_job_events', 'studio_job_cancel',
    'studio_prompts_save', 'studio_prompts_delete', 'studio_recipes_save', 'studio_recipes_delete',
    'studio_canvas_save', 'studio_canvas_delete', 'studio_media_take', 'studio_media_delete',
    'studio_media_upload',
]

failures = 0


def check(name, ok, detail=''):
    global failures
    mark = 'PASS' if ok else 'FAIL'
    if not ok:
        failures += 1
    line = f'  {mark}  {name}'
    if detail:
        line += f'  {detail}'
    print(line)


# 本机代理环境变量会把 127.0.0.1 也送进代理（Clash 之类）—— 判据必须直连。
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def rpc(method, params, session=None, notify=False):
    """一发 JSON-RPC；返回 (status, headers, 解析后的响应体或 None)。"""
    body = {'jsonrpc': '2.0', 'method': method, 'params': params}
    if not notify:
        body['id'] = rpc.next_id
        rpc.next_id += 1
    data = json.dumps(body).encode('utf-8')
    headers = {'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream'}
    if session:
        headers['mcp-session-id'] = session
    req = urllib.request.Request(MCP, data=data, headers=headers, method='POST')
    try:
        with _opener.open(req, timeout=30) as resp:
            raw = resp.read().decode('utf-8')
            ctype = resp.headers.get('content-type', '')
            return resp.status, resp.headers, _parse(raw, ctype)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode('utf-8', 'replace')
        return exc.code, exc.headers, _parse(raw, exc.headers.get('content-type', ''))


rpc.next_id = 1


def _parse(raw, ctype):
    if 'text/event-stream' in ctype:
        for line in raw.splitlines():
            if line.startswith('data:'):
                return json.loads(line[5:].strip())
        return None
    if not raw.strip():
        return None
    return json.loads(raw)


def strip_token(value):
    """深度剥 neo_token 查询参数（与宿主侧 agent_tools.stripToken 同口径）。"""
    if isinstance(value, str):
        if 'neo_token=' not in value:
            return value
        head, sep, tail = value.partition('?')
        if not sep:
            return value
        parts = []
        for pair in tail.split('&'):
            if pair and not pair.startswith('neo_token='):
                parts.append(pair)
        return head + '?' + '&'.join(parts) if parts else head
    if isinstance(value, list):
        return [strip_token(item) for item in value]
    if isinstance(value, dict):
        return {key: strip_token(item) for key, item in value.items()}
    return value


def main():
    print(f'== MCP agent 面冒烟 · {MCP} ==')

    status, headers, resp = rpc('initialize', {
        'protocolVersion': '2025-06-18',
        'capabilities': {},
        'clientInfo': {'name': 'smoke-agent', 'version': '0.0.0'},
    })
    session = headers.get('mcp-session-id', '')
    check('initialize 握手', status == 200 and session != '', f'status={status} session={bool(session)}')
    if not session:
        print('  会话没拿到，后面没法跑')
        return 1
    server_info = (resp or {}).get('result', {}).get('serverInfo', {})
    check('serverInfo 点名 studio agent', str(server_info.get('name', '')).endswith('-agent'),
          f'name={server_info.get("name")}')

    status, _, resp = rpc('notifications/initialized', {}, session=session, notify=True)
    check('notifications/initialized 不报错', status in (200, 202), f'status={status}')

    status, _, resp = rpc('tools/list', {}, session=session)
    names = sorted(tool['name'] for tool in (resp or {}).get('result', {}).get('tools', []))
    check('tools/list = 12 枚只读工具', names == sorted(EXPECT_TOOLS), f'count={len(names)}')

    status, _, resp = rpc('tools/call', {'name': 'studio_info', 'arguments': {}}, session=session)
    result = (resp or {}).get('result', {})
    payload = result.get('structuredContent') or json.loads((result.get('content') or [{}])[0].get('text', '{}'))
    check('studio_info 成功且键齐',
          not result.get('isError') and all(key in payload for key in
          ('app', 'version', 'data_dir', 'model_root', 'engine_state', 'caps')),
          f'engine_state={payload.get("engine_state")}')

    status, _, resp = rpc('tools/call', {'name': 'studio_media_list',
                                         'arguments': {'id': 'output', 'limit': 5}}, session=session)
    tool_payload = (resp or {}).get('result', {}).get('structuredContent')
    req = urllib.request.Request(BASE + '/studio/media/list?id=output&limit=5')
    with _opener.open(req, timeout=30) as resp2:
        route_body = json.loads(resp2.read().decode('utf-8'))
    route_body.pop('success', None)
    check('studio_media_list 与路由同构',
          strip_token(route_body) == tool_payload,
          f'items={len((tool_payload or {}).get("items", []))}')

    status, _, resp = rpc('tools/call', {'name': 'studio_prompts_load', 'arguments': {'name': ''}}, session=session)
    result = (resp or {}).get('result', {})
    code = json.loads((result.get('content') or [{}])[0].get('text', '{}')).get('code')
    check('空名 prompts_load → isError + 同源 code',
          bool(result.get('isError')) and code == 'prompts_name_missing', f'code={code}')

    # 3.3 写闸：默认关 = 显式拒；HTTP 开闸后写读删闭环；再关回去（不污染用户配置）。
    status, _, resp = rpc('tools/call', {'name': 'studio_prompts_save',
                                         'arguments': {'name': 'agent_smoke', 'text': 'x'}}, session=session)
    result = (resp or {}).get('result', {})
    code = json.loads((result.get('content') or [{}])[0].get('text', '{}')).get('code')
    check('写闸默认关 → agent_writes_disabled',
          bool(result.get('isError')) and code == 'agent_writes_disabled', f'code={code}')

    req = urllib.request.Request(
        BASE + '/studio/settings',
        data=json.dumps({'agent_writes': True}).encode('utf-8'),
        headers={'Content-Type': 'application/json'}, method='POST')
    with _opener.open(req, timeout=15) as resp2:
        check('HTTP 开闸 200', resp2.status == 200)
    status, _, resp = rpc('tools/call', {'name': 'studio_prompts_save',
                                         'arguments': {'name': 'agent_smoke', 'text': 'hello agent smoke'}},
                          session=session)
    saved = (resp or {}).get('result', {})
    check('开闸后 prompts_save 成功', not saved.get('isError'))
    status, _, resp = rpc('tools/call', {'name': 'studio_prompts_load',
                                         'arguments': {'name': 'agent_smoke'}}, session=session)
    loaded = json.loads(((resp or {}).get('result', {}).get('content') or [{}])[0].get('text', '{}'))
    check('开闸后 prompts_load 读回', loaded.get('text') == 'hello agent smoke')
    status, _, resp = rpc('tools/call', {'name': 'studio_prompts_delete',
                                         'arguments': {'name': 'agent_smoke'}}, session=session)
    check('开闸后 prompts_delete 收干净', not (resp or {}).get('result', {}).get('isError'))
    req = urllib.request.Request(
        BASE + '/studio/settings',
        data=json.dumps({'agent_writes': False}).encode('utf-8'),
        headers={'Content-Type': 'application/json'}, method='POST')
    with _opener.open(req, timeout=15) as resp2:
        check('闸关回去 200', resp2.status == 200)

    # 3.2 引擎拒收探针：坏家族在入队前被引擎显式拒（不占 GPU、不等作业）。
    status, _, resp = rpc('tools/call', {'name': 'studio_gen_image',
                                         'arguments': {'prompt': 'x', 'family': 'no_such_family'}}, session=session)
    result = (resp or {}).get('result', {})
    code = json.loads((result.get('content') or [{}])[0].get('text', '{}')).get('code')
    check('坏家族 → 引擎入队前显式拒（非闸门码）',
          bool(result.get('isError')) and code not in ('', 'engine_unavailable', 'engine_starting'),
          f'code={code}')
    status, _, resp = rpc('tools/call', {'name': 'studio_job_get', 'arguments': {'job_id': 'no_such_job'}},
                          session=session)
    result = (resp or {}).get('result', {})
    code = json.loads((result.get('content') or [{}])[0].get('text', '{}')).get('code')
    check('未知作业 → 引擎同源 code（job_not_found 类）',
          bool(result.get('isError')) and code not in ('', 'engine_unavailable'), f'code={code}')

    status, _, resp = rpc('tools/call', {'name': 'studio_no_such_tool', 'arguments': {}}, session=session)
    result = (resp or {}).get('result', {})
    code = json.loads((result.get('content') or [{}])[0].get('text', '{}')).get('code')
    check('未知工具 → isError + tool_not_found（不炸服务）',
          bool(result.get('isError')) and code == 'tool_not_found', f'code={code}')

    status, _, resp = rpc('tools/call', {'name': 'studio_info', 'arguments': {}}, session=session)
    check('炸不了：坏调用之后服务还在答', status == 200, f'status={status}')

    print(f'== 冒烟退出码：{failures}（非 0 = 有判据红）==')
    return failures


if __name__ == '__main__':
    sys.exit(main())