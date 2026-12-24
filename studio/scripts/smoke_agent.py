# -*- coding: utf-8 -*-
"""MCP agent smoke (phase 3.1): pure stdlib JSON-RPC over Streamable HTTP.

Usage (server already running, loopback needs no token):
  python scripts/smoke_agent.py [base_url]        # default http://127.0.0.1:8765

Checks:
  1. initialize handshake gets a session id; notifications/initialized is accepted;
  2. tools/list = full builtin registry (54 tools);
  3. tools/call studio_info succeeds with required keys;
  4. tools/call studio_media_list matches GET /studio/media/list
     (deep-equal after stripping success flag and neo_token query param);
  5. explicit failure code parity: empty-name prompts_load -> isError + prompts_name_missing;
  6. unknown tool -> isError + tool_not_found (server stays alive).

Exit code = number of failed checks (0 = all pass). Console output is English
ASCII only (repo rule: cp936 mangles CJK through pipes); this source file stays
UTF-8 without BOM.
"""
import json
import sys
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8765').rstrip('/')
MCP = BASE + '/mcp'

EXPECT_TOOLS = [
    'studio_info', 'studio_caps', 'studio_media_list', 'studio_media_text',
    'studio_prompts_list', 'studio_prompts_load', 'studio_recipes_list', 'studio_recipes_load',
    'studio_storyboard_shots',
    'studio_skills_list', 'studio_skills_load',
    'studio_canvas_list', 'studio_canvas_get', 'studio_tasks_list',
    'studio_models_list', 'studio_settings_get', 'studio_logs', 'studio_telemetry', 'studio_memory',
    'studio_gen_image', 'studio_gen_video', 'studio_gen_image_batch', 'studio_gen_video_batch', 'studio_gen_preview',
    'studio_job_get', 'studio_job_events', 'studio_job_cancel',
    'studio_session_unload', 'studio_session_load', 'studio_turbo',
    'studio_models_gaps', 'studio_model_hub_state', 'studio_model_fetch',
    'studio_continuation_record', 'studio_artifact_request',
    'studio_prompts_save', 'studio_prompts_delete', 'studio_recipes_save', 'studio_recipes_delete',
    'studio_canvas_save', 'studio_canvas_delete',
    'studio_media_take', 'studio_media_delete', 'studio_media_upload',
    'studio_models_scan', 'studio_engine_restart', 'studio_shell', 'studio_shell_bg',
    'studio_providers', 'studio_tela_serve', 'studio_comfyui',
    'studio_gen_presets_list', 'studio_gen_presets_save', 'studio_gen_presets_delete',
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


# Local proxy env vars can route 127.0.0.1 through a proxy (Clash & friends) - checks must go direct.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def rpc(method, params, session=None, notify=False):
    """One JSON-RPC call; returns (status, headers, parsed response body or None)."""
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
    """Deep-strip neo_token query params (same rule as host-side agent_tools.stripToken)."""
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
    print(f'== MCP agent smoke: {MCP} ==')

    status, headers, resp = rpc('initialize', {
        'protocolVersion': '2025-06-18',
        'capabilities': {},
        'clientInfo': {'name': 'smoke-agent', 'version': '0.0.0'},
    })
    session = headers.get('mcp-session-id', '')
    check('initialize handshake', status == 200 and session != '', f'status={status} session={bool(session)}')
    if not session:
        print('  no session id; cannot continue')
        return 1
    server_info = (resp or {}).get('result', {}).get('serverInfo', {})
    check('serverInfo names studio agent', str(server_info.get('name', '')).endswith('-agent'),
          f'name={server_info.get("name")}')

    status, _, resp = rpc('notifications/initialized', {}, session=session, notify=True)
    check('notifications/initialized accepted', status in (200, 202), f'status={status}')

    status, _, resp = rpc('tools/list', {}, session=session)
    names = sorted(tool['name'] for tool in (resp or {}).get('result', {}).get('tools', []))
    check(f'tools/list = full registry ({len(EXPECT_TOOLS)} tools)', names == sorted(EXPECT_TOOLS), f'count={len(names)}')

    status, _, resp = rpc('tools/call', {'name': 'studio_info', 'arguments': {}}, session=session)
    result = (resp or {}).get('result', {})
    payload = result.get('structuredContent') or json.loads((result.get('content') or [{}])[0].get('text', '{}'))
    check('studio_info ok with required keys',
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
    check('studio_media_list matches route',
          strip_token(route_body) == tool_payload,
          f'items={len((tool_payload or {}).get("items", []))}')

    status, _, resp = rpc('tools/call', {'name': 'studio_prompts_load', 'arguments': {'name': ''}}, session=session)
    result = (resp or {}).get('result', {})
    code = json.loads((result.get('content') or [{}])[0].get('text', '{}')).get('code')
    check('empty-name prompts_load -> isError + same code',
          bool(result.get('isError')) and code == 'prompts_name_missing', f'code={code}')

    # 3.3 writes gate: default closed = explicit reject; HTTP opens it; write/read/delete loop; close again
    # (do not pollute user config).
    status, _, resp = rpc('tools/call', {'name': 'studio_prompts_save',
                                         'arguments': {'name': 'agent_smoke', 'text': 'x'}}, session=session)
    result = (resp or {}).get('result', {})
    code = json.loads((result.get('content') or [{}])[0].get('text', '{}')).get('code')
    check('writes gate default closed -> agent_writes_disabled',
          bool(result.get('isError')) and code == 'agent_writes_disabled', f'code={code}')

    req = urllib.request.Request(
        BASE + '/studio/settings',
        data=json.dumps({'agent_writes': True}).encode('utf-8'),
        headers={'Content-Type': 'application/json'}, method='POST')
    with _opener.open(req, timeout=15) as resp2:
        check('HTTP open gate 200', resp2.status == 200)
    status, _, resp = rpc('tools/call', {'name': 'studio_prompts_save',
                                         'arguments': {'name': 'agent_smoke', 'text': 'hello agent smoke'}},
                          session=session)
    saved = (resp or {}).get('result', {})
    check('prompts_save succeeds after gate open', not saved.get('isError'))
    status, _, resp = rpc('tools/call', {'name': 'studio_prompts_load',
                                         'arguments': {'name': 'agent_smoke'}}, session=session)
    loaded = json.loads(((resp or {}).get('result', {}).get('content') or [{}])[0].get('text', '{}'))
    check('prompts_load reads back after gate open', loaded.get('text') == 'hello agent smoke')
    status, _, resp = rpc('tools/call', {'name': 'studio_prompts_delete',
                                         'arguments': {'name': 'agent_smoke'}}, session=session)
    check('prompts_delete cleans up after gate open', not (resp or {}).get('result', {}).get('isError'))
    req = urllib.request.Request(
        BASE + '/studio/settings',
        data=json.dumps({'agent_writes': False}).encode('utf-8'),
        headers={'Content-Type': 'application/json'}, method='POST')
    with _opener.open(req, timeout=15) as resp2:
        check('gate closed back 200', resp2.status == 200)

    # 3.2 engine rejection probe: bad family is rejected by the engine before enqueue
    # (no GPU work, no job wait).
    status, _, resp = rpc('tools/call', {'name': 'studio_gen_image',
                                         'arguments': {'prompt': 'x', 'family': 'no_such_family'}}, session=session)
    result = (resp or {}).get('result', {})
    code = json.loads((result.get('content') or [{}])[0].get('text', '{}')).get('code')
    check('bad family -> engine rejects before enqueue (non-gate code)',
          bool(result.get('isError')) and code not in ('', 'engine_unavailable', 'engine_starting'),
          f'code={code}')
    status, _, resp = rpc('tools/call', {'name': 'studio_job_get', 'arguments': {'job_id': 'no_such_job'}},
                          session=session)
    result = (resp or {}).get('result', {})
    code = json.loads((result.get('content') or [{}])[0].get('text', '{}')).get('code')
    check('unknown job -> engine same code (job_not_found class)',
          bool(result.get('isError')) and code not in ('', 'engine_unavailable'), f'code={code}')

    status, _, resp = rpc('tools/call', {'name': 'studio_no_such_tool', 'arguments': {}}, session=session)
    result = (resp or {}).get('result', {})
    code = json.loads((result.get('content') or [{}])[0].get('text', '{}')).get('code')
    check('unknown tool -> isError + tool_not_found (server alive)',
          bool(result.get('isError')) and code == 'tool_not_found', f'code={code}')

    status, _, resp = rpc('tools/call', {'name': 'studio_info', 'arguments': {}}, session=session)
    check('service still answers after bad calls', status == 200, f'status={status}')

    print(f'== smoke exit code: {failures} (non-zero = failed checks) ==')
    return failures


if __name__ == '__main__':
    sys.exit(main())