"""把 ComfyUI 保存的 UI 格式工作流原样转成 API 格式并投递（不改配方）。

只做两件事，都不碰配方语义：
  1. UI(nodes+links+widgets_values) -> API(class_type+inputs) 的线格式转换：
     以保存件 inputs 数组为权威 —— 每个条目的 name 就是 API 的扁平键（动态输入
     展开后服务端认 "values.a" / "format.codec" 这类点分键，与前端保存名一致），
     widget 条目按数组顺序位置消费 widgets_values（被链接的 widget 旧值仍占一个位，
     链接生效时旧值不生效）；纯连线条目有链接就发 [origin_node, origin_slot]。
  2. 版本漂移兜底：必填 widget 输入在 widgets_values 里没位时落 object_info 默认值；
     必填连线输入缺链接且该节点没有任何消费者（孤立节点，如已弃用的 EasyCache）
     时整节点丢弃并逐条声明。枚举垫片 SHIMS 保留（当前为空）。
悬空链接（来源节点已删/未注册）直接丢。

用法：python cmp_official_run.py [--workflow=<path>] [--dry]
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8188"
WIDGET_SCALARS = {"INT", "FLOAT", "STRING", "BOOLEAN"}
SHIMS = {}


def get_json(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def post_json(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def widget_type(spec):
    if isinstance(spec, str):
        return spec if spec in WIDGET_SCALARS else None
    if not isinstance(spec, (list, tuple)) or not spec:
        return None
    head = spec[0]
    if isinstance(head, (list, tuple)):
        return "COMBO"
    if head == "COMBO" or str(head).startswith("COMFY_"):
        return "COMBO"
    return head if head in WIDGET_SCALARS else None


def convert(wf, shims_applied):
    nodes = {str(n["id"]): n for n in wf["nodes"]}
    links = {int(l[0]): l for l in wf.get("links", [])}
    consumers = {str(l[3]) for l in wf.get("links", [])}
    info_cache = {}
    graph = {}
    for nid, node in nodes.items():
        ctype = node["type"]
        if node.get("mode") == 2:
            shims_applied.append(f"skip muted node {nid} {ctype}")
            continue
        try:
            if ctype not in info_cache:
                info_cache[ctype] = get_json(f"{BASE}/object_info/{ctype}")[ctype]
        except KeyError:
            shims_applied.append(f"skip frontend-only node {nid} {ctype}")
            continue
        except urllib.error.HTTPError:
            shims_applied.append(f"skip unregistered node {nid} {ctype}")
            continue
        spec = info_cache[ctype]
        widgets = node.get("widgets_values") or []
        inputs = {}
        wi = 0
        for entry in node.get("inputs", []):
            name = entry.get("name")
            if not name:
                continue
            link_id = entry.get("link")
            if entry.get("widget") is not None:
                value = widgets[wi] if wi < len(widgets) else None
                wi += 1
                if link_id is not None:
                    link = links.get(int(link_id))
                    if link is None or str(link[1]) not in nodes:
                        if value is not None:
                            inputs[name] = value
                            shims_applied.append(
                                f"node {nid} {ctype}.{name}: dangling link, keep widget value")
                        continue
                    inputs[name] = [str(link[1]), int(link[2])]
                    continue
                if value is None:
                    continue
                if isinstance(value, str):
                    fixed = SHIMS.get(name, {}).get(value)
                    if fixed:
                        shims_applied.append(f"node {nid} {ctype}.{name}: {value!r} -> {fixed!r}")
                        value = fixed
                inputs[name] = value
            else:
                if link_id is None:
                    continue
                link = links.get(int(link_id))
                if link is None or str(link[1]) not in nodes:
                    shims_applied.append(f"node {nid} {ctype}.{name}: drop dangling link")
                    continue
                inputs[name] = [str(link[1]), int(link[2])]
        required = (spec.get("input") or {}).get("required") or {}
        missing = []
        for rname, ispec in required.items():
            if rname in inputs or any(k.startswith(rname + ".") for k in inputs):
                continue
            wt = widget_type(ispec)
            default = (ispec[1] or {}).get("default") if isinstance(ispec, (list, tuple)) and len(ispec) > 1 else None
            if wt is not None and default is not None:
                inputs[rname] = default
                shims_applied.append(f"node {nid} {ctype}.{rname}: missing widget value, use default {default!r}")
            else:
                missing.append(rname)
        if missing and nid not in consumers:
            shims_applied.append(f"drop isolated node {nid} {ctype} (missing required: {missing})")
            continue
        if missing:
            shims_applied.append(f"node {nid} {ctype}: missing required {missing} (has consumers, will fail validation)")
        graph[nid] = {"class_type": ctype, "inputs": inputs}
    return graph


def main(argv=None):
    ap = argparse.ArgumentParser(description="原样跑 ComfyUI 官方工作流")
    ap.add_argument("--workflow", default=r"F:\comfy\Comfyui-WF-2026.8.8\ComfyUI\user\default\workflows\MMH3\video_minimax_h3_t2v.json")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args(argv)
    wf = json.loads(Path(args.workflow).read_text(encoding="utf-8"))
    shims = []
    graph = convert(wf, shims)
    for s in shims:
        print("[shim]", s)
    if args.dry:
        print(json.dumps(graph, ensure_ascii=False, indent=2))
        return 0
    r = post_json(f"{BASE}/prompt", {"prompt": graph, "client_id": "neolab-official"})
    if r.get("error"):
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 1
    pid = r["prompt_id"]
    print("queued", pid, flush=True)
    deadline = time.time() + 5400
    e = None
    while time.time() < deadline:
        time.sleep(5)
        h = get_json(f"{BASE}/history/{pid}")
        e = h.get(pid)
        if e and e["status"]["status_str"] in ("success", "error"):
            break
    print("status:", e["status"]["status_str"] if e else "timeout", flush=True)
    if not e or e["status"]["status_str"] != "success":
        print(json.dumps(e, ensure_ascii=False, indent=2)[:4000])
        return 2
    rec = None
    for prop in e["outputs"].values():
        for item in (prop.get("images") or prop.get("gifs") or prop.get("video") or []):
            if isinstance(item, dict) and item.get("filename"):
                rec = item
                break
        if rec:
            break
    if rec is None:
        print(json.dumps(e["outputs"], ensure_ascii=False, indent=2)[:2000])
        return 2
    dest = Path(__file__).resolve().parents[2] / "reports" / "perf" / "comfyui_cmp"
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "cmp_official_as_saved.mp4"
    url = (f"{BASE}/view?filename={urllib.parse.quote(rec['filename'])}"
           f"&subfolder={urllib.parse.quote(rec.get('subfolder', ''))}&type={rec['type']}")
    urllib.request.urlretrieve(url, out)
    print("saved", out, out.stat().st_size, flush=True)
    print(json.dumps(rec.get("metadata", {}), ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    import urllib.parse
    raise SystemExit(main())