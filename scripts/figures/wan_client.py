"""Wan2.7 image-generation client for the qwen-tp (Aliyun token-plan) gateway.

Endpoint (synchronous, DashScope native style):
    POST {host}/api/v1/services/aigc/multimodal-generation/generation
    body: {model, input:{messages:[{role,content:[{text}]}]},
           parameters:{n, size, watermark}}
    -> output.choices[0].message.content[0].image  (temporary PNG URL)

API key resolution order:
    1. env QWEN_TP_API_KEY
    2. ~/.dsh/.credentials.yaml  (ref `QWEN_TP_API_KEY:`)
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

HOST = os.environ.get("QWEN_TP_HOST", "https://token-plan.cn-beijing.maas.aliyuncs.com")
GEN_URL = f"{HOST}/api/v1/services/aigc/multimodal-generation/generation"


def load_key() -> str:
    key = os.environ.get("QWEN_TP_API_KEY", "")
    if key:
        return key
    cred = Path.home() / ".dsh" / ".credentials.yaml"
    if cred.exists():
        m = re.search(r"QWEN_TP_API_KEY:\s*(\S+)", cred.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    raise RuntimeError("QWEN_TP_API_KEY not found (env or ~/.dsh/.credentials.yaml)")


def generate(
    prompt: str,
    out_path: str | Path,
    *,
    model: str = "wan2.7-image",
    size: str = "2K",
    n: int = 1,
    watermark: bool = False,
    extra_params: dict | None = None,
    max_retry: int = 3,
    timeout: int = 300,
) -> Path:
    """Generate one image and save as PNG. Returns the saved path.

    extra_params: e.g. {"thinking_mode": True} (wan2.7-image-pro). If the gateway
    rejects them, automatically falls back to the minimal parameter set.
    """
    headers = {"Authorization": f"Bearer {load_key()}", "Content-Type": "application/json"}
    params: dict = {"n": n, "size": size, "watermark": watermark}
    if extra_params:
        params.update(extra_params)
    body = {
        "model": model,
        "input": {"messages": [{"role": "user", "content": [{"text": prompt}]}]},
        "parameters": params,
    }
    last_err = ""
    for attempt in range(1, max_retry + 1):
        try:
            r = requests.post(GEN_URL, headers=headers, json=body, timeout=timeout)
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                # 4xx parameter errors rarely fix themselves; 429/5xx worth retrying
                if r.status_code not in (408, 429) and r.status_code < 500:
                    print(f"  [attempt {attempt}] {last_err}", file=sys.stderr)
                    if attempt >= max_retry:
                        break
                    time.sleep(2 * attempt)
                    continue
                print(f"  [attempt {attempt}] {last_err} -> retrying", file=sys.stderr)
                time.sleep(5 * attempt)
                continue
            d = r.json()
            if "code" in d and "output" not in d:
                code = str(d.get("code", ""))
                if len(body["parameters"]) > 3:  # drop extra params (e.g. thinking_mode), retry cleanly
                    body["parameters"] = {"n": n, "size": size, "watermark": watermark}
                    last_err = f"API error {code}: {d.get('message', '')[:200]} -> dropped extra params"
                    print(f"  [attempt {attempt}] {last_err}", file=sys.stderr)
                    continue
                last_err = f"API error {code}: {d.get('message', '')[:300]}"
                print(f"  [attempt {attempt}] {last_err}", file=sys.stderr)
                time.sleep(3 * attempt)
                continue
            content = d["output"]["choices"][0]["message"]["content"]
            img = next((c["image"] for c in content if "image" in c), None)
            if not img:
                raise KeyError(f"no image url in {json.dumps(d)[:300]}")
            if img.startswith("data:"):
                data = base64.b64decode(img.split(",", 1)[1])
            else:
                ir = requests.get(img, timeout=180)
                ir.raise_for_status()
                data = ir.content
            out = Path(out_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            out.with_suffix(".prompt.txt").write_text(prompt, encoding="utf-8")
            return out
        except Exception as exc:  # noqa: BLE001
            last_err = repr(exc)
            print(f"  [attempt {attempt}] {last_err}", file=sys.stderr)
            time.sleep(3 * attempt)
    raise RuntimeError(f"generation failed after {max_retry} attempts: {last_err}")


def chat_vision(question: str, image_paths: str | Path | list, *, model: str = "qwen3.7-plus", max_tokens: int = 500) -> str:
    """Ask a vision-capable chat model about one or more local images."""
    base = HOST + "/compatible-mode/v1"
    headers = {"Authorization": f"Bearer {load_key()}", "Content-Type": "application/json"}
    if not isinstance(image_paths, list):
        image_paths = [image_paths]
    content = []
    for p in image_paths:
        b64 = base64.b64encode(Path(p).read_bytes()).decode()
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    content.append({"type": "text", "text": question})
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens}
    r = requests.post(f"{base}/chat/completions", headers=headers, json=body, timeout=240)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


if __name__ == "__main__":
    # python wan_client.py "prompt text" out.png [model] [size]
    args = sys.argv[1:]
    p = args[0]
    o = args[1] if len(args) > 1 else "out.png"
    m = args[2] if len(args) > 2 else "wan2.7-image"
    s = args[3] if len(args) > 3 else "2K"
    t0 = time.time()
    path = generate(p, o, model=m, size=s)
    print(f"OK {path}  ({time.time() - t0:.1f}s, {path.stat().st_size} bytes)")
