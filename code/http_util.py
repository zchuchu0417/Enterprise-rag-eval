"""
http_util.py —— 极简 HTTP JSON 客户端，只用标准库。

为什么不直接依赖 requests：
  少一个第三方依赖，环境迁移成本更低；这里的场景（POST JSON、读 JSON）
  urllib 足够，而且行为可控。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

RETRY_STATUS = (429, 500, 502, 503, 504)


def request_json(
    method: str,
    url: str,
    payload: dict | None = None,
    headers: dict | None = None,
    timeout: int = 60,
    retries: int = 1,
) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)

    last_error = ""
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            if exc.code in RETRY_STATUS and attempt < retries - 1:
                wait = 2 ** attempt
                print(f"  [http] {exc.code}，{wait}s 后重试（{attempt + 1}/{retries}）")
                time.sleep(wait)
                last_error = f"{exc.code} {body[:200]}"
                continue
            raise RuntimeError(f"HTTP {exc.code} {url}\n{body[:800]}") from None
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < retries - 1:
                wait = 2 ** attempt
                print(f"  [http] 网络异常，{wait}s 后重试（{attempt + 1}/{retries}）")
                time.sleep(wait)
                last_error = str(exc)
                continue
            raise RuntimeError(f"网络错误 {url}\n{exc}") from None

    raise RuntimeError(f"重试耗尽 {url}\n{last_error}")


def post_raw(url: str, body: bytes, content_type: str, timeout: int = 60) -> dict:
    """发送任意 content-type 的原始 body（用于 ES 的 ndjson bulk）。"""
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code} {url}\n{detail[:800]}") from None
