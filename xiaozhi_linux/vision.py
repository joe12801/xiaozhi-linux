"""把图片丢给识图服务，拿回一段文字（对应 Android 版的 ``VisionClient.kt``）。

两条路：
1. 自己的 OpenAI 兼容接口（多模态 ``image_url`` + base64），配了就优先走这条；
2. 官方在 mcp initialize 里下发的 ``capabilities.vision``，做兜底。
"""

from __future__ import annotations

import base64
import io
import json
from typing import Any

import requests

from . import log
from .config import Prefs

_LOG = log.get("vision")

MAX_SIDE = 1024


def shrink(jpeg: bytes, max_side: int = MAX_SIDE) -> bytes:
    """拍出来是 1080x1920 一百多 KB，直接 base64 会到两百多 KB。

    缩到长边 1024、质量 82，识图够用，传得也快。
    """
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(jpeg))
        long_side = max(img.width, img.height)
        if long_side > max_side:
            s = max_side / long_side
            img = img.resize(
                (max(1, int(img.width * s)), max(1, int(img.height * s))),
                Image.LANCZOS,
            )
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=82)
        return buf.getvalue()
    except Exception as exc:
        _LOG.warning("缩图失败，原图直传: %s", exc)
        return jpeg


def _pick_content(body: str) -> str:
    """``choices[0].message.content``，个别实现会回数组，两种都认。"""
    try:
        data = json.loads(body)
    except Exception:
        return ""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict):
                out.append(str(part.get("text") or ""))
        return "".join(out).strip()
    return ""


def _unwrap(body: str) -> str:
    """官方服务端回的是 ``{"success":true,"text":"..."}``，外面这层壳去掉。"""
    if not body.startswith("{"):
        return body
    try:
        data = json.loads(body)
    except Exception:
        return body
    text = data.get("text")
    return text.strip() if isinstance(text, str) and text.strip() else body


class VisionClient:
    def __init__(self, prefs: Prefs) -> None:
        self.prefs = prefs
        self._http = requests.Session()

    def explain(self, jpeg: bytes, question: str) -> str | None:
        """先走自建网关，不行再退回官方下发的那条。"""
        base = self.prefs.vision_base_url
        if base:
            got = self.explain_openai(
                base, self.prefs.vision_api_key, self.prefs.vision_model, jpeg, question
            )
            if got:
                return got
            _LOG.warning("自建识图接口没出结果，退回官方 vision")

        url = self.prefs.vision_url
        if url:
            return self.explain_official(
                url,
                self.prefs.vision_token,
                self.prefs.device_id,
                self.prefs.client_id,
                jpeg,
                question,
            )

        _LOG.warning("没有可用的识图服务：自建网关和官方 vision 都没配")
        return None

    def explain_openai(
        self, base_url: str, api_key: str, model: str, jpeg: bytes, question: str
    ) -> str | None:
        """OpenAI 兼容的 ``/chat/completions``，图片按 data URL 塞进 user 消息。"""
        url = base_url.rstrip("/") + "/chat/completions"
        b64 = base64.b64encode(shrink(jpeg)).decode("ascii")
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
            "max_tokens": 400,
            "temperature": 0.2,
        }
        try:
            resp = self._http.post(
                url,
                json=body,
                headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
                timeout=(10, 60),
            )
        except Exception as exc:
            _LOG.warning("自建识图请求失败: %s", exc)
            return None

        text = resp.text.strip()
        if not resp.ok:
            _LOG.warning("自建识图 http %d: %s", resp.status_code, text[:160])
            return None
        answer = _pick_content(text)
        if not answer:
            _LOG.warning("自建识图回的是空的: %s", text[:160])
            return None
        _LOG.info("自建识图 ok %d 字 (%s)", len(answer), model)
        return answer

    def explain_official(
        self,
        url: str,
        token: str,
        device_id: str,
        client_id: str,
        jpeg: bytes,
        question: str,
    ) -> str | None:
        """官方那条是 esp32_camera.cc 那套 multipart：question + file(camera.jpg)。"""
        headers = {"Device-Id": device_id, "Client-Id": client_id}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            resp = self._http.post(
                url,
                data={"question": question},
                files={"file": ("camera.jpg", jpeg, "image/jpeg")},
                headers=headers,
                timeout=(10, 60),
            )
        except Exception as exc:
            _LOG.warning("官方识图请求失败: %s", exc)
            return None

        text = resp.text.strip()
        if not resp.ok:
            _LOG.warning("官方识图 http %d: %s", resp.status_code, text[:120])
            return None
        answer = _unwrap(text)
        _LOG.info("官方识图 ok %d 字", len(answer))
        return answer

    def close(self) -> None:
        try:
            self._http.close()
        except Exception:
            pass
