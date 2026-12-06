"""OTA：小智后端的「报到」接口（对应 Android 版的 ``OtaClient.kt``）。

回包有两种形态：
 - 带 ``activation.code``：设备还没绑定，要用户去 xiaozhi.me 输入这 6 位数字；
 - 不带：已授权，直接给 websocket 地址和 token。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import requests

from . import log
from .config import Prefs

_LOG = log.get("ota")

OTA_URL = "https://api.tenclass.net/xiaozhi/ota/"


@dataclass(frozen=True)
class NeedActivation:
    code: str


@dataclass(frozen=True)
class Ready:
    url: str
    token: str


@dataclass(frozen=True)
class Failed:
    message: str


# 用 Union 而非 `|`：模块级赋值在运行时求值，`from __future__ import annotations`
# 救不了它，而 `X | Y` 要 Python 3.10+（3.9 会 TypeError）。
Result = Union[NeedActivation, Ready, Failed]


class OtaClient:
    def __init__(self, prefs: Prefs, url: str = OTA_URL) -> None:
        self.prefs = prefs
        self.url = url
        self._http = requests.Session()
        self._http.headers.update({"User-Agent": "bread-compact-wifi/xiaozhi-2.0.0"})

    def fetch(self) -> Result:
        dev = self.prefs.device_id
        if not dev:
            return Failed("设备号是空的，检查一下配置")

        payload = {
            "version": 2,
            "language": "zh-CN",
            "mac_address": dev,
            "uuid": self.prefs.client_id,
            "application": {
                "name": "xiaozhi",
                "version": "2.0.0",
                "elf_sha256": "0" * 64,
            },
            "board": {
                "type": "bread-compact-wifi",
                "name": "xiaozhi",
                "ip": "0.0.0.0",
                "mac": dev,
            },
        }

        try:
            resp = self._http.post(
                self.url,
                json=payload,
                headers={
                    "Device-Id": dev,
                    "Client-Id": self.prefs.client_id,
                    "Activation-Version": "1",
                    "Accept-Language": "zh-CN",
                },
                timeout=(10, 15),
            )
        except Exception as exc:
            return Failed(f"{type(exc).__name__}: {exc}")

        text = resp.text or ""
        if not resp.ok:
            return Failed(f"OTA {resp.status_code}: {text[:120]}")

        try:
            data = resp.json()
        except Exception:
            return Failed(f"OTA 回的不是 JSON: {text[:120]}")

        ws = data.get("websocket") or {}
        url = (ws.get("url") or "").strip() or self.prefs.ws_url
        token = (ws.get("token") or "").strip() or "test-token"

        activation = data.get("activation") or {}
        code = (activation.get("code") or "").strip()
        if code:
            _LOG.info("需要绑定: dev=%s cli=%s code=%s", dev, self.prefs.client_id, code)
            return NeedActivation(code)

        self.prefs.ws_url = url
        self.prefs.token = token
        self.prefs.activated = True
        return Ready(url, token)

    def close(self) -> None:
        try:
            self._http.close()
        except Exception:
            pass
