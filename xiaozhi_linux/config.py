"""设备身份与连接配置（对应 Android 版的 ``Prefs.kt``）。

小智后端把「一台设备」认成一组固定的 Device-Id / Client-Id，换一个就是新设备，
要到 xiaozhi.me 上绑定一次。所以这两个值一旦生成就必须落盘，绝不能再变，
否则每次启动都会被当成新设备、重新要验证码。

配置文件默认在 ``~/.config/xiaozhi/config.json``，可以用环境变量
``XIAOZHI_CONFIG`` 改；模型目录用 ``XIAOZHI_MODELS`` 改。
"""

from __future__ import annotations

import json
import os
import secrets
import threading
import uuid
from pathlib import Path
from typing import Any

from . import log

_LOG = log.get("prefs")

DEFAULT_WS = "wss://api.tenclass.net/xiaozhi/v1/"
DEFAULT_TOKEN = "test-token"

# 识图默认走自建的 OpenAI 兼容网关；没有就退回官方下发的 vision/explain
DEFAULT_VISION_BASE = ""
DEFAULT_VISION_KEY = ""
DEFAULT_VISION_MODEL = "gpt-4o-mini"


def _default_config_path() -> Path:
    env = os.environ.get("XIAOZHI_CONFIG")
    if env:
        return Path(env).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config")
    return Path(base) / "xiaozhi" / "config.json"


def _default_models_dir() -> Path:
    env = os.environ.get("XIAOZHI_MODELS")
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parent.parent / "models"


def new_device_id() -> str:
    """设备标识，格式与固件里的 MAC 一致（``ac:c1:ee:xx:xx:xx``）。"""
    tail = ":".join(f"{b:02x}" for b in secrets.token_bytes(3))
    return f"ac:c1:ee:{tail}"


class Prefs:
    """线程安全的配置读写。所有值都落盘，改了立刻生效。"""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else _default_config_path()
        self.models_dir = _default_models_dir()
        self._lock = threading.RLock()
        self._data: dict[str, Any] = {}
        self._load()

    # ------------------------------------------------------------------ 读写

    def _load(self) -> None:
        with self._lock:
            try:
                if self.path.exists():
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        self._data = raw
            except Exception as exc:  # 配置坏了不能把启动搞崩
                _LOG.warning("配置读不出来，用默认值: %s", exc)
                self._data = {}

    def _save(self) -> None:
        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(self.path.suffix + ".tmp")
                tmp.write_text(
                    json.dumps(self._data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                tmp.replace(self.path)
                # 里面有 token，权限收紧
                try:
                    self.path.chmod(0o600)
                except OSError:
                    pass
            except Exception as exc:
                _LOG.warning("配置写不进去: %s", exc)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            if self._data.get(key) == value:
                return
            self._data[key] = value
            self._save()

    def _str(self, key: str, default: str) -> str:
        v = self.get(key)
        return v if isinstance(v, str) and v.strip() else default

    def _bool(self, key: str, default: bool) -> bool:
        v = self.get(key)
        return v if isinstance(v, bool) else default

    def _int(self, key: str, default: int) -> int:
        v = self.get(key)
        if isinstance(v, bool):
            return default
        return int(v) if isinstance(v, (int, float)) else default

    # ------------------------------------------------------------------ 身份

    @property
    def device_id(self) -> str:
        """设备标识。首次调用生成并落盘，之后永远不变。"""
        with self._lock:
            dev = self._data.get("device_id")
            if not isinstance(dev, str) or not dev.strip():
                dev = new_device_id()
                self._data["device_id"] = dev
                self._save()
                _LOG.info("生成新的 Device-Id: %s", dev)
            return dev

    @property
    def client_id(self) -> str:
        with self._lock:
            cid = self._data.get("client_id")
            if not isinstance(cid, str) or not cid.strip():
                cid = str(uuid.uuid4())
                self._data["client_id"] = cid
                self._save()
            return cid

    def reset_identity(self) -> None:
        """清掉设备身份。下次启动会被当成新设备，要重新绑定。"""
        with self._lock:
            for k in ("device_id", "client_id", "activated"):
                self._data.pop(k, None)
            self._save()

    # ------------------------------------------------------------------ 连接

    @property
    def ws_url(self) -> str:
        return self._str("ws_url", DEFAULT_WS)

    @ws_url.setter
    def ws_url(self, value: str) -> None:
        self.set("ws_url", value.strip())

    @property
    def token(self) -> str:
        return self._str("token", DEFAULT_TOKEN)

    @token.setter
    def token(self, value: str) -> None:
        self.set("token", value.strip())

    @property
    def activated(self) -> bool:
        """已经绑定过就不必每次启动都跑 OTA。"""
        return self._bool("activated", False)

    @activated.setter
    def activated(self, value: bool) -> None:
        self.set("activated", bool(value))

    # ------------------------------------------------------------------ 行为

    @property
    def music_server(self) -> str:
        """音乐服务器地址（MeowMusicServer），留空就是没配。"""
        return self._str("music_server_url", "").rstrip("/")

    @music_server.setter
    def music_server(self, value: str) -> None:
        self.set("music_server_url", value.strip().rstrip("/"))

    @property
    def music_user_id(self) -> str:
        """音乐服务器的用户 ID（自建歌单要它做 X-User-ID 头）。可留空。"""
        return self._str("music_user_id", "")

    @music_user_id.setter
    def music_user_id(self, value: str) -> None:
        self.set("music_user_id", value.strip())

    @property
    def music_artist_limit(self) -> int:
        """「我想听 XX 的歌单」按歌手搜多少首排队。"""
        return max(1, min(self._int("music_artist_limit", 10), 50))

    @music_artist_limit.setter
    def music_artist_limit(self, value: int) -> None:
        self.set("music_artist_limit", max(1, min(int(value), 50)))

    @property
    def wake(self) -> bool:
        """待命时是否一直听唤醒词。默认开，代价是常驻麦克风。"""
        return self._bool("wake_enabled", True)

    @wake.setter
    def wake(self, value: bool) -> None:
        self.set("wake_enabled", bool(value))

    @property
    def greet(self) -> bool:
        """唤醒后先垫一句本地应答音，再去听。"""
        return self._bool("greet_on_wake", True)

    @greet.setter
    def greet(self, value: bool) -> None:
        self.set("greet_on_wake", bool(value))

    @property
    def continuous(self) -> bool:
        """说完接着听：一轮回答结束后直接回到收音，不用再喊唤醒词。"""
        return self._bool("continuous_chat", True)

    @continuous.setter
    def continuous(self, value: bool) -> None:
        self.set("continuous_chat", bool(value))

    @property
    def listen_timeout(self) -> float:
        """一轮说完之后等用户开口的秒数，超了就收回待命。

        10 秒对真人太紧：听完一段回答、想一下、再开口，很容易就超了，
        体验就是「聊两句它就不理我了」。默认给 30 秒。
        """
        v = self.get("listen_timeout_s")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return 30.0
        return max(5.0, min(float(v), 180.0))

    @listen_timeout.setter
    def listen_timeout(self, value: float) -> None:
        self.set("listen_timeout_s", max(5.0, min(float(value), 180.0)))

    @property
    def barge_in(self) -> bool:
        """播报中能不能打断。"""
        return self._bool("barge_in", True)

    @barge_in.setter
    def barge_in(self, value: bool) -> None:
        self.set("barge_in", bool(value))

    @property
    def barge_any(self) -> bool:
        """一开口就打断（True），还是必须喊唤醒词（False）。"""
        return self._bool("barge_any_speech", True)

    @barge_any.setter
    def barge_any(self, value: bool) -> None:
        self.set("barge_any_speech", bool(value))

    @property
    def barge_level(self) -> int:
        """打断灵敏度：0 灵敏 / 1 标准 / 2 迟钝。"""
        return self._int("barge_level", 1)

    @barge_level.setter
    def barge_level(self, value: int) -> None:
        self.set("barge_level", int(value))

    @property
    def wake_word(self) -> str:
        from .wake_words import DEFAULT

        return self._str("wake_word", DEFAULT)

    @wake_word.setter
    def wake_word(self, value: str) -> None:
        self.set("wake_word", value.strip())

    @property
    def call_mode(self) -> bool:
        """通话模式：接通之后麦克风一直开着，像打电话。"""
        return self._bool("call_mode", False)

    @call_mode.setter
    def call_mode(self, value: bool) -> None:
        self.set("call_mode", bool(value))

    # ------------------------------------------------------------------ 识图

    @property
    def vision_url(self) -> str:
        """云端在 mcp initialize 里下发的识图服务。"""
        return self._str("vision_url", "")

    @vision_url.setter
    def vision_url(self, value: str) -> None:
        self.set("vision_url", value.strip())

    @property
    def vision_token(self) -> str:
        return self._str("vision_token", "")

    @vision_token.setter
    def vision_token(self, value: str) -> None:
        self.set("vision_token", value.strip())

    @property
    def vision_base_url(self) -> str:
        """OpenAI 兼容地址，写到 /v1 为止，后面自己拼 /chat/completions。"""
        return self._str("vision_base_url", DEFAULT_VISION_BASE)

    @vision_base_url.setter
    def vision_base_url(self, value: str) -> None:
        self.set("vision_base_url", value.strip())

    @property
    def vision_api_key(self) -> str:
        return self._str("vision_api_key", DEFAULT_VISION_KEY)

    @vision_api_key.setter
    def vision_api_key(self, value: str) -> None:
        self.set("vision_api_key", value.strip())

    @property
    def vision_model(self) -> str:
        return self._str("vision_model", DEFAULT_VISION_MODEL)

    @vision_model.setter
    def vision_model(self, value: str) -> None:
        self.set("vision_model", value.strip())

    # ------------------------------------------------------------------ 杂项

    @property
    def express_ebusiness_id(self) -> str:
        """快递鸟账号。两个都填了才启用 self.express.query。"""
        return self._str("express_ebusiness_id", "")

    @express_ebusiness_id.setter
    def express_ebusiness_id(self, value: str) -> None:
        self.set("express_ebusiness_id", value.strip())

    @property
    def express_app_key(self) -> str:
        return self._str("express_app_key", "")

    @express_app_key.setter
    def express_app_key(self, value: str) -> None:
        self.set("express_app_key", value.strip())

    @property
    def audio_backend(self) -> str:
        """音频后端：auto / pulse / alsa / null。"""
        return self._str("audio_backend", "auto")

    @audio_backend.setter
    def audio_backend(self, value: str) -> None:
        self.set("audio_backend", value.strip())

    @property
    def input_device(self) -> str:
        """指定输入设备名（PulseAudio source 或 ALSA hw 名），留空用默认。"""
        return self._str("input_device", "")

    @input_device.setter
    def input_device(self, value: str) -> None:
        self.set("input_device", value.strip())

    @property
    def output_device(self) -> str:
        return self._str("output_device", "")

    @output_device.setter
    def output_device(self, value: str) -> None:
        self.set("output_device", value.strip())

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)
