"""小智的 WebSocket 协议（对应 Android 版的 ``XiaozhiClient.kt``）。

一条连接上跑完「听 → 想 → 说」：上行是原始 Opus 帧，下行也是，
中间夹着 JSON 控制消息（hello / listen / stt / tts / llm / mcp）。
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Union

import numpy as np
import websockets

from . import log
from .opus_codec import FRAME_MS, INPUT_RATE, OpusCodec

_LOG = log.get("ws")


@dataclass
class Notify:
    """云端主动推的一条语音提醒。"""

    url: str
    subtitles: list[tuple[int, str]] = field(default_factory=list)


class Listener:
    """协议回调。全部是同步方法，跑在事件循环里，别在里面做耗时的事。"""

    def on_connected(self) -> None: ...
    def on_session_ready(self) -> None: ...
    def on_speech_text(self, text: str) -> None: ...
    def on_reply_text(self, text: str) -> None: ...
    def on_tts_start(self, sample_rate: int) -> None: ...
    def on_tts_audio(self, pcm: np.ndarray) -> None: ...
    def on_tts_stop(self) -> None: ...
    def on_mcp(self, payload: dict[str, Any]) -> None: ...
    def on_closed(self, reason: str) -> None: ...
    def on_notify(self, url: str, subtitles: list[tuple[int, str]]) -> None: ...
    def on_alert(self, status: str, message: str) -> None: ...
    def on_system_command(self, command: str) -> None: ...
    def on_goodbye(self, reason: str) -> None: ...


class XiaozhiClient:
    def __init__(
        self,
        url: str,
        device_id: str,
        client_id: str,
        token: str,
        listener: Listener,
        codec: OpusCodec | None = None,
    ) -> None:
        self.url = url
        self.device_id = device_id
        self.client_id = client_id
        self.token = token
        self.listener = listener
        self.codec = codec or OpusCodec()

        self._ws: Any = None
        self._session_id = ""
        self._is_ready = False
        self._tts_rate = 24_000
        self._tts_started = False
        self._audio_frames = 0
        self._decode_errors = 0
        self._task: asyncio.Task | None = None
        self._closed = False

    # ------------------------------------------------------------------ 状态

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    @property
    def session_id(self) -> str:
        return self._session_id

    # ------------------------------------------------------------------ 连接

    async def connect(self) -> None:
        """建立连接并起一个收包任务。返回即表示已经发起，不等握手完成。"""
        headers = {
            "Protocol-Version": "1",
            "Device-Id": self.device_id,
            "Client-Id": self.client_id,
            "Authorization": f"Bearer {self.token}",
        }
        self._ws = await websockets.connect(
            self.url,
            additional_headers=headers,
            ping_interval=8,
            ping_timeout=20,
            max_size=None,  # 音频帧不小，别用默认的 1MB 上限卡自己
            open_timeout=10,
        )
        self._closed = False
        self._task = asyncio.create_task(self._recv_loop(), name="xz-recv")
        self.listener.on_connected()
        await self._send_hello()

    async def _send_hello(self) -> None:
        hello = {
            "type": "hello",
            "version": 1,
            "transport": "websocket",
            # 只报 mcp。以前这里还带 aec:true，2026-12 起服务端见到它就
            # 直接把连接关掉（不回 hello、ping 也不回），表现为「连不上」。
            "features": {"mcp": True},
            "audio_params": {
                "format": "opus",
                "sample_rate": INPUT_RATE,
                "channels": 1,
                "frame_duration": FRAME_MS,
            },
        }
        await self._send_json(hello)

    async def _recv_loop(self) -> None:
        try:
            async for message in self._ws:
                if isinstance(message, (bytes, bytearray)):
                    self._handle_binary(bytes(message))
                else:
                    self._handle_text(message)
        except websockets.ConnectionClosed as exc:
            reason = exc.reason or f"code={exc.code}"
            self._finish(reason)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _LOG.warning("ws 收包出错: %s %s", type(exc).__name__, exc)
            self._finish(f"{type(exc).__name__}: {exc}")
        else:
            self._finish("连接已关闭")

    def _finish(self, reason: str) -> None:
        if self._closed:
            return
        self._closed = True
        self._is_ready = False
        _LOG.info("ws closed: %s frames=%d", reason, self._audio_frames)
        self.listener.on_closed(reason)

    # ------------------------------------------------------------------ 收包

    def _handle_binary(self, packet: bytes) -> None:
        if len(packet) < 2:
            return
        # 有些后端只发 sentence_start 就直接推音频，不补 tts/start，这里兜一次
        if not self._tts_started:
            self._tts_started = True
            _LOG.info("tts 音频第一帧先到了，rate=%d", self._tts_rate)
            self.listener.on_tts_start(self._tts_rate)
        self._audio_frames += 1
        try:
            self.listener.on_tts_audio(self.codec.decode(packet, self._tts_rate))
        except Exception as exc:
            # 单帧解码失败不该打断整段播放，丢掉即可
            if self._decode_errors < 3:
                _LOG.warning("opus 解码失败: %s", exc)
            self._decode_errors += 1

    def _handle_text(self, text: str) -> None:
        try:
            data = json.loads(text)
        except Exception:
            _LOG.warning("坏 json: %s", text[:80])
            return
        if not isinstance(data, dict):
            return

        mtype = str(data.get("type") or "")
        state = str(data.get("state") or "")
        _LOG.info("ws< %s%s %s", mtype, f"/{state}" if state else "", text[:200])

        if mtype == "hello":
            self._session_id = str(data.get("session_id") or "")
            params = data.get("audio_params") or {}
            rate = params.get("sample_rate")
            if isinstance(rate, (int, float)) and int(rate) > 0:
                self._tts_rate = int(rate)
            self._is_ready = True
            self.listener.on_session_ready()

        elif mtype == "stt":
            said = str(data.get("text") or "").strip()
            if said:
                self.listener.on_speech_text(said)

        elif mtype == "llm":
            # 官方固件在这里换表情。text 一般就是一个 emoji，直接垫在回复气泡最前面
            said = str(data.get("text") or "").strip()
            if said:
                self.listener.on_reply_text(said)

        elif mtype == "mcp":
            payload = data.get("payload")
            if isinstance(payload, dict):
                self.listener.on_mcp(payload)

        elif mtype == "notify":
            url = str(data.get("audio_url") or "").strip()
            if not url:
                _LOG.warning("notify 缺少 audio_url")
                return
            subs: list[tuple[int, str]] = []
            for item in data.get("subtitles") or []:
                if not isinstance(item, dict):
                    continue
                line = str(item.get("text") or "").strip()
                if line:
                    start = item.get("start_ms", 0)
                    subs.append((int(start) if isinstance(start, (int, float)) else 0, line))
            self.listener.on_notify(url, subs)

        elif mtype == "alert":
            self.listener.on_alert(str(data.get("status") or ""), str(data.get("message") or ""))

        elif mtype == "system":
            self.listener.on_system_command(str(data.get("command") or ""))

        elif mtype == "goodbye":
            self._tts_started = False
            self.listener.on_goodbye(str(data.get("reason") or ""))

        elif mtype == "tts":
            if state == "start":
                rate = data.get("sample_rate")
                if isinstance(rate, (int, float)) and int(rate) > 0:
                    self._tts_rate = int(rate)
                self.listener.on_tts_start(self._tts_rate)
            elif state == "sentence_start":
                line = str(data.get("text") or "").strip()
                # "%xxx" 是服务端给工具调用占的位，不是要念的话
                if line and not line.startswith("%"):
                    self.listener.on_reply_text(line)
            elif state == "stop":
                self._tts_started = False
                _LOG.info(
                    "tts 结束 frames=%d 解码失败=%d", self._audio_frames, self._decode_errors
                )
                self._audio_frames = 0
                self._decode_errors = 0
                self.listener.on_tts_stop()

    # ------------------------------------------------------------------ 发包

    async def _send_json(self, payload: dict[str, Any]) -> None:
        text = json.dumps(payload, ensure_ascii=False)
        _LOG.info("ws> %s", text[:160])
        ws = self._ws
        if ws is None:
            return
        try:
            await ws.send(text)
        except Exception as exc:
            _LOG.warning("ws 发送失败: %s", exc)

    def _envelope(self, mtype: str, **fields: Any) -> dict[str, Any]:
        body: dict[str, Any] = {"session_id": self._session_id, "type": mtype}
        body.update(fields)
        return body

    async def start_listening(self, mode: str = "manual") -> None:
        if not self._is_ready:
            return
        await self._send_json(self._envelope("listen", state="start", mode=mode))

    async def stop_listening(self) -> None:
        if not self._is_ready:
            return
        await self._send_json(self._envelope("listen", state="stop"))

    async def abort(self, reason: str = "wake_word_detected") -> None:
        if not self._is_ready:
            return
        await self._send_json(self._envelope("abort", reason=reason))

    async def send_audio(self, frame: bytes) -> None:
        ws = self._ws
        if ws is None or not frame:
            return
        try:
            await ws.send(frame)
        except Exception as exc:
            _LOG.warning("上行音频发送失败: %s", exc)

    async def send_mcp(self, payload: dict[str, Any]) -> None:
        """设备侧 MCP 的回复，走同一条连接。"""
        if not self._is_ready:
            return
        await self._send_json(self._envelope("mcp", payload=payload))

    # ------------------------------------------------------------------ 关闭

    async def close(self) -> None:
        _LOG.info("client 主动关闭")
        self._is_ready = False
        self._closed = True
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        ws, self._ws = self._ws, None
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass


# 回调既可以是同步方法，也可以是协程；统一包一层
# 用 Union 而非 `|`：模块级赋值在运行时求值，`from __future__ import annotations`
# 救不了它，而 `X | Y` 要 Python 3.10+（3.9 会 TypeError）。
AsyncOrSync = Callable[..., Union[Awaitable[Any], Any]]
