"""端到端链路验证。

用一个假的 WebSocket 服务端把整条协议链跑一遍，不依赖真实的小智后端、
也不需要声卡：握手 → listen → 上行 Opus → 下行 STT/TTS → MCP 工具调用 → 打断收尾。

服务端按脚本一步步往下推，客户端只用公开接口（不发任何私有字段）。

    python tests/e2e_mock_server.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xiaozhi_linux import log  # noqa: E402
from xiaozhi_linux.client import XiaozhiClient  # noqa: E402
from xiaozhi_linux.opus_codec import FRAME_SAMPLES, OpusCodec  # noqa: E402

log.setup("WARNING")


class MockServer:
    """按脚本推进的假服务端。"""

    def __init__(self, codec: OpusCodec) -> None:
        self.codec = codec
        self.received: list[dict] = []
        self.audio_frames = 0
        self.hello: dict | None = None
        self.mcp_replies: list[dict] = []

        # 各步骤的信号
        self.got_listen = asyncio.Event()
        self.got_audio = asyncio.Event()
        self.got_mcp_reply = asyncio.Event()
        self.mcp_requested = asyncio.Event()

    async def handler(self, ws) -> None:
        rng = np.random.default_rng(0)
        _ = rng  # 音频在 main() 里造，这里只处理控制消息

        async for message in ws:
            if isinstance(message, (bytes, bytearray)):
                self.audio_frames += 1
                if self.audio_frames >= 3:
                    self.got_audio.set()
                continue

            data = json.loads(message)
            self.received.append(data)
            mtype = data.get("type")

            if mtype == "hello":
                self.hello = data
                await ws.send(
                    json.dumps(
                        {
                            "type": "hello",
                            "session_id": "mock-session-1",
                            "transport": "websocket",
                            "audio_params": {
                                "format": "opus",
                                "sample_rate": 24000,
                                "channels": 1,
                                "frame_duration": 20,
                            },
                        }
                    )
                )

            elif mtype == "listen" and data.get("state") == "start":
                self.got_listen.set()
                # 客户端开始收音了，回一句 stt 表示「听懂了」
                await ws.send(json.dumps({"type": "stt", "text": "现在几点"}))

            elif mtype == "mcp":
                self.mcp_replies.append(data.get("payload") or {})
                self.got_mcp_reply.set()


class ClientEvents:
    def __init__(self) -> None:
        self.session_ready = asyncio.Event()
        self.speech: list[str] = []
        self.reply: list[str] = []
        self.tts_audio = 0
        self.tts_started = False
        self.tts_stopped = False
        self.mcp_payloads: list[dict] = []
        self.alerts: list[str] = []
        self.commands: list[str] = []
        self.closed: str | None = None
        self.got_speech = asyncio.Event()
        self.got_tts_stop = asyncio.Event()
        self.got_mcp = asyncio.Event()

    # 协议回调（都是同步的）
    def on_connected(self) -> None: ...
    def on_session_ready(self) -> None: self.session_ready.set()
    def on_speech_text(self, text: str) -> None:
        self.speech.append(text)
        self.got_speech.set()

    def on_reply_text(self, text: str) -> None: self.reply.append(text)
    def on_tts_start(self, sample_rate: int) -> None: self.tts_started = True
    def on_tts_audio(self, pcm: np.ndarray) -> None: self.tts_audio += pcm.shape[0]
    def on_tts_stop(self) -> None:
        self.tts_stopped = True
        self.got_tts_stop.set()

    def on_mcp(self, payload: dict) -> None:
        self.mcp_payloads.append(payload)
        self.got_mcp.set()

    def on_closed(self, reason: str) -> None: self.closed = reason
    def on_notify(self, url: str, subs) -> None: ...
    def on_alert(self, status: str, message: str) -> None: self.alerts.append(message)
    def on_system_command(self, command: str) -> None: self.commands.append(command)
    def on_goodbye(self, reason: str) -> None: ...


class Driver:
    """让服务端能主动往客户端推消息。"""

    def __init__(self) -> None:
        self._ws = None
        self._push: asyncio.Queue = asyncio.Queue()

    def attach(self, ws) -> None:
        self._ws = ws

    async def run(self) -> None:
        """把队列里要推的消息按顺序发出去。"""
        while True:
            item = await self._push.get()
            if item is None:
                return
            ws = self._ws
            if ws is None:
                continue
            kind, payload = item
            try:
                if kind == "json":
                    await ws.send(json.dumps(payload, ensure_ascii=False))
                else:
                    await ws.send(payload)
            except Exception:
                return

    def push_json(self, payload: dict) -> None:
        self._push.put_nowait(("json", payload))

    def push_binary(self, data: bytes) -> None:
        self._push.put_nowait(("bin", data))

    def stop(self) -> None:
        self._push.put_nowait(None)


async def main() -> int:
    server = MockServer(OpusCodec())
    events = ClientEvents()
    codec = OpusCodec()
    driver = Driver()
    failures: list[str] = []

    def check(name: str, ok: bool, extra: str = "") -> None:
        print(f"  {'✓' if ok else '✗'} {name}{(' — ' + extra) if extra else ''}")
        if not ok:
            failures.append(name)

    async def handler(ws) -> None:
        driver.attach(ws)
        await server.handler(ws)

    async with websockets.serve(handler, "127.0.0.1", 0) as ws_server:
        port = ws_server.sockets[0].getsockname()[1]
        pusher = asyncio.create_task(driver.run())

        client = XiaozhiClient(
            url=f"ws://127.0.0.1:{port}/",
            device_id="ac:c1:ee:00:11:22",
            client_id="mock-client",
            token="test-token",
            listener=events,
            codec=codec,
        )
        await client.connect()

        print("\n== 1. 握手 ==")
        await asyncio.wait_for(events.session_ready.wait(), 5)
        check("收到 hello", server.hello is not None)
        check("hello 声明 mcp", (server.hello or {}).get("features", {}).get("mcp") is True)
        params = (server.hello or {}).get("audio_params", {})
        check(
            "音频参数 16k/单声道/20ms",
            params.get("sample_rate") == 16000
            and params.get("channels") == 1
            and params.get("frame_duration") == 20,
            str(params),
        )
        check("hello 不带 aec", "aec" not in json.dumps(server.hello or {}))
        check("session_id 拿到了", client.session_id == "mock-session-1")
        check("下行采样率跟服务端走", client._tts_rate == 24000)

        print("\n== 2. 上行音频 ==")
        await client.start_listening("auto")
        try:
            await asyncio.wait_for(server.got_listen.wait(), 5)
        except asyncio.TimeoutError:
            pass
        listen = [m for m in server.received if m.get("type") == "listen"]
        check("发了 listen/start", bool(listen) and listen[0].get("state") == "start")
        check("listen 带 session_id", bool(listen) and listen[0].get("session_id") == "mock-session-1")
        check("mode 传对了", bool(listen) and listen[0].get("mode") == "auto")

        rng = np.random.default_rng(0)
        for _ in range(5):
            frame = (rng.standard_normal(FRAME_SAMPLES) * 3000).astype(np.int16)
            await client.send_audio(codec.encode(frame))
        try:
            await asyncio.wait_for(server.got_audio.wait(), 5)
            check("服务端收到上行 Opus 帧", server.audio_frames >= 3, f"共 {server.audio_frames} 帧")
        except asyncio.TimeoutError:
            check("服务端收到上行 Opus 帧", False, "超时")

        print("\n== 3. 下行 STT ==")
        try:
            await asyncio.wait_for(events.got_speech.wait(), 5)
            check("收到 stt 文本", events.speech == ["现在几点"], str(events.speech))
        except asyncio.TimeoutError:
            check("收到 stt 文本", False, "超时")

        print("\n== 4. 下行 TTS ==")
        driver.push_json({"type": "tts", "state": "start", "sample_rate": 24000})
        for _ in range(3):
            pcm = (rng.standard_normal(FRAME_SAMPLES) * 4000).astype(np.int16)
            driver.push_binary(codec.encode(pcm))
        driver.push_json({"type": "tts", "state": "sentence_start", "text": "现在是下午三点"})
        driver.push_json({"type": "tts", "state": "stop"})
        try:
            await asyncio.wait_for(events.got_tts_stop.wait(), 5)
            check("tts start 收到", events.tts_started)
            check("tts 音频解出来了", events.tts_audio > 0, f"{events.tts_audio} 样本")
            check("tts stop 收到", events.tts_stopped)
            check("sentence_start 文本", "现在是下午三点" in events.reply, str(events.reply))
        except asyncio.TimeoutError:
            check("TTS 全流程", False, "超时")

        print("\n== 5. MCP 工具调用 ==")
        driver.push_json(
            {
                "type": "mcp",
                "payload": {
                    "jsonrpc": "2.0",
                    "id": 42,
                    "method": "tools/list",
                    "params": {},
                },
            }
        )
        try:
            await asyncio.wait_for(events.got_mcp.wait(), 5)
            check("收到 mcp 请求", bool(events.mcp_payloads))
            check("mcp 方法正确", events.mcp_payloads[0].get("method") == "tools/list")
        except asyncio.TimeoutError:
            check("收到 mcp 请求", False, "超时")

        await client.send_mcp(
            {
                "jsonrpc": "2.0",
                "id": 42,
                "result": {"tools": [{"name": "self.system.now"}]},
            }
        )
        try:
            await asyncio.wait_for(server.got_mcp_reply.wait(), 5)
            reply = server.mcp_replies[-1]
            check("mcp 回复上去了", reply.get("id") == 42)
            check("mcp 回复带 result", "result" in reply)
        except asyncio.TimeoutError:
            check("mcp 回复上去了", False, "超时")

        print("\n== 6. 其他消息 ==")
        driver.push_json({"type": "llm", "text": "🕒"})
        driver.push_json({"type": "alert", "status": "warn", "message": "测试告警"})
        driver.push_json({"type": "system", "command": "reboot"})
        driver.push_json(
            {
                "type": "notify",
                "audio_url": "https://example.com/a.ogg",
                "subtitles": [{"start_ms": 0, "text": "该吃药了"}],
            }
        )
        await asyncio.sleep(0.6)
        check("llm 文本收到", "🕒" in events.reply, str(events.reply))
        check("alert 收到", "测试告警" in events.alerts, str(events.alerts))
        check("system 命令收到", "reboot" in events.commands, str(events.commands))

        print("\n== 7. 打断 / 收尾 ==")
        await client.abort("wake_word_detected")
        await asyncio.sleep(0.3)
        aborts = [m for m in server.received if m.get("type") == "abort"]
        check("abort 发出去了", bool(aborts))
        check("abort 带 reason", bool(aborts) and aborts[0].get("reason") == "wake_word_detected")

        await client.stop_listening()
        await asyncio.sleep(0.3)
        stops = [m for m in server.received if m.get("type") == "listen" and m.get("state") == "stop"]
        check("listen/stop 发出去了", bool(stops))

        await client.close()
        await asyncio.sleep(0.2)
        check("关闭后 is_ready 为假", not client.is_ready)

        driver.stop()
        pusher.cancel()
        try:
            await pusher
        except (asyncio.CancelledError, Exception):
            pass

    codec.close()
    server.codec.close()

    print("\n" + "=" * 50)
    if failures:
        print(f"✗ {len(failures)} 项失败: {', '.join(failures)}")
        return 1
    print("✓ 端到端链路全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
