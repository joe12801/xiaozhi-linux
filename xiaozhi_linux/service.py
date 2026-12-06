"""常驻服务：连接、状态机、录音上行 / 播放下行（对应 Android 版的 ``AssistantService.kt``）。

一条 asyncio 事件循环跑完「听 → 想 → 说」：
- 协议回调在收包任务里，跑在事件循环上；
- 录音 / 唤醒词 / 打断监听是阻塞的设备 IO，各起一个线程，靠
  ``loop.call_soon_threadsafe`` 把结果丢回事件循环。

状态机：

    BOOTING ──OTA──► NEED_BIND ──绑定──► BOOTING ──握手──► READY
      READY ──唤醒词/点麦──► LISTENING ──服务端断句──► THINKING
      THINKING ──tts start──► SPEAKING ──tts stop──► READY
      任意 ──说了再见──► ASLEEP（麦克风全交还，点一下才醒）
"""

from __future__ import annotations

import asyncio
import enum
import time
from collections import deque
from typing import Any, Callable

import numpy as np

from . import log
from .audio_backends import pick_backend
from .barge import PREROLL_FRAMES, BargeDetector, Judge, Sensitivity, dbfs
from .client import Listener, XiaozhiClient
from .config import Prefs
from .farewell import is_farewell
from .greeter import Greeter
from .kws import KwsDetector
from .mcp import McpServer
from .music import MusicClient, MusicPlayer
from .opus_codec import FRAME_SAMPLES, OpusCodec
from .ota import Failed, NeedActivation, OtaClient, Ready
from .player import Player
from .recorder import Recorder

_LOG = log.get("svc")


class State(enum.Enum):
    BOOTING = "启动中"
    NEED_BIND = "待绑定"
    READY = "待命"
    LISTENING = "在听"
    THINKING = "在想"
    SPEAKING = "在说"
    ERROR = "出错"
    ASLEEP = "已退出"


# 一场连续对话的静默上限：最后一句之后晾这么久就回待命
SESSION_IDLE_S = 90.0
# 一次等用户开口的时间，超过就当人走了（可用 config 的 listen_timeout_s 改）
LISTEN_TIMEOUT_S = 30.0
# 一次打断之后先压这么久，别让同一句的尾音连着顶好几次
BARGE_COOLDOWN_S = 1.0
# TTS 说完之后按住判定器这么久：喇叭余响 + 房间混响
TTS_TAIL_MUTE_MS = 700
# 刚开麦这一小段不判：录音设备启动可能有爆音
LISTEN_ARM_MUTE_MS = 250
# 说了再见之后，等云端把告别语念完的上限；超时也照样退出
FAREWELL_GRACE_S = 8.0
# 打断时抢下的预录，超过这个时间就是上一轮遗留的，扔掉
PREROLL_TTL_S = 3.0
# 应答音最长 1.73s，播不完也不能把开麦一直卡住
GREET_TIMEOUT_S = 3.0


class AssistantService(Listener):
    def __init__(self, prefs: Prefs, on_event: Callable[[str, str], None] | None = None) -> None:
        self.prefs = prefs
        self.on_event = on_event or (lambda kind, text: None)

        self.backend = pick_backend(
            prefs.audio_backend, prefs.input_device, prefs.output_device
        )
        self.codec = OpusCodec()
        # 每个组件各用一份独立后端。它们都要 open/close 同一个通道，共用时会互相
        # 掐断：close_output() 只丢引用不关进程，而 drain_output() 会关掉当时
        # _out_proc 的 stdin —— A 的 drain 关掉 B 刚开的 pacat，表现为
        # 「pacat 写入失败: Broken pipe」（唤醒了但小智不说话）；输入侧同理，
        # 表现为 parec 反复退出、喊唤醒词没反应。
        self.recorder = Recorder(self._new_backend())
        self.player = Player(self._new_backend())
        self.greeter = Greeter(self._new_backend(), prefs.models_dir / "greet")
        self.ota = OtaClient(prefs)
        self.music = MusicPlayer(
            self._new_backend(), MusicClient(prefs.music_server, prefs.music_user_id)
        )
        self.music.set_on_change(self._on_music_change)
        self.mcp = McpServer(
            prefs, self._send_mcp, self._leave_ui, self.music, self._music_starting
        )

        self.state = State.BOOTING
        self.detail = "正在启动"
        self.client: XiaozhiClient | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._listening = False
        self._auto_turn = False
        self._session_until = 0.0
        self._farewelling = False
        self._notifying = False
        self._polling = False
        self._swapping = False
        self._retry_round = 0
        self._connected_at = 0.0

        self._kws: KwsDetector | None = None
        # 播报中打断用的那一路关键词检测。待命唤醒和打断监听都是 KwsDetector，
        # 但生命周期完全不同：混在一个字段里，收打断时就会把待命那一路一起收掉，
        # 或者反过来——打断那一路没被收掉、占着位置，待命唤醒永远起不来。
        self._barge_kws: KwsDetector | None = None
        self._vad: BargeDetector | None = None
        self._judge: Judge | None = None
        self._call_ring: deque[np.ndarray] = deque(maxlen=PREROLL_FRAMES)
        self._call_frames = 0
        self._last_barge_at = 0.0
        self._pending_preroll: np.ndarray | None = None
        self._preroll_at = 0.0
        # 音乐在放的时候云端还会补一句「好的，正在播放…」，这句不出声，
        # 免得设备自己的确认语把刚开的音乐掐掉。
        self._tts_muted = False

        self._record_task: asyncio.Task | None = None
        self._timers: dict[str, asyncio.TimerHandle] = {}
        self._stopped = False
        self._boot_retry_at = 0.0
        # 通话模式的常驻采集线程
        self._call_thread = None
        self._call_running = False

    # ------------------------------------------------------------------ 事件

    def _emit(self, kind: str, text: str) -> None:
        try:
            self.on_event(kind, text)
        except Exception as exc:
            _LOG.warning("事件回调出错: %s", exc)

    def _set_state(self, next_state: State, text: str) -> None:
        if self.state is not next_state:
            _LOG.info("状态 %s -> %s (%s)", self.state.name, next_state.name, text)
        self.state = next_state
        self.detail = text
        self._cancel_timer("watchdog")
        if next_state is State.LISTENING:
            # 连续对话会一轮接一轮地等，等太久没意义；超时没开口就退回去。
            # 通话模式是「一直挂着」，人不说话是正常的，不能一沉默就挂断。
            if not self.in_call:
                self._timer("watchdog", self._listen_timeout(), self._watchdog)
        elif next_state is State.THINKING:
            self._timer("watchdog", 12.0, self._watchdog)
        self._emit("state", text)

    def _listen_timeout(self) -> float:
        """等用户开口的秒数。配置里写了就用配置，否则用默认。"""
        try:
            v = float(self.prefs.listen_timeout)
        except Exception:
            return LISTEN_TIMEOUT_S
        return v if v > 0 else LISTEN_TIMEOUT_S

    def _timer(self, name: str, delay: float, fn: Callable[[], None]) -> None:
        self._cancel_timer(name)
        loop = self._loop
        if loop is None or self._stopped:
            return
        self._timers[name] = loop.call_later(delay, fn)

    def _cancel_timer(self, name: str) -> None:
        handle = self._timers.pop(name, None)
        if handle is not None:
            handle.cancel()

    def _call_soon(self, fn: Callable[..., Any], *args: Any) -> None:
        """从别的线程把活丢回事件循环。"""
        loop = self._loop
        if loop is None or self._stopped:
            return
        try:
            loop.call_soon_threadsafe(fn, *args)
        except RuntimeError:
            pass

    # ------------------------------------------------------------------ 启动

    async def run(self) -> None:
        """起服务，一直跑到被取消。"""
        self._loop = asyncio.get_running_loop()
        self._stopped = False
        try:
            try:
                await self._boot()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # 启动阶段炸了不该让整个进程静默退出：记一笔，交给下面的守望循环重试
                _LOG.warning("启动阶段出错: %s", exc)
                self._set_state(State.ERROR, f"启动出错: {exc}")

            # _boot 只负责把链路搭起来（还可能要等绑定），真正的生命周期在这儿守着：
            # 握手完成后的收包循环、唤醒词、重连定时器全靠事件循环继续转。
            # 以前这里 _boot 一返回就直奔 finally 的 shutdown()，连接刚握上手就被
            # 自己关掉（收包任务被静默 cancel），表现成「握手完就哑、进程还活着」。
            while not self._stopped:
                await asyncio.sleep(0.5)
                # 启动失败、又没有任何重连或绑定轮询在跑：隔一阵从头再来一次
                if (
                    self.state is State.ERROR
                    and not self._polling
                    and "reconnect" not in self._timers
                    and time.monotonic() >= self._boot_retry_at
                ):
                    _LOG.info("启动阶段失败，10 秒后重试")
                    self._boot_retry_at = time.monotonic() + 10.0
                    try:
                        await self._boot()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        _LOG.warning("重试启动出错: %s", exc)
        finally:
            await self.shutdown()

    async def _boot(self) -> None:
        self._set_state(State.BOOTING, "正在连接")
        result = await asyncio.to_thread(self.ota.fetch)
        _LOG.info("OTA: %s", type(result).__name__)

        if isinstance(result, Ready):
            await self._connect()
        elif isinstance(result, NeedActivation):
            await self._await_binding(result.code)
        elif isinstance(result, Failed):
            # OTA 不通就先拿缓存的身份试一把
            if self.prefs.activated:
                await self._connect()
            else:
                self._set_state(State.ERROR, result.message)

    async def _await_binding(self, code: str) -> None:
        """未绑定：把验证码显示出来，同时每 4 秒问一次后端，绑好了就自动往下走。"""
        self._set_state(State.NEED_BIND, code)
        self._emit("bind", code)
        self._polling = True
        for _ in range(75):
            if not self._polling or self._stopped:
                return
            await asyncio.sleep(4.0)
            again = await asyncio.to_thread(self.ota.fetch)
            if isinstance(again, Ready):
                self._polling = False
                await self._connect()
                return
            if isinstance(again, NeedActivation):
                self._set_state(State.NEED_BIND, again.code)
                self._emit("bind", again.code)
        self._polling = False

    async def _connect(self) -> None:
        self._set_state(State.BOOTING, "正在握手")
        old, self.client = self.client, None
        if old is not None:
            self._swapping = True
            try:
                await old.close()
            finally:
                self._swapping = False

        client = XiaozhiClient(
            url=self.prefs.ws_url,
            device_id=self.prefs.device_id,
            client_id=self.prefs.client_id,
            token=self.prefs.token,
            listener=self,
            codec=self.codec,
        )
        self.client = client
        try:
            await client.connect()
        except Exception as exc:
            _LOG.warning("连接失败: %s", exc)
            self.client = None
            self._set_state(State.ERROR, f"连接失败: {exc}")
            self._schedule_reconnect()

    def _schedule_reconnect(self) -> None:
        if not self.prefs.activated or self._polling or self._stopped:
            return
        delay = min(3.0 * (2 ** min(self._retry_round, 3)), 24.0)
        self._retry_round += 1
        _LOG.info("%s 秒后重连 (#%d)", delay, self._retry_round)
        self._timer("reconnect", delay, lambda: self._call_soon(self._reconnect_now))

    def _reconnect_now(self) -> None:
        asyncio.create_task(self._connect())

    # ------------------------------------------------------------------ 对外

    @property
    def in_call(self) -> bool:
        return self._call_running

    @property
    def asleep(self) -> bool:
        return self.state is State.ASLEEP

    def bind_code(self) -> str:
        return self.detail if self.state is State.NEED_BIND else ""

    async def start_talking(self, mode: str = "manual") -> bool:
        """开一轮收音。"""
        if self.state is State.ASLEEP:
            await self.wake_up()
        # 要听用户说话了：音乐先让出喇叭，队列留着，这轮说完再接着放
        self._pause_music("要听用户说话")
        # 正在想/正在说的时候再按麦克风，等于打断这一轮，直接开新的
        if self.state in (State.THINKING, State.SPEAKING):
            await self.interrupt()
        if self.state is not State.READY:
            return False

        self._cancel_timer("wake")
        self._stop_wake()
        self._stop_barge_watch()
        # 用户直接点麦克风，别让应答音还在那儿念
        self.greeter.stop()

        # 手动起头的一轮也会开启一场对话；已经在对话里就沿用原来的截止时间
        if self._session_until == 0.0:
            self._session_until = time.monotonic() + SESSION_IDLE_S

        self._auto_turn = mode == "auto"
        client = self.client
        if client is None:
            return False

        # 通话模式下设备已经在常驻线程手里，这里只是把管道打开，不重开麦克风
        opened = self.recorder.start_as_pipe() if self.in_call else self.recorder.start()
        if not opened:
            self._set_state(State.ERROR, "麦克风打不开")
            return False

        # 打断时抢下的那 400 ms 先发出去，用户第一个字不会被切掉。
        # 只在 3 秒内有效，否则就是上一轮遗留的，扔掉。
        if self._pending_preroll is not None:
            pcm, self._pending_preroll = self._pending_preroll, None
            if time.monotonic() - self._preroll_at < PREROLL_TTL_S:
                self.recorder.prepend(pcm, "(barge)")

        # 刚开麦这一小段不参与打断判定
        if self._judge is not None:
            self._judge.disarm(LISTEN_ARM_MUTE_MS)

        self._listening = True
        self._set_state(State.LISTENING, "通话中" if self.in_call else "在听")
        await client.start_listening(mode)

        self._record_task = asyncio.create_task(self._upload_loop(), name="xz-upload")
        return True

    async def _upload_loop(self) -> None:
        """把麦克风的帧编成 Opus 送上去。"""
        frame = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        try:
            while self._listening:
                n = await asyncio.to_thread(self.recorder.read_frame, frame)
                if n <= 0:
                    continue
                pcm = frame if n == frame.shape[0] else frame[:n].copy()
                try:
                    packet = self.codec.encode(pcm)
                except Exception as exc:
                    _LOG.warning("编码失败: %s", exc)
                    continue
                client = self.client
                if client is None:
                    break
                await client.send_audio(packet)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _LOG.warning("上行循环出错: %s", exc)

    async def stop_talking(self) -> None:
        if not self._listening:
            return
        self._listening = False
        self._auto_turn = False
        task, self._record_task = self._record_task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self.recorder.stop()
        client = self.client
        if client is not None:
            await client.stop_listening()
        # 云端可能已经抢先开说了（tts/start 走的是另一条线程），别把状态按回去
        if self.state is State.LISTENING:
            self._set_state(State.THINKING, "在想")

    async def interrupt(self) -> None:
        """说一半被叫停：掐掉当前这轮。"""
        if self.state is State.ASLEEP:
            return
        # 通话中按麦克风就是挂断，别只停一轮
        if self.in_call:
            await self.end_call("挂断")
            return
        self._listening = False
        self._auto_turn = False
        self._session_until = 0.0
        self._pending_preroll = None
        self._stop_barge_watch()
        self.greeter.stop()
        await self._cancel_upload()
        self.recorder.stop()
        self.player.stop()
        client = self.client
        if client is not None:
            await client.abort()
        self._set_state(State.READY, self._ready_text())
        self._schedule_wake(0.4)

    async def _cancel_upload(self) -> None:
        task, self._record_task = self._record_task, None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    async def enter_rest(self, reason: str) -> None:
        """说「再见 / 退出」之后到底退到哪一步：麦克风一路都不留。

        Android 版踩过的坑：只停一轮的话，通话模式里设备是常驻的，
        不回待命就永远开着；普通模式回了待命又会立刻把唤醒词那一路支起来。
        所以这里连唤醒词一起收掉，状态落到 ASLEEP，等用户点一下再叫醒。
        """
        _LOG.info("退出（%s），麦克风全部交还", reason)
        self._farewelling = False
        for name in ("farewell", "wake", "watchdog", "reconnect"):
            self._cancel_timer(name)
        self._listening = False
        self._auto_turn = False
        self._session_until = 0.0
        self._pending_preroll = None
        self._tts_muted = False
        self._stop_barge_watch()
        self.greeter.stop()
        # 说了再见就是不想再听它出声了，音乐也一起收掉
        self._stop_music("用户说了再见")
        if self.in_call:
            await self.end_call("退出")
        self._cancel_timer("wake")
        self._stop_wake()
        await self._cancel_upload()
        self.recorder.stop()
        self.player.stop()
        client = self.client
        if client is not None:
            await client.abort()
        self._set_state(State.ASLEEP, "已退出，按回车再叫我")

    async def wake_up(self) -> None:
        """用户按回车 / 点麦克风：从「已退出」里醒过来，重新支起唤醒词。"""
        if self.state is not State.ASLEEP:
            return
        _LOG.info("叫醒，回到待命")
        self._set_state(State.READY, self._ready_text())
        self._schedule_wake(0.0)

    def _ready_text(self) -> str:
        if self.in_call:
            return "通话中"
        if self.prefs.wake:
            from .wake_words import split_words

            return "说「" + "」或「".join(split_words(self.prefs.wake_word)) + "」叫我"
        return "待命"

    # ------------------------------------------------------------- 通话模式

    async def start_call(self) -> bool:
        """接通：开一路常驻麦克风，之后「听 / 想 / 说」都在这一路音频上切。

        和普通模式的区别就是不关设备：播报时不下线，只是不上行；
        说完立刻回到听，没有「关麦再开麦」那段聋的窗口，
        打断也不用每轮重新摸底噪，所以灵得多。
        """
        if self.state is State.ASLEEP:
            await self.wake_up()
        if self.in_call:
            return True
        if self.state is not State.READY:
            return False

        self._cancel_timer("wake")
        self._stop_wake()
        self._stop_barge_watch()
        self.greeter.stop()

        if not self.backend.open_input():
            _LOG.warning("通话：麦克风打不开，退回普通模式")
            self._schedule_wake(0.3)
            return False

        self._call_running = True
        self._call_wanted = True
        # 一整场通话只用一个判定器，底噪从头学到尾
        self._judge = Judge(Sensitivity.of(self.prefs.barge_level))
        self._call_ring.clear()
        self._call_frames = 0
        self._last_barge_at = 0.0
        self._session_until = float("inf")
        _LOG.info("通话：接通，麦克风常驻")
        self._call_thread = asyncio.create_task(self._call_loop(), name="xz-call")

        if not await self.start_talking("auto"):
            await self.end_call("起不来")
            return False
        return True

    async def _call_loop(self) -> None:
        """通话模式每一帧：先决定要不要上行，再顺手判一下有没有人开口。"""
        frame = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        try:
            while self._call_running:
                chunk = await asyncio.to_thread(self.backend.read_frame, FRAME_SAMPLES)
                if chunk is None:
                    break
                self._on_call_frame(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            _LOG.warning("通话采集出错: %s", exc)

    def _on_call_frame(self, pcm: np.ndarray) -> None:
        if self._listening:
            self.recorder.feed_frame(pcm)

        judge = self._judge
        if judge is None:
            return
        self._call_ring.append(pcm)
        db = dbfs(pcm)
        self._call_frames += 1
        if self._call_frames % 50 == 0 and db > -60:
            _LOG.info("通话电平 db=%.1f state=%s %s", db, self.state.name, judge.describe())
        if not judge.feed(db):
            return
        # 只有「它在说」或「它在想」的时候才需要掐
        if self.state not in (State.SPEAKING, State.THINKING):
            return
        now = time.monotonic()
        if now - self._last_barge_at < BARGE_COOLDOWN_S:
            return
        self._last_barge_at = now

        pre = np.concatenate(list(self._call_ring)) if self._call_ring else pcm
        self._call_ring.clear()
        # 掐完先压一段，别让同一句的尾音马上又顶一次
        judge.arm()
        self._call_soon(lambda p=pre: asyncio.create_task(self._on_barge_speech(p)))

    async def end_call(self, reason: str = "挂断") -> None:
        if not self._call_running:
            self._call_wanted = False
            return
        _LOG.info("通话：结束（%s）", reason)
        self._call_running = False
        self._call_wanted = False
        self._judge = None
        self._call_ring.clear()
        was_listening, self._listening = self._listening, False
        self._auto_turn = False
        self._session_until = 0.0
        self._pending_preroll = None
        await self._cancel_upload()
        self.recorder.stop()
        self.player.stop()

        task, self._call_thread = self._call_thread, None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self.backend.close_input()

        client = self.client
        if client is not None:
            if was_listening:
                await client.stop_listening()
            else:
                await client.abort()
        self._set_state(State.READY, self._ready_text())
        self._schedule_wake(0.4)

    # ---------------------------------------------------------------- 唤醒词

    def _new_backend(self):
        """新建一份独立的音频后端。

        需要独占采集/播放通道的组件（Recorder / Player / Greeter /
        MusicPlayer / 两路 KwsDetector）各拿一份，**不要**共用 ``self.backend``。

        输入侧：KwsDetector 线程退出时会在 ``finally`` 里 ``close_input()``，而
        ``stop()`` 的 ``join(timeout=0.9)`` 在线程仍阻塞于 ``read`` 时会超时返回、
        旧线程继续活着，于是旧线程的 ``finally`` 关掉新线程刚开的 parec。

        输出侧：``close_output()`` 只把引用置 None（不关进程），而
        ``drain_output()`` 会关掉当时 ``_out_proc`` 的 stdin。Greeter 的应答音
        (16000Hz) 和 Player 的 TTS(24000Hz) rate 不同会互相 close_output，
        于是 Greeter 的 drain 关掉 Player 的 pacat，报 Broken pipe。

        组件间的互斥（唤醒时暂停音乐等）由 service 层控制，不靠共用 backend。
        """
        return pick_backend(
            self.prefs.audio_backend, self.prefs.input_device, self.prefs.output_device
        )

    def _schedule_wake(self, delay: float = 0.4) -> None:
        if not self.prefs.wake:
            return
        # 已经退出了就别再自己开麦，用户会以为「说了再见它还在听」
        if self.state is State.ASLEEP:
            return
        self._timer("wake", delay, self._start_wake)

    def _start_wake(self) -> None:
        if not self.prefs.wake or self._notifying:
            return
        if self.state is not State.READY:
            return
        if self._kws is not None:
            return
        if self.client is None or not self.client.is_ready:
            return
        # 打断那一路还挂着（KwsDetector 命中后自己会收，这里只是防它没退干净）：
        # 麦克风只有一块，先把它收掉，不然新的检测器抢不到设备。
        if self._barge_kws is not None:
            _LOG.info("待命唤醒要开麦，先收掉打断监听")
            self._stop_barge_watch()
        d = KwsDetector(
            self._new_backend(),
            self.prefs.models_dir / "kws",
            self.prefs.wake_word,
            lambda kw: self._call_soon(lambda: asyncio.create_task(self._on_wake_word(kw))),
        )
        if d.start():
            self._kws = d
            _LOG.info("kws 开始听唤醒词")
        else:
            _LOG.warning("kws 起不来")

    def _stop_wake(self) -> None:
        d, self._kws = self._kws, None
        if d is not None:
            d.stop()

    async def _on_wake_word(self, keyword: str) -> None:
        _LOG.info("唤醒词命中: %s", keyword)
        self._kws = None
        # 音乐和对话抢同一块声卡：用户喊我了，音乐先暂停，说完再接着放
        self._pause_music("唤醒词")
        if self.state is not State.READY:
            return
        await self._wake_listen()

    async def _wake_listen(self) -> None:
        if self.state is not State.READY:
            return
        # 应答音播完才开麦：先垫一句本地短话填掉云端 TTS 的空白，
        # 同时免得把应答音自己录进去送回云端。关掉应答音就直接开麦。
        if self.prefs.greet and self.greeter.available:
            self._emit("state", "在应答")
            done = asyncio.Event()
            loop = self._loop
            self.greeter.play(lambda: loop and loop.call_soon_threadsafe(done.set))
            try:
                await asyncio.wait_for(done.wait(), timeout=GREET_TIMEOUT_S)
            except asyncio.TimeoutError:
                _LOG.warning("应答音超时，直接开麦")
                self.greeter.stop()
            if self.state is not State.READY:
                return
        if self.prefs.call_mode:
            await self.start_call()
        else:
            await self.start_talking("auto")

    def reload_wake(self) -> None:
        """换了唤醒词：把旧检测器收掉，用新词重新开一路。"""
        self._cancel_timer("wake")
        self._stop_wake()
        if not self.prefs.wake or self.state is not State.READY:
            return
        self._schedule_wake(0.2)

    # ------------------------------------------------------------------ 音乐

    def _music_starting(self) -> None:
        """音乐要开播了：把当前这句 TTS 和应答音收掉，别两边抢声卡。"""
        self.greeter.stop()
        try:
            self.player.stop()
        except Exception as exc:
            _LOG.warning("收掉 TTS 出错: %s", exc)
        # 音乐在放的时候不需要「播报中打断」那一路：状态马上要回待命，
        # 留着它只会白占麦克风，还会让待命唤醒抢不到设备。
        self._stop_barge_watch()
        _LOG.info("音乐开播，已让出 TTS")

    def _pause_music(self, why: str) -> None:
        """用户要说话了：音乐先让出喇叭，队列留着，这轮说完再接着放。"""
        if not self.music.is_playing:
            return
        _LOG.info("音乐先暂停（%s）", why)
        self.music.pause()

    def _resume_music(self, why: str) -> None:
        """这轮说完了：把暂停的音乐接回去，并且不要再自动开麦。"""
        if not self.music.is_paused:
            return
        _LOG.info("音乐接着放（%s）", why)
        self.music.resume()
        # 音乐在放的时候不能接着听：麦克风会把喇叭里的歌录回去，
        # 云端听到一堆歌词又要回话，回话又抢声卡，转成死循环。
        self._session_until = 0.0
        self._schedule_wake(0.6)

    def _stop_music(self, why: str) -> None:
        if not self.music.is_active:
            return
        _LOG.info("停掉音乐（%s）", why)
        self.music.stop()

    def _on_music_change(self, text: str) -> None:
        """播放线程的状态变化，回到事件循环再发，避免跨线程动状态机。"""
        loop = self._loop
        if loop is None:
            return
        loop.call_soon_threadsafe(lambda: self._emit("music", text))

    # --------------------------------------------------------- 播报中打断

    def _start_barge_watch(self) -> None:
        # 通话模式下麦克风一直在跑，判定在 _on_call_frame 里做，不用另开一路
        if self.in_call:
            return
        if not self.prefs.barge_in or not self.prefs.wake:
            return
        if self._vad is not None or self._barge_kws is not None:
            return

        if self.prefs.barge_any:
            d = BargeDetector(
                self.backend,
                on_speech=lambda pcm: self._call_soon(
                    lambda p=pcm: asyncio.create_task(self._on_barge_speech(p))
                ),
                sens=Sensitivity.of(self.prefs.barge_level),
            )
            if d.start():
                self._vad = d
                _LOG.info("打断监听已开（人声）")
                return
            _LOG.warning("人声打断起不来，退回关键词打断")

        k = KwsDetector(
            self._new_backend(),
            self.prefs.models_dir / "kws",
            self.prefs.wake_word,
            lambda kw: self._call_soon(lambda: asyncio.create_task(self._on_barge_word(kw))),
        )
        if k.start():
            self._barge_kws = k
            _LOG.info("打断监听已开（唤醒词）")
        else:
            _LOG.warning("打断监听起不来")

    def _stop_barge_watch(self) -> None:
        """两路都要收：人声判定器和关键词检测器。

        以前这里只收 ``_vad``。关键词那一路留在 ``_kws`` 上没被收掉，
        ``_start_wake()`` 看到 ``_kws is not None`` 就直接 return，
        待命唤醒再也起不来——表现就是「音乐放着，喊它没反应」。
        """
        d, self._vad = self._vad, None
        if d is not None:
            d.stop()
            _LOG.info("打断监听已关（人声）")
        k, self._barge_kws = self._barge_kws, None
        if k is not None:
            k.stop()
            _LOG.info("打断监听已关（唤醒词）")

    async def _on_barge_word(self, keyword: str) -> None:
        _LOG.info("播报中喊了唤醒词: %s state=%s", keyword, self.state.name)
        self._barge_kws = None
        # 竞态兜底：检测器起来之后状态可能已经回到待命（比如音乐开播把这一路顶掉了）。
        # 这时候它不是「打断」而是一次正常唤醒，走打断逻辑会被静默丢掉——
        # 用户听到的就是「我喊了它没反应」。
        if self.state not in (State.SPEAKING, State.THINKING):
            _LOG.info("不在播报中，按正常唤醒处理")
            await self._on_wake_word(keyword)
            return
        await self._barge_in()

    async def _on_barge_speech(self, pcm: np.ndarray) -> None:
        """播报中听到人声：把预录的那几百毫秒留下，立刻掐掉当前这轮。"""
        # 通话模式的判定器是常驻的，别在这里置空，挂了电话才回收
        if not self.in_call:
            self._vad = None
        if self.state not in (State.SPEAKING, State.THINKING):
            _LOG.info("人声打断命中但已不在播报，忽略")
            return
        _LOG.info("人声打断命中: %d 样本 state=%s", pcm.shape[0], self.state.name)
        self._pending_preroll = pcm
        self._preroll_at = time.monotonic()
        await self._barge_in()

    async def _barge_in(self) -> None:
        """说一半被叫停：掐掉当前这轮，立刻开新的一轮。"""
        if self.state not in (State.SPEAKING, State.THINKING):
            self._pending_preroll = None
            return
        call = self.in_call
        _LOG.info(
            "用户打断 (preroll=%d 样本 call=%s)",
            self._pending_preroll.shape[0] if self._pending_preroll is not None else 0,
            call,
        )
        self._listening = False
        self._auto_turn = False
        await self._cancel_upload()
        self.recorder.stop()
        self.player.stop()
        client = self.client
        if client is not None:
            await client.abort()
        self._set_state(State.READY, self._ready_text())
        # 通话模式设备没关，开新轮几乎是即时的，不用等那 150 ms
        self._session_until = float("inf") if call else time.monotonic() + SESSION_IDLE_S
        self._timer(
            "barge-restart",
            0.06 if call else 0.15,
            lambda: asyncio.create_task(self._barge_restart(call)),
        )

    async def _barge_restart(self, call: bool) -> None:
        if self.state is not State.READY:
            return
        if not await self.start_talking("auto"):
            if self.in_call:
                await self.end_call("接不上")
            else:
                self._schedule_wake(0.3)

    # ------------------------------------------------------------ 协议回调

    def on_connected(self) -> None:
        self._set_state(State.BOOTING, "已连上，握手")

    def on_session_ready(self) -> None:
        self._retry_round = 0
        self._connected_at = time.monotonic()
        # 用户已经退出：连上了也别自己醒回来，更不能偷偷开麦克风
        if self.state is State.ASLEEP:
            self._emit("state", "已退出，按回车再叫我")
            return
        self._set_state(State.READY, self._ready_text())
        self._schedule_wake(0.3)
        # 通话断了（网络抖了一下），重连上自己拨回去，别让用户再点一次
        if getattr(self, "_call_wanted", False) and not self.in_call:
            _LOG.info("通话：重连完成，自动接回通话")
            self._timer("recall", 0.3, lambda: asyncio.create_task(self.start_call()))

    def on_speech_text(self, text: str) -> None:
        # 已经退出：这多半是上一轮没收干净的 stt，给界面留个记录就行
        if self.state is State.ASLEEP:
            self._emit("speech", text)
            return
        # 真听到人说话了，会话往后延：连续对话是「说到你不想说为止」
        self._session_until = time.monotonic() + SESSION_IDLE_S
        # 「再见 / 退出」这种收尾语，别当场掐——让人听完整句告别，
        # 只记个意图，等这一轮 TTS 念完再交还麦克风。
        if not self._farewelling and is_farewell(text):
            self._farewelling = True
            _LOG.info("告别语「%s」→ 这轮说完就退出", text)
            self._timer("farewell", FAREWELL_GRACE_S, self._farewell_timeout)
        # 唤醒词带起来的一轮，服务端已经断句了，这边就不用一直往上传
        if self._auto_turn:
            self._auto_turn = False
            if self.state is State.LISTENING:
                asyncio.create_task(self.stop_talking())
        self._emit("speech", text)

    def _farewell_timeout(self) -> None:
        if self._farewelling:
            asyncio.create_task(self.enter_rest("告别语超时"))

    def on_reply_text(self, text: str) -> None:
        self._emit("reply", text)

    def on_tts_start(self, sample_rate: int) -> None:
        # 已经退出了：服务端可能还在推上一轮的 TTS，直接丢掉。
        # 不挡住的话这里会把打断监听（麦克风）重新支起来，
        # 就又变成「说了再见它还亮着」。
        if self.state is State.ASLEEP:
            _LOG.info("tts start 但已退出，丢掉")
            return
        # 音乐正在放：云端这句多半是「好的，正在播放《晴天》」这种确认语。
        # 声卡只有一块，让它出声就等于把刚开的音乐掐掉——用户听到的就是
        # 「歌刚响一声就被自己的回话打断」。所以这一整句静音丢掉，音乐继续。
        if self.music.is_playing:
            self._tts_muted = True
            _LOG.info("音乐在放，云端这句 TTS 静音丢掉（不让音乐让路）")
            return
        self._tts_muted = False
        # 云端已经开口了，上行就别再占着麦克风，让给打断监听
        if self._listening:
            self._listening = False
            self._auto_turn = False
            asyncio.create_task(self._cancel_upload())
            self.recorder.stop()
        self.player.start(sample_rate)
        self._set_state(State.SPEAKING, "在说")
        # 通话模式：判定器一直在跑，只是现在开始「武装」，前 250 ms 先不判
        if self._judge is not None:
            self._judge.arm()
        # 非通话模式才另开一路盯唤醒词/人声
        self._start_barge_watch()

    def on_tts_audio(self, pcm: np.ndarray) -> None:
        if self.state is State.ASLEEP:
            return
        # 音乐抢到声卡之后才到的音频帧：一律丢掉，别让它把音乐顶掉
        if self._tts_muted or self.music.is_playing:
            return
        self.player.write(pcm)

    def on_tts_stop(self) -> None:
        if self.state is State.ASLEEP:
            _LOG.info("tts stop 但已退出，忽略")
            return
        if self._tts_muted:
            # 这一整句都没出声，状态机也没进「在说」，别把它当成一轮对话的收尾
            self._tts_muted = False
            _LOG.info("静音的那句 TTS 结束，音乐继续")
            self._stop_barge_watch()
            if self.state in (State.SPEAKING, State.THINKING):
                self._set_state(State.READY, self._ready_text())
            self._session_until = 0.0
            self._schedule_wake(0.6)
            return
        self._stop_barge_watch()
        # 这里必须是 finish() 不是 stop()：stop() 会把缓冲里还没播出去的
        # 200~400 ms 直接丢掉，听感就是「最后一句的最后一个字没了」。
        self.player.finish()
        # 喇叭余响和房间混响还在，判定器先按住一会儿
        if self._judge is not None:
            self._judge.disarm(TTS_TAIL_MUTE_MS)
        # 告别语念完了：这一轮不要接着听，直接把麦克风交还
        if self._farewelling:
            asyncio.create_task(self.enter_rest("说再见了"))
            return
        if self.state not in (State.SPEAKING, State.THINKING):
            return
        self._set_state(State.READY, self._ready_text())

        # 这轮说话之前音乐是暂停着的：说完了接回去，别让用户重新点一次歌
        if self.music.is_paused:
            self._resume_music("这轮说完了")
            return
        # 音乐正在放（工具刚点的歌）：不要接着开麦，麦克风会把歌录回去
        if self.music.is_playing:
            self._session_until = 0.0
            self._schedule_wake(0.6)
            return

        # 通话模式：设备没关过，直接接着听，不用等那 600 ms。
        # 但要留出一点余响时间，不然刚开麦就录到自己的尾音，云端会当成新问题再答一遍。
        if self.in_call:
            self._timer(
                "continue", 0.3, lambda: asyncio.create_task(self._continue_after_tts())
            )
            return
        # 连续对话：说完直接回到「听」，接话不用再喊唤醒词。
        # 会话有截止时间，晾着不说话就自己回待命，不会一直占着麦克风。
        in_session = time.monotonic() < self._session_until
        if self.prefs.continuous and in_session:
            self._timer(
                "continue", 0.6, lambda: asyncio.create_task(self._continue_after_tts())
            )
        else:
            self._session_until = 0.0
            self._schedule_wake(0.7)

    async def _continue_after_tts(self) -> None:
        if self.state is not State.READY:
            return
        # 音乐在放就别开麦：录回去的全是歌词，云端会当成新问题再答一遍
        if self.music.is_playing:
            return
        if not await self.start_talking("auto"):
            self._session_until = 0.0
            if self.in_call:
                await self.end_call("接不上")
            else:
                self._schedule_wake(0.4)

    def on_mcp(self, payload: dict[str, Any]) -> None:
        asyncio.create_task(self.mcp.handle(payload))

    async def _send_mcp(self, payload: dict[str, Any]) -> None:
        client = self.client
        if client is not None:
            await client.send_mcp(payload)

    def _leave_ui(self) -> None:
        """真的要跳到别的应用了，界面该让开。"""
        self._emit("leave", "")

    def on_notify(self, url: str, subtitles: list[tuple[int, str]]) -> None:
        """云端主动推的一条语音提醒，设备闲着的时候才会来。"""
        if self.state is not State.READY or self._notifying:
            _LOG.info("提醒跳过：state=%s notifying=%s", self.state.name, self._notifying)
            return
        # 音乐在放就别插一条提醒进来：两边抢同一块声卡，只会把歌掐掉
        if self.music.is_active:
            _LOG.info("提醒跳过：音乐正在放")
            return
        self._notifying = True
        # 播提醒的时候不能同时听唤醒词，不然自己念到「小智」会把自己叫醒
        self._stop_wake()
        for _, line in subtitles:
            self._emit("notify", line)
        self._timer("notify", 0.5, self._notify_done)

    def _notify_done(self) -> None:
        self._notifying = False
        self._schedule_wake(0.6)

    def on_alert(self, status: str, message: str) -> None:
        _LOG.info("告警 [%s] %s", status, message)
        if message:
            self._emit("alert", message)
            self._timer("alert", 8.0, lambda: self._emit("state", self._ready_text()))

    def on_system_command(self, command: str) -> None:
        _LOG.info("系统命令: %s", command)
        if command == "reboot":
            # 重启要系统权限，没 root 就只能干看着
            self._emit("alert", "收到重启指令，但需要 root 权限，已忽略")

    def on_goodbye(self, reason: str) -> None:
        _LOG.info("goodbye: %s", reason)
        self._listening = False
        self._auto_turn = False
        self._session_until = 0.0
        self._tts_muted = False
        self.recorder.stop()
        self.player.stop()
        self._stop_barge_watch()
        asyncio.create_task(self._drop_call_audio())
        # 用户刚说过再见：服务端这一下就是收尾，连唤醒词一起收掉
        if self._farewelling:
            asyncio.create_task(self.enter_rest("服务端 goodbye"))
            return
        if self.state in (State.SPEAKING, State.THINKING, State.LISTENING):
            self._set_state(State.READY, self._ready_text())
            self._schedule_wake(0.6)
        # 云端没回话就收尾了：音乐别卡在暂停上
        self._resume_music("云端收尾")

    async def _drop_call_audio(self) -> None:
        """连接没了就别再占着麦克风：通话静默收掉，不往已经断掉的 socket 上发东西。"""
        if not self._call_running:
            return
        _LOG.info("通话：连接断了，麦克风收回")
        self._call_running = False
        self._judge = None
        self._call_ring.clear()
        task, self._call_thread = self._call_thread, None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self.backend.close_input()

    def on_closed(self, reason: str) -> None:
        # 主动换代：旧连接关掉是预期内的，别当成故障
        if self._swapping:
            _LOG.info("旧连接关闭（主动换代），忽略")
            return
        self._listening = False
        self._session_until = 0.0
        self._tts_muted = False
        self.recorder.stop()
        self.player.stop()
        self.greeter.stop()
        self._cancel_timer("wake")
        self._stop_wake()
        self._stop_barge_watch()
        asyncio.create_task(self._drop_call_audio())
        # 连接断了不代表歌不能听：音乐是本地在放，暂停着的接回去接着放
        self._resume_music("连接断了")
        # 已经退出了：连不连都无所谓，别把状态改成出错又自己重连
        if self.state is State.ASLEEP:
            return
        if self.state is not State.NEED_BIND:
            self._set_state(State.ERROR, reason)
            self._schedule_reconnect()

    # ------------------------------------------------------------------ 兜底

    def _watchdog(self) -> None:
        """卡住时的兜底：没人说话、或者云端不回，自己退回来，别把麦克风一直占着。"""
        if self.state is State.LISTENING:
            _LOG.info("看门狗：等了半天没人开口，先收回待命")
            # 这里只收回麦克风，不清 _session_until：会话窗口（90 秒）还没过，
            # 用户接着喊一声唤醒词就还在同一场对话里。清零的话 90 秒的窗口
            # 形同虚设，晾 10 秒就得从头再来。
            asyncio.create_task(self.stop_talking())
            self._set_state(State.READY, self._ready_text())
            self._schedule_wake(0.4)
            # 喊了我却没说话：音乐没必要一直停着
            self._resume_music("用户没开口")
        elif self.state is State.THINKING:
            _LOG.info("看门狗：云端 12 秒没回，撤回待命")
            asyncio.create_task(self._watchdog_thinking())

    async def _watchdog_thinking(self) -> None:
        await self.interrupt()
        # 半死的 TCP 连接是看不见的：这边以为连着，云端一个字都没收到。
        # 这时不主动重连，下一次说话还是石沉大海。
        if self.client is None or not self.client.is_ready:
            _LOG.info("看门狗：连接已经死了，马上重连")
            self._set_state(State.ERROR, "连接断了，正在重连")
            self._schedule_reconnect()
        # 云端没回话：音乐别卡在暂停上
        self._resume_music("云端没回话")

    # ------------------------------------------------------------------ 关闭

    async def shutdown(self) -> None:
        self._stopped = True
        for name in list(self._timers):
            self._cancel_timer(name)
        self._stop_wake()
        self._stop_barge_watch()
        self._listening = False
        self._call_running = False
        await self._cancel_upload()
        task, self._call_thread = self._call_thread, None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self.recorder.stop()
        self.player.stop()
        self.greeter.shutdown()
        self.backend.close_input()
        client, self.client = self.client, None
        if client is not None:
            await client.close()
        self.ota.close()
        self.mcp.close()
        try:
            self.codec.close()
        except Exception:
            pass
