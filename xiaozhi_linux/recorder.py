"""上行录音（对应 Android 版的 ``Recorder.kt``）。

16 kHz / 单声道 / 16bit。一次读满一帧（320 样本 = 20 ms）。

两个关键设计从 Android 版照搬：
- **预录补发**：打断抢下来的 400 ms 先按帧吐出来，再读麦克风，
  这样用户说「你等一…」的第一个字不会被切掉；
- **管道模式**：通话模式下麦克风常驻，这里不再自己开设备，只负责把外面送进来的帧
  按顺序吐给上行线程。设备一直开着，所以 start/stop 只是「要不要发」。
"""

from __future__ import annotations

import queue
import threading
from collections import deque

import numpy as np

from . import log
from .opus_codec import FRAME_SAMPLES, INPUT_RATE

_LOG = log.get("rec")

# 最多 600 ms 的预置，够覆盖「停播 → 切音源 → 重开麦」这段空档
MAX_PENDING_FRAMES = 30

# 通话模式的管道只留 500 ms，延迟比完整性重要
MAX_PIPE_FRAMES = 25


class Recorder:
    def __init__(self, backend) -> None:
        self.backend = backend
        self._pending: deque[np.ndarray] = deque()
        self._as_pipe = False
        self._inbox: queue.Queue[np.ndarray] = queue.Queue(maxsize=MAX_PIPE_FRAMES)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ 开关

    def start(self) -> bool:
        """普通模式：真的开麦克风。"""
        self.stop()
        ok = self.backend.open_input(INPUT_RATE)
        if not ok:
            _LOG.warning("麦克风打不开")
        return ok

    def start_as_pipe(self) -> bool:
        """通话模式下的「开始收音」：不碰设备，只是把管道打开。"""
        self.stop()
        self._as_pipe = True
        return True

    def stop(self) -> None:
        self._as_pipe = False
        with self._lock:
            self._inbox = queue.Queue(maxsize=MAX_PIPE_FRAMES)
        self.backend.close_input()

    # ------------------------------------------------------------------ 读帧

    def feed_frame(self, pcm: np.ndarray) -> None:
        """通话模式下外面每读到一帧就塞进来。满了丢最旧的，宁可缺一点也不能越积越迟。"""
        if not self._as_pipe:
            return
        with self._lock:
            inbox = self._inbox
        try:
            inbox.put_nowait(pcm.copy())
        except queue.Full:
            try:
                inbox.get_nowait()
            except queue.Empty:
                pass
            try:
                inbox.put_nowait(pcm.copy())
            except queue.Full:
                pass

    def read_frame(self, frame: np.ndarray) -> int:
        """阻塞读一帧，填进 ``frame``，返回实际样本数；出错或已停止返回 0。"""
        # 先把打断时抢下的那几百毫秒补上
        try:
            queued = self._pending.popleft()
        except IndexError:
            queued = None
        if queued is not None:
            n = min(frame.shape[0], queued.shape[0])
            frame[:n] = queued[:n]
            return n

        if self._as_pipe:
            with self._lock:
                inbox = self._inbox
            try:
                got = inbox.get(timeout=0.2)
            except queue.Empty:
                return 0
            n = min(frame.shape[0], got.shape[0])
            frame[:n] = got[:n]
            return n

        chunk = self.backend.read_frame(frame.shape[0])
        if chunk is None:
            return 0
        n = min(frame.shape[0], chunk.shape[0])
        frame[:n] = chunk[:n]
        return n

    # ------------------------------------------------------------------ 预录

    def prepend(self, pcm: np.ndarray, tag: str = "") -> None:
        """预置一段 PCM，start() 之后先发它。

        切超过 [MAX_PENDING_FRAMES] 帧就丢最旧的，免得用户只是「嗯」一声、
        服务端又不接，队列越积越多。
        """
        if pcm.size == 0:
            return
        i = 0
        while i < pcm.shape[0]:
            n = min(FRAME_SAMPLES, pcm.shape[0] - i)
            self._pending.append(pcm[i : i + n].copy())
            i += n
        while len(self._pending) > MAX_PENDING_FRAMES:
            self._pending.popleft()
        _LOG.info("预置 %d 样本 %s 队列=%d", pcm.shape[0], tag, len(self._pending))

    def clear_pending(self) -> None:
        self._pending.clear()

    @property
    def pending_frames(self) -> int:
        return len(self._pending)
