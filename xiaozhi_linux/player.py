"""TTS 播放（对应 Android 版的 ``Player.kt``）。

服务端给的是 24 kHz，直接按这个采样率播，不做重采样。

Android 版踩过的坑这里照样要躲：MIUI 的 ``AudioTrack.stop()`` 不 drain，
直接 flush 会把缓冲里最后 200~400 ms 吃掉，听感就是「话没说完」。
所以正常收尾走 ``finish()``（等放完再关），只有打断才走 ``stop()``（立刻掐）。
"""

from __future__ import annotations

import threading

import numpy as np

from . import log

_LOG = log.get("play")


class Player:
    def __init__(self, backend) -> None:
        self.backend = backend
        self._lock = threading.Lock()
        self._rate = 0
        self._started = False

    @property
    def is_started(self) -> bool:
        return self._started

    def start(self, sample_rate: int) -> None:
        with self._lock:
            if self._started and self._rate == sample_rate:
                return
            self._stop_locked()
            if self.backend.open_output(sample_rate):
                self._rate = sample_rate
                self._started = True

    def write(self, pcm: np.ndarray) -> None:
        if not self._started or pcm.size == 0:
            return
        self.backend.write(pcm)

    def stop(self) -> None:
        """立刻掐掉，缓冲里的都不要了。打断时用。"""
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        if not self._started:
            return
        self._started = False
        self._rate = 0
        self.backend.abort_output()

    def finish(self) -> None:
        """把已经写进去的放完再关。

        这是「最后一句不会被切」的关键：Android 上 MIUI 的 stop() 5 ms 就返回，
        buffer 里那 200~400 ms 直接没了。Linux 上 pacat/aplay 同样有管道缓冲，
        直接 kill 一样会吃掉尾巴。
        """
        with self._lock:
            if not self._started:
                return
            self._started = False
            rate = self._rate
            self._rate = 0
        _LOG.info("tts 收尾（放完缓冲再关，rate=%d）", rate)
        self.backend.drain_output()
