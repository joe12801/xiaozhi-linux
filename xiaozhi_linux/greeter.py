"""唤醒应答音（对应 Android 版的 ``Greeter.kt``）。

云端从「用户说完」到「第一句 TTS」通常要一两秒，这段时间是全空的；
先垫一句「你好啊，有什么可以帮你」，听感上就从「卡住」变成「在应答」。

和 Android 版的差别：
- Android 用 ``MediaPlayer``，需要 ``prepareAsync`` 预热（省掉 ~350ms）。
  这里直接把三个 wav 读进内存（合计 134 KB），唤醒时零准备延迟，
  连预热都不需要。
- 播完才开麦（Android 版 ``wakeListen`` 里的做法），免得把应答音自己录进去
  送回云端。这条比省延迟更重要。

三个 wav 是 16 kHz 单声道 16bit，和录音同规格，直接播不做重采样。
"""

from __future__ import annotations

import random
import threading
import wave
from pathlib import Path

import numpy as np

from . import log

_LOG = log.get("greet")

COUNT = 3
SAMPLE_RATE = 16000


def _decode(path: Path) -> np.ndarray | None:
    """把 wav 读成 int16 单声道数组。"""
    try:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                _LOG.warning("%s 不是 16bit，跳过", path.name)
                return None
            frames = w.readframes(w.getnframes())
            pcm = np.frombuffer(frames, dtype=np.int16)
            if w.getnchannels() > 1:
                pcm = pcm.reshape(-1, w.getnchannels()).mean(axis=1).astype(np.int16)
            return pcm
    except Exception as exc:
        _LOG.warning("读不了 %s: %s", path.name, exc)
        return None


class Greeter:
    """唤醒时垫一句本地应答音。

    播放在自己的线程里做，不占事件循环；``play`` 立刻返回，
    播完（或超时、出错）后回调一次 ``on_done``。
    """

    def __init__(self, backend, model_dir: Path) -> None:
        self.backend = backend
        self.dir = Path(model_dir)
        self._clips: list[np.ndarray] = []
        self._lock = threading.Lock()
        # 每次 play/stop 自增；线程带着代次回来，过期的直接丢掉。
        self._token = 0
        self._last = -1
        self._thread: threading.Thread | None = None
        self._load()

    def _load(self) -> None:
        for i in range(1, COUNT + 1):
            pcm = _decode(self.dir / f"greet{i}.wav")
            if pcm is not None and pcm.size:
                self._clips.append(pcm)
        if self._clips:
            total = sum(c.size for c in self._clips) / SAMPLE_RATE
            _LOG.info("应答音就绪 %d 条，共 %.2fs", len(self._clips), total)
        else:
            _LOG.warning("没有可用的应答音，唤醒后会直接开麦")

    @property
    def available(self) -> bool:
        return bool(self._clips)

    def _pick(self) -> int:
        """换一条，别连着两次同一句。"""
        n = len(self._clips)
        if n <= 1:
            return 0
        i = random.randrange(n - 1)
        if i >= self._last:
            i += 1
        self._last = i
        return i

    def play(self, on_done=None) -> None:
        """随机挑一条播。播完、出错、超时都会回调一次，调用方不会被卡住。"""
        self.stop()
        if not self._clips:
            if on_done:
                on_done()
            return

        with self._lock:
            self._token += 1
            mine = self._token

        index = self._pick()
        pcm = self._clips[index]

        def run() -> None:
            ok = False
            try:
                if mine != self._token:
                    return
                if not self.backend.open_output(SAMPLE_RATE):
                    _LOG.warning("应答音打不开输出")
                    return
                # 分块写，避免一次性塞爆管道
                step = 3200
                for off in range(0, pcm.size, step):
                    if mine != self._token:
                        self.backend.abort_output()
                        return
                    self.backend.write(pcm[off : off + step])
                self.backend.drain_output()
                ok = True
            except Exception as exc:
                _LOG.warning("应答音播放出错: %s", exc)
            finally:
                if ok:
                    _LOG.info("应答音播完（第 %d 条）", index + 1)
                if mine == self._token and on_done:
                    on_done()

        t = threading.Thread(target=run, name="xz-greet", daemon=True)
        self._thread = t
        t.start()

    def stop(self) -> None:
        """被打断（用户直接点了麦克风）时立刻闭嘴，回调也不会再触发。"""
        with self._lock:
            self._token += 1
        self._thread = None

    def shutdown(self) -> None:
        """服务销毁时收尾。"""
        self.stop()
