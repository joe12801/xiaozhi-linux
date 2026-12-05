"""播报中「一开口就打断」的人声检测（对应 Android 版的 ``BargeDetector.kt``）。

和 [kws.KwsDetector] 的分工：那个要听清「小智小智」四个字，这个只要判断「有人在说话」。

Android 上靠 ``VOICE_COMMUNICATION`` 音源 + ``AcousticEchoCanceler`` 把喇叭里自己的
TTS 当回声消掉。Linux 的 PulseAudio 没有等价的「通话音源」概念，所以这里把策略改成
**纯自适应门限**：

- 门限不写死：用一个 3 秒的滑动窗口取 20 分位数当环境底噪，门限 = 底噪 + 裕量；
- 判定分「喇叭安静」和「喇叭还在响」两种情形。后者要求明显盖过回声、并且持续够久，
  不会再把自己念的话当成插话；
- 只有连续安静 600 ms 才算「喇叭停了」——TTS 句间的换气（100~300 ms）不会被当成用户开口。

Linux 上没有系统级 AEC，回声只能靠门限压。所以「喇叭还在响」这一支的判定会比
Android 保守：外放音量大、离麦克风近的时候容易自激，把灵敏度调成「迟钝」即可。
"""

from __future__ import annotations

import math
import threading
import wave
from collections import deque
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np

from . import log

_LOG = log.get("barge")

RATE = 16_000
FRAME = 320
FRAME_MS = FRAME * 1000 // RATE

# 400 ms 预录，打断时一起补发，用户第一个字不至于被切掉
PREROLL_FRAMES = 20

WARMUP_FRAMES = 25

# 3 秒的底噪窗口（150 帧 × 20 ms），每 0.5 秒重算一次 20 分位
HIST_FRAMES = 150
CAL_EVERY = 25

# 开说之后先压 300 ms 不判（15 帧 × 20 ms），等余响过去
ARM_GATE_FRAMES = 15

# 连续安静这么久，才承认「喇叭真的停了」。
# 600 ms 比 TTS 句子之间的换气（100~300 ms）长，不会把下一句的起音当成插话。
QUIET_FRAMES = 30

# 喇叭还在响的时候（等不到安静帧），门限额外抬这么多才认。
# 6 dB 在「喇叭和麦克风贴在一起」的小设备上不够：实测播放音量 100% +
# 采集增益 100% 时，回声 rms 能到 851、只比底噪低 20 dB 出头，
# 正好卡在这个窗口里，持续 280 ms 就被判成人声插话 → abort 把整句尾音丢掉，
# 听感就是「话没说完就断了」。真插话是近场人声，比回声高十几个 dB，
# 所以这里抬到 10 dB，宁可晚一点认，也不让它自己掐自己。
HOT_BOOST_DB = 10.0

# 硬判模式还要再多连续这么多帧
HOT_EXTRA_FRAMES = 4

# 门限上限：再高说明环境太吵，这个打断就没意义了
MAX_THR_DB = -26.0


def dbfs(pcm: np.ndarray) -> float:
    """一帧的 RMS 电平（dBFS）。空帧算 -120。"""
    if pcm.size == 0:
        return -120.0
    v = pcm.astype(np.float64) / 32768.0
    rms = math.sqrt(float(np.mean(v * v)))
    return -120.0 if rms <= 1e-9 else 20.0 * math.log10(rms)


class Sensitivity(Enum):
    """打断灵敏度。

    三档的差别不在「能不能听见」，而在「要多响、响多久才算人在说话」。
    回声、风扇、隔壁说话都在中间地带，太激进就会把播报自己掐掉。
    """

    HIGH = ("灵敏", 7.0, 6, -42.0, 18)
    MID = ("标准", 10.0, 10, -38.0, 28)
    LOW = ("迟钝", 14.0, 16, -34.0, 44)

    def __init__(
        self, label: str, margin_db: float, hold_frames: int, abs_min_db: float, hot_wait_frames: int
    ) -> None:
        self.label = label
        # 门限 = 环境底噪 + 这个值
        self.margin_db = margin_db
        # 连续多少帧（20 ms/帧）过线才算数
        self.hold_frames = hold_frames
        # 绝对下限：比这还安静的帧一律不认，免得空调、键盘顶上来
        self.abs_min_db = abs_min_db
        # 喇叭一直在响时，要等这么多帧才开始「硬判」
        self.hot_wait_frames = hot_wait_frames

    @classmethod
    def of(cls, level: int) -> "Sensitivity":
        if level == 0:
            return cls.HIGH
        if level == 2:
            return cls.LOW
        return cls.MID

    @classmethod
    def label_of(cls, level: int) -> str:
        return cls.of(level).label


class Judge:
    """自适应门限判定器。

    通话模式是一整场只建一个实例，窗口一直在滚，门限从头跟到尾；
    不像一截一截重新开那样每轮都在 TTS 正响的窗口里重新校准。
    """

    def __init__(self, sens: Sensitivity = Sensitivity.MID) -> None:
        self.sens = sens
        self._hist = np.zeros(HIST_FRAMES, dtype=np.float64)
        self._hist_at = 0
        self._hist_count = 0
        self._since_cal = 0
        self._noise_db = -120.0
        self._warmup = WARMUP_FRAMES
        self._voiced = 0
        # 刚开说的一小段先不判，避开上一句的尾音
        self._gate = 0
        # 有没有听到过一句安静的。没听到过就说明喇叭还在响，不能按正常门限判
        self._quiet = True
        # 连续安静了多少帧。TTS 句间只空一两百毫秒，不够就还不能算「喇叭停了」
        self._calm = 0
        # 喇叭一直在响的帧数。攒够之后才允许抬高门限「硬判」
        self._hot = 0
        self.threshold = sens.abs_min_db

    def arm(self) -> None:
        """云端刚开始念的时候调一次。"""
        self._voiced = 0
        self._hot = 0
        self._calm = 0
        self._quiet = False
        self._gate = ARM_GATE_FRAMES

    def disarm(self, millis: int) -> None:
        """接下来这段时间不判。

        用在两个地方：云端刚说完（喇叭余响、房间混响还在）、刚开麦（录音设备启动的爆音）。
        """
        self._voiced = 0
        self._hot = 0
        self._calm = 0
        self._quiet = False
        self._gate = max(self._gate, int(millis / FRAME_MS))

    def feed(self, db: float) -> bool:
        self._hist[self._hist_at] = db
        self._hist_at = (self._hist_at + 1) % HIST_FRAMES
        if self._hist_count < HIST_FRAMES:
            self._hist_count += 1
        self._since_cal += 1
        if self._since_cal >= CAL_EVERY:
            self._since_cal = 0
            self._recalibrate()

        # 先维护「安静了多久」。
        # 以前只要有一帧安静就把 quiet 置真，结果 TTS 句与句之间那 100~300 ms 的
        # 换气被当成「喇叭停了」，下一句的起音立刻顶过正常门限 → 判成用户插话 →
        # 掐掉自己、再把这段回声送上去识别 → 它就开始跟自己聊天了。
        if db <= self.threshold:
            if self._calm < QUIET_FRAMES:
                self._calm += 1
            if self._calm >= QUIET_FRAMES:
                self._quiet = True
                self._hot = 0
        else:
            self._calm = 0

        if self._warmup > 0:
            self._warmup -= 1
            if self._warmup == 0:
                self._recalibrate()
            return False
        if self._gate > 0:
            self._gate -= 1
            return False

        if not self._quiet:
            if db <= self.threshold:
                self._voiced = 0
                return False
            # 喇叭还在响，麦克风里的多半是自己的回声。
            # 这里绝不放开门限，只接受「明显盖过回声、并且持续够久」的声音：
            # 用户真正插话是近场人声，比回声高十几个 dB。
            self._hot += 1
            if self._hot < self.sens.hot_wait_frames:
                self._voiced = 0
                return False
            if db > self.threshold + HOT_BOOST_DB:
                self._voiced += 1
                if self._voiced >= self.sens.hold_frames + HOT_EXTRA_FRAMES:
                    return True
            else:
                self._voiced = 0
            return False

        if db > self.threshold:
            self._voiced += 1
            if self._voiced >= self.sens.hold_frames:
                return True
        else:
            self._voiced = 0
        return False

    def _recalibrate(self) -> None:
        if self._hist_count == 0:
            return
        sorted_hist = np.sort(self._hist[: self._hist_count])
        # 20 分位：窗口里最安静的那两成，避开说话、咳嗽、关门
        idx = min(int(self._hist_count * 20 / 100), sorted_hist.shape[0] - 1)
        self._noise_db = float(sorted_hist[idx])
        self._calibrate()

    def _calibrate(self) -> None:
        # 门限别抬到 -26 dB 以上，否则正常说话都过不去，这个打断就废了
        self.threshold = min(max(self._noise_db + self.sens.margin_db, self.sens.abs_min_db), MAX_THR_DB)

    def describe(self) -> str:
        mode = "q" if self._quiet else f"hot{self._hot}"
        return f"noise={self._noise_db:.1f} thr={self.threshold:.1f} {mode}"


def read_wav(path: Path | str) -> np.ndarray | None:
    """只认 16bit PCM 的 WAV，返回单声道 int16。够用了。"""
    p = Path(path)
    if not p.exists():
        return None
    try:
        with wave.open(str(p), "rb") as w:
            if w.getsampwidth() != 2:
                return None
            channels = w.getnchannels()
            frames = w.readframes(w.getnframes())
    except Exception:
        # 流式写出来的 wav 常把长度写成 -1，wave 模块会直接报错；退回手工解析
        return _read_wav_raw(p)

    data = np.frombuffer(frames, dtype=np.int16)
    if channels > 1:
        data = data[::channels]
    return data.copy()


def _read_wav_raw(path: Path) -> np.ndarray | None:
    try:
        raw = path.read_bytes()
    except Exception:
        return None
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return None
    pos = 12
    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        size = int.from_bytes(raw[pos + 4 : pos + 8], "little")
        if chunk_id == b"data":
            body = raw[pos + 8 : pos + 8 + size] if 0 <= size <= len(raw) - pos - 8 else raw[pos + 8 :]
            return np.frombuffer(body[: len(body) // 2 * 2], dtype=np.int16).copy()
        pos += 8 + size + (size & 1)
    return None


class BargeDetector:
    """播报中的打断监听：开一路麦克风，命中就把最近 400 ms 一起交出去。"""

    def __init__(
        self,
        backend,
        on_speech: Callable[[np.ndarray], None],
        sens: Sensitivity = Sensitivity.MID,
    ) -> None:
        self.backend = backend
        self.on_speech = on_speech
        self.sens = sens
        self._running = False
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None

    def start(self) -> bool:
        if self._thread is not None:
            return True
        self._running = True
        t = threading.Thread(target=self._loop, name="barge-vad", daemon=True)
        self._thread = t
        t.start()
        return True

    def stop(self) -> None:
        self._running = False
        t = self._thread
        if t is None:
            return
        if t is threading.current_thread():
            return
        t.join(timeout=0.7)
        self._thread = None

    def _loop(self) -> None:
        if not self.backend.open_input(RATE):
            _LOG.warning("打断监听：麦克风打不开")
            self._running = False
            self._thread = None
            return

        judge = Judge(self.sens)
        ring: deque[np.ndarray] = deque(maxlen=PREROLL_FRAMES)
        frames = 0
        try:
            while self._running:
                chunk = self.backend.read_frame(FRAME)
                if chunk is None:
                    break
                ring.append(chunk)
                db = dbfs(chunk)
                # 有声音的时候每 500 ms 报一行，调阈值全靠它；安静时不刷屏
                frames += 1
                if frames % 25 == 0 and db > -60:
                    _LOG.info("vad 电平 db=%.1f %s", db, judge.describe())

                if judge.feed(db):
                    pcm = np.concatenate(list(ring)) if ring else chunk
                    ring.clear()
                    self._running = False
                    _LOG.info(
                        "vad 命中: %d 样本 (%dms) db=%.1f thr=%.1f",
                        pcm.shape[0],
                        pcm.shape[0] * 1000 // RATE,
                        db,
                        judge.threshold,
                    )
                    self.on_speech(pcm)
                    break
        except Exception as exc:
            _LOG.warning("vad 循环出错: %s", exc)
        finally:
            self._running = False
            self.backend.close_input()
            self._thread = None

    @staticmethod
    def detect_file(path: Path | str, sens: Sensitivity = Sensitivity.MID) -> str:
        """拿一段 wav 走一遍判定，用来验证阈值（不占麦克风）。"""
        pcm = read_wav(path)
        if pcm is None or pcm.size == 0:
            return "读不出 wav（要 16bit PCM）"
        judge = Judge(sens)
        hit_at = -1
        peak = -120.0
        i = 0
        while i + FRAME <= pcm.shape[0]:
            db = dbfs(pcm[i : i + FRAME])
            peak = max(peak, db)
            if judge.feed(db):
                hit_at = i
                break
            i += FRAME
        tail = f"peak={peak:.1f} {judge.describe()}"
        if hit_at < 0:
            return f"没命中（{pcm.shape[0] // FRAME} 帧，{tail}）"
        return f"命中 @{hit_at * 1000 // RATE}ms（{tail}）"


@dataclass
class BargeConfig:
    """打断相关的可调参数，打包给命令行用。"""

    level: int = 1
    any_speech: bool = True

    @property
    def sens(self) -> Sensitivity:
        return Sensitivity.of(self.level)
