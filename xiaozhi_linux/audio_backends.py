"""音频后端：把「读一帧麦克风 / 写一段喇叭」抽象成两个接口。

Android 上这两件事分别由 ``AudioRecord`` / ``AudioTrack`` 负责，系统保证 16 kHz
单声道和低延迟。Linux 上没有统一接口，所以这里做成可插拔的：

- ``pulse``：走 PulseAudio / PipeWire 的 ``pactl`` + ``parec``/``pacat``，桌面发行版默认；
- ``alsa``：走 ``arecord`` / ``aplay``，精简系统、树莓派常见；
- ``null``：不发也不收，只按真实时间空转。容器 / CI / 没有声卡的机器上跑链路用。

后端只负责「把字节搬进搬出」，采样率统一由上层约定：采集固定 16 kHz 单声道 16bit，
播放由服务端 TTS 的采样率决定（当前 24 kHz）。
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
import time
from abc import ABC, abstractmethod

import numpy as np

from . import log

_LOG = log.get("audio")

SAMPLE_RATE = 16_000
CHANNELS = 1
BYTES_PER_SAMPLE = 2


class AudioBackend(ABC):
    """音频后端基类。"""

    name = "base"

    @abstractmethod
    def open_input(self, rate: int = SAMPLE_RATE) -> bool:
        """打开采集。成功返回 True。"""

    @abstractmethod
    def read_frame(self, frame_samples: int) -> np.ndarray | None:
        """读一帧 int16 PCM。阻塞到有数据；已停止返回 None。"""

    @abstractmethod
    def close_input(self) -> None: ...

    @abstractmethod
    def open_output(self, rate: int) -> bool: ...

    @abstractmethod
    def write(self, pcm: np.ndarray) -> None: ...

    @abstractmethod
    def close_output(self) -> None: ...

    def drain_output(self, timeout: float = 2.5) -> None:
        """把已经写进去的音频放完再关。默认什么都不做。"""

    def abort_output(self) -> None:
        """立刻掐掉播放，缓冲里的都不要了。"""
        self.close_output()

    def available(self) -> bool:
        return True


# ---------------------------------------------------------------------- null


class NullBackend(AudioBackend):
    """不发也不收，只按真实时间空转。

    采集侧返回静音（能量为 0，不会触发打断判定），
    播放侧把写进去的音频按采样率「假装」放完。用来在没有声卡的机器上验证整条链路。
    """

    name = "null"

    def __init__(self) -> None:
        self._in_open = False
        self._out_open = False
        self._out_rate = 0
        self._out_written = 0
        self._out_lock = threading.Lock()
        self._in_started = 0.0

    def available(self) -> bool:
        return True

    def open_input(self, rate: int = SAMPLE_RATE) -> bool:
        self._in_open = True
        self._in_started = time.monotonic()
        _LOG.info("null 后端：采集已开（返回静音）")
        return True

    def read_frame(self, frame_samples: int) -> np.ndarray | None:
        if not self._in_open:
            return None
        # 按真实时间睡满一帧，否则空转会把 CPU 吃满
        time.sleep(frame_samples / SAMPLE_RATE)
        return np.zeros(frame_samples, dtype=np.int16)

    def close_input(self) -> None:
        self._in_open = False

    def open_output(self, rate: int) -> bool:
        self._out_open = True
        self._out_rate = rate
        self._out_written = 0
        _LOG.info("null 后端：播放已开 rate=%d（不出声）", rate)
        return True

    def write(self, pcm: np.ndarray) -> None:
        if not self._out_open:
            return
        with self._out_lock:
            self._out_written += int(pcm.shape[0])

    def drain_output(self, timeout: float = 2.5) -> None:
        if not self._out_open or self._out_rate <= 0:
            return
        with self._out_lock:
            remain = self._out_written / self._out_rate
            self._out_written = 0
        if remain > 0:
            time.sleep(min(remain, timeout))
        self.close_output()

    def abort_output(self) -> None:
        with self._out_lock:
            self._out_written = 0
        self.close_output()

    def close_output(self) -> None:
        self._out_open = False
        self._out_rate = 0


# --------------------------------------------------------------------- pulse


class PulseBackend(AudioBackend):
    """PulseAudio / PipeWire（PipeWire 兼容 ``pactl`` / ``parec`` / ``pacat``）。

    用子进程而不是 ctypes 调 libpulse：管道读写好控制、不用处理 libpulse 的
    线程模型，出问题也好看日志。
    """

    name = "pulse"

    def __init__(self, input_device: str = "", output_device: str = "") -> None:
        self.input_device = input_device
        self.output_device = output_device
        # 软件输入增益。硬件增益到顶还不够时用它补，默认 1.0 即不放大。
        try:
            self.input_gain = float(os.environ.get("XIAOZHI_INPUT_GAIN", "") or 1.0)
        except ValueError:
            self.input_gain = 1.0
        if self.input_gain <= 0:
            self.input_gain = 1.0
        self._in_proc: subprocess.Popen | None = None
        self._out_proc: subprocess.Popen | None = None
        self._out_rate = 0
        self._out_written = 0
        self._out_lock = threading.Lock()
        self._in_rate = SAMPLE_RATE
        self._buf = b""
        self._buf_lock = threading.Lock()

    def available(self) -> bool:
        if not (shutil.which("parec") and shutil.which("pacat")):
            return False
        # 服务端连不上也是白搭
        try:
            r = subprocess.run(
                ["pactl", "info"], capture_output=True, timeout=3, check=False
            )
            return r.returncode == 0
        except Exception:
            return False

    def open_input(self, rate: int = SAMPLE_RATE) -> bool:
        self.close_input()
        cmd = [
            "parec",
            "--format=s16le",
            f"--rate={rate}",
            "--channels=1",
            "--latency-msec=40",
        ]
        if self.input_device:
            cmd.append(f"--device={self.input_device}")
        try:
            self._in_proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
            )
        except Exception as exc:
            _LOG.warning("parec 起不来: %s", exc)
            return False
        self._in_rate = rate
        self._buf = b""
        _LOG.info(
            "pulse 采集已开 rate=%d device=%s gain=x%g",
            rate, self.input_device or "默认", self.input_gain,
        )
        return True

    def read_frame(self, frame_samples: int) -> np.ndarray | None:
        proc = self._in_proc
        if proc is None or proc.stdout is None:
            _LOG.warning(
                "read_frame: 采集进程是空的 (proc=%s stdout=%s) —— 有人调了 close_input()",
                proc is not None, proc.stdout is not None if proc else None,
            )
            return None
        want = frame_samples * BYTES_PER_SAMPLE
        eof = False
        with self._buf_lock:
            while len(self._buf) < want:
                chunk = proc.stdout.read(want - len(self._buf))
                if not chunk:
                    eof = True  # parec 退出/被杀
                    break
                self._buf += chunk
            if not eof:
                raw, self._buf = self._buf[:want], self._buf[want:]
        if eof:
            # 自愈：重开一次。不重开的话上层拿到 None 会一直 continue，
            # 表现为「kws 在听但永远唤不醒」。
            self._reopen_input()
            return None
        out = np.frombuffer(raw, dtype=np.int16).copy()
        g = self.input_gain
        if g != 1.0:
            # clip 保护：大音量时别削成方波
            out = np.clip(out.astype(np.int32) * g, -32768, 32767).astype(np.int16)
        return out

    def _reopen_input(self) -> None:
        """采集进程没了就重开。注意不能在 _buf_lock 内调用（close_input 也拿这把锁）。"""
        rate = self._in_rate
        # 两种情况：组件被 stop() 时 close_input() 主动掐断（正常），或 parec
        # 真的意外退出（异常）。无法在管道这一侧区分，统一重开保证不空转，
        # 日志用 INFO 免得正常切换也刷 WARNING。
        _LOG.info("pulse 采集管道结束，重开一次（主动关闭或进程退出）")
        try:
            self.close_input()
        except Exception:
            pass
        if rate:
            self.open_input(rate)

    def close_input(self) -> None:
        proc, self._in_proc = self._in_proc, None
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        with self._buf_lock:
            self._buf = b""

    def open_output(self, rate: int) -> bool:
        if self._out_proc is not None and self._out_rate == rate:
            return True
        self.close_output()
        cmd = [
            "pacat",
            "--format=s16le",
            f"--rate={rate}",
            "--channels=1",
            "--latency-msec=60",
        ]
        if self.output_device:
            cmd.append(f"--device={self.output_device}")
        try:
            self._out_proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
            )
        except Exception as exc:
            _LOG.warning("pacat 起不来: %s", exc)
            return False
        self._out_rate = rate
        with self._out_lock:
            self._out_written = 0
        _LOG.info("pulse 播放已开 rate=%d device=%s", rate, self.output_device or "默认")
        return True

    def write(self, pcm: np.ndarray) -> None:
        proc = self._out_proc
        if proc is None or proc.stdin is None:
            return
        data = np.ascontiguousarray(pcm, dtype=np.int16).tobytes()
        try:
            proc.stdin.write(data)
            with self._out_lock:
                self._out_written += len(data) // BYTES_PER_SAMPLE
        except Exception as exc:
            _LOG.warning("pacat 写入失败: %s", exc)

    def drain_output(self, timeout: float = 2.5) -> None:
        """把管道里还没放完的放完再关。

        pacat 自己有缓冲，直接关会把最后 200~400 ms 吃掉——听感就是「话没说完」。
        这里按写入量估算剩余时间，等它放完。
        """
        proc, self._out_proc = self._out_proc, None
        if proc is None:
            return
        with self._out_lock:
            written, rate = self._out_written, self._out_rate
            self._out_written = 0
        if rate > 0 and written > 0:
            remain = written / rate
            time.sleep(min(remain, timeout))
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        self._out_rate = 0

    def abort_output(self) -> None:
        proc, self._out_proc = self._out_proc, None
        self._out_rate = 0
        with self._out_lock:
            self._out_written = 0
        if proc is None:
            return
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except Exception:
            pass

    def close_output(self) -> None:
        self.abort_output()


# ---------------------------------------------------------------------- alsa


class AlsaBackend(AudioBackend):
    """ALSA：``arecord`` / ``aplay``。精简系统、树莓派常见。"""

    name = "alsa"

    def __init__(self, input_device: str = "", output_device: str = "") -> None:
        self.input_device = input_device
        self.output_device = output_device
        self._in_proc: subprocess.Popen | None = None
        self._out_proc: subprocess.Popen | None = None
        self._out_rate = 0
        self._out_written = 0
        self._out_lock = threading.Lock()
        self._buf = b""
        self._buf_lock = threading.Lock()

    def available(self) -> bool:
        if not (shutil.which("arecord") and shutil.which("aplay")):
            return False
        # 有工具不代表有卡，/dev/snd 得在
        return os.path.isdir("/dev/snd")

    def _device_args(self, device: str) -> list[str]:
        return ["-D", device] if device else []

    def open_input(self, rate: int = SAMPLE_RATE) -> bool:
        self.close_input()
        cmd = [
            "arecord",
            *self._device_args(self.input_device),
            "-f", "S16_LE",
            "-r", str(rate),
            "-c", "1",
            "-t", "raw",
            "-q",
        ]
        try:
            self._in_proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
            )
        except Exception as exc:
            _LOG.warning("arecord 起不来: %s", exc)
            return False
        self._buf = b""
        _LOG.info("alsa 采集已开 rate=%d device=%s", rate, self.input_device or "默认")
        return True

    def read_frame(self, frame_samples: int) -> np.ndarray | None:
        proc = self._in_proc
        if proc is None or proc.stdout is None:
            return None
        want = frame_samples * BYTES_PER_SAMPLE
        with self._buf_lock:
            while len(self._buf) < want:
                chunk = proc.stdout.read(want - len(self._buf))
                if not chunk:
                    return None
                self._buf += chunk
            raw, self._buf = self._buf[:want], self._buf[want:]
        return np.frombuffer(raw, dtype=np.int16).copy()

    def close_input(self) -> None:
        proc, self._in_proc = self._in_proc, None
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        with self._buf_lock:
            self._buf = b""

    def open_output(self, rate: int) -> bool:
        if self._out_proc is not None and self._out_rate == rate:
            return True
        self.close_output()
        cmd = [
            "aplay",
            *self._device_args(self.output_device),
            "-f", "S16_LE",
            "-r", str(rate),
            "-c", "1",
            "-t", "raw",
            "-q",
        ]
        try:
            self._out_proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
            )
        except Exception as exc:
            _LOG.warning("aplay 起不来: %s", exc)
            return False
        self._out_rate = rate
        with self._out_lock:
            self._out_written = 0
        _LOG.info("alsa 播放已开 rate=%d device=%s", rate, self.output_device or "默认")
        return True

    def write(self, pcm: np.ndarray) -> None:
        proc = self._out_proc
        if proc is None or proc.stdin is None:
            return
        data = np.ascontiguousarray(pcm, dtype=np.int16).tobytes()
        try:
            proc.stdin.write(data)
            with self._out_lock:
                self._out_written += len(data) // BYTES_PER_SAMPLE
        except Exception as exc:
            _LOG.warning("aplay 写入失败: %s", exc)

    def drain_output(self, timeout: float = 2.5) -> None:
        proc, self._out_proc = self._out_proc, None
        if proc is None:
            return
        with self._out_lock:
            written, rate = self._out_written, self._out_rate
            self._out_written = 0
        if rate > 0 and written > 0:
            time.sleep(min(written / rate, timeout))
        try:
            if proc.stdin:
                proc.stdin.close()
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        self._out_rate = 0

    def abort_output(self) -> None:
        proc, self._out_proc = self._out_proc, None
        self._out_rate = 0
        with self._out_lock:
            self._out_written = 0
        if proc is None:
            return
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except Exception:
            pass

    def close_output(self) -> None:
        self.abort_output()


# -------------------------------------------------------------------- 工厂


def pick_backend(
    kind: str = "auto", input_device: str = "", output_device: str = ""
) -> AudioBackend:
    """选一个能用的后端。

    ``auto`` 依次试 pulse → alsa，都不行就退回 null（保证进程能起来，
    只是听不见也录不到，链路照样能验证）。
    """
    kind = (kind or "auto").strip().lower()
    if kind == "null":
        return NullBackend()
    if kind == "pulse":
        b = PulseBackend(input_device, output_device)
        if b.available():
            return b
        _LOG.warning("指定了 pulse 但用不了，退回 null")
        return NullBackend()
    if kind == "alsa":
        b = AlsaBackend(input_device, output_device)
        if b.available():
            return b
        _LOG.warning("指定了 alsa 但用不了，退回 null")
        return NullBackend()

    for factory in (PulseBackend, AlsaBackend):
        b = factory(input_device, output_device)
        if b.available():
            _LOG.info("音频后端: %s", b.name)
            return b

    _LOG.warning(
        "没找到可用的声卡（pactl/parec 与 arecord/aplay 都不可用，或 /dev/snd 不存在），"
        "退回 null 后端：能验证整条链路，但听不见也录不到"
    )
    return NullBackend()


def list_devices() -> dict[str, list[str]]:
    """列出可用的输入 / 输出设备，给 ``--list-devices`` 用。"""
    out: dict[str, list[str]] = {"input": [], "output": [], "backend": []}
    try:
        r = subprocess.run(
            ["pactl", "list", "short", "sources"], capture_output=True, timeout=5, check=False
        )
        if r.returncode == 0:
            out["backend"].append("pulse")
            for line in r.stdout.decode("utf-8", "replace").splitlines():
                parts = line.split("\t")
                if len(parts) >= 2 and not parts[1].endswith(".monitor"):
                    out["input"].append(f"pulse:{parts[1]}")
        r = subprocess.run(
            ["pactl", "list", "short", "sinks"], capture_output=True, timeout=5, check=False
        )
        if r.returncode == 0:
            for line in r.stdout.decode("utf-8", "replace").splitlines():
                parts = line.split("\t")
                if len(parts) >= 2:
                    out["output"].append(f"pulse:{parts[1]}")
    except Exception:
        pass

    try:
        r = subprocess.run(
            ["arecord", "-l"], capture_output=True, timeout=5, check=False
        )
        if r.returncode == 0:
            if "alsa" not in out["backend"]:
                out["backend"].append("alsa")
            for line in r.stdout.decode("utf-8", "replace").splitlines():
                if line.startswith("card "):
                    out["input"].append(f"alsa:{line.split(':', 1)[0].replace('card ', 'hw:')}")
        r = subprocess.run(["aplay", "-l"], capture_output=True, timeout=5, check=False)
        if r.returncode == 0:
            for line in r.stdout.decode("utf-8", "replace").splitlines():
                if line.startswith("card "):
                    out["output"].append(f"alsa:{line.split(':', 1)[0].replace('card ', 'hw:')}")
    except Exception:
        pass

    return out
