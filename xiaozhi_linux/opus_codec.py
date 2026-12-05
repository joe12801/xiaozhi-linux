"""Opus 编解码（对应 Android 版的 ``OpusCodec.kt``）。

Android 上用的是纯 Java 的 Concentus；Linux 上直接用 ctypes 调系统的 ``libopus``，
零编译依赖、不用装 ``libopus-dev``，只要运行库在就行。

上行固定 16 kHz / 单声道 / 20 ms 一帧；下行的采样率由服务端决定（当前 24 kHz），
变了就重建解码器。
"""

from __future__ import annotations

import ctypes
import ctypes.util
from pathlib import Path

import numpy as np

from . import log

_LOG = log.get("opus")

INPUT_RATE = 16_000
FRAME_MS = 20
FRAME_SAMPLES = INPUT_RATE * FRAME_MS // 1000

# Opus 一帧最长 120 ms
MAX_FRAME_MS = 120
MAX_PACKET = 1275

# libopus 的应用场景 / 信号类型常量
_OPUS_APPLICATION_VOIP = 2048
_OPUS_SIGNAL_VOICE = 3001
_OPUS_SET_BITRATE_REQUEST = 4002
_OPUS_SET_COMPLEXITY_REQUEST = 4010
_OPUS_SET_VBR_REQUEST = 4006
_OPUS_SET_SIGNAL_REQUEST = 4024

# 找不到就按常见路径兜一遍（Debian/Ubuntu、Alpine、Arch、macOS）
_CANDIDATES = (
    "libopus.so.0",
    "libopus.so",
    "libopus.0.dylib",
    "libopus.dylib",
    "/usr/lib/aarch64-linux-gnu/libopus.so.0",
    "/usr/lib/x86_64-linux-gnu/libopus.so.0",
    "/usr/lib/arm-linux-gnueabihf/libopus.so.0",
    "/usr/lib/libopus.so.0",
    "/usr/local/lib/libopus.so.0",
    "/opt/homebrew/lib/libopus.dylib",
)


class OpusUnavailable(RuntimeError):
    """系统里找不到 libopus。"""


def _load_libopus() -> ctypes.CDLL:
    tried: list[str] = []
    names: list[str] = []
    found = ctypes.util.find_library("opus")
    if found:
        names.append(found)
    names.extend(_CANDIDATES)

    for name in names:
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            tried.append(name)
            continue
        # 确认关键符号都在，免得半路才发现是别的库
        if not all(hasattr(lib, s) for s in ("opus_encoder_create", "opus_decoder_create")):
            tried.append(f"{name}(符号不全)")
            continue
        _LOG.debug("libopus 载入: %s", name)
        return lib

    raise OpusUnavailable(
        "找不到 libopus。装一下运行库：\n"
        "  Debian/Ubuntu: sudo apt install libopus0\n"
        "  Alpine:        apk add opus\n"
        "  Arch:          sudo pacman -S opus\n"
        "  macOS:         brew install opus\n"
        f"（试过: {', '.join(tried) or '无'}）"
    )


class _Lib:
    """把 libopus 的 C 接口包一层，带好 argtypes/restype。"""

    def __init__(self) -> None:
        lib = _load_libopus()

        lib.opus_encoder_create.restype = ctypes.c_void_p
        lib.opus_encoder_create.argtypes = [
            ctypes.c_int32, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ]
        lib.opus_encode.restype = ctypes.c_int32
        lib.opus_encode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int32,
        ]
        lib.opus_encoder_ctl.restype = ctypes.c_int
        lib.opus_encoder_ctl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32]
        lib.opus_encoder_destroy.restype = None
        lib.opus_encoder_destroy.argtypes = [ctypes.c_void_p]

        lib.opus_decoder_create.restype = ctypes.c_void_p
        lib.opus_decoder_create.argtypes = [
            ctypes.c_int32, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
        ]
        lib.opus_decode.restype = ctypes.c_int
        lib.opus_decode.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.opus_decoder_destroy.restype = None
        lib.opus_decoder_destroy.argtypes = [ctypes.c_void_p]

        lib.opus_strerror.restype = ctypes.c_char_p
        lib.opus_strerror.argtypes = [ctypes.c_int]

        self.lib = lib

    def strerror(self, code: int) -> str:
        try:
            msg = self.lib.opus_strerror(code)
            return msg.decode("utf-8", "replace") if msg else f"opus error {code}"
        except Exception:
            return f"opus error {code}"


_INSTANCE: _Lib | None = None


def _lib() -> _Lib:
    global _INSTANCE
    if _INSTANCE is None:
        _INSTANCE = _Lib()
    return _INSTANCE


def available() -> bool:
    """libopus 在不在。给启动自检用，不抛异常。"""
    try:
        _lib()
        return True
    except OpusUnavailable:
        return False


class OpusCodec:
    """上下行的 Opus 编解码。一个实例一个编码器 + 一个（可重建的）解码器。

    编码器和解码器各自带锁：上行线程和下行线程会同时用同一个实例。
    """

    def __init__(self, complexity: int = 5) -> None:
        import threading

        self._lock_e = threading.Lock()
        self._lock_d = threading.Lock()
        lib = _lib().lib
        err = ctypes.c_int(0)
        self._enc = lib.opus_encoder_create(INPUT_RATE, 1, _OPUS_APPLICATION_VOIP, ctypes.byref(err))
        if not self._enc or err.value != 0:
            raise RuntimeError(f"opus_encoder_create 失败: {_lib().strerror(err.value)}")

        lib.opus_encoder_ctl(self._enc, _OPUS_SET_BITRATE_REQUEST, 24_000)
        lib.opus_encoder_ctl(self._enc, _OPUS_SET_COMPLEXITY_REQUEST, int(complexity))
        lib.opus_encoder_ctl(self._enc, _OPUS_SET_VBR_REQUEST, 1)
        lib.opus_encoder_ctl(self._enc, _OPUS_SET_SIGNAL_REQUEST, _OPUS_SIGNAL_VOICE)

        self._dec: int | None = None
        self._dec_rate = 0

    # ------------------------------------------------------------------ 编码

    def encode(self, pcm: np.ndarray) -> bytes:
        """把一帧 16 kHz 单声道 PCM 编成 Opus 包。

        ``pcm`` 是 int16 的一维数组，长度一般就是 [FRAME_SAMPLES]。
        """
        samples = np.ascontiguousarray(pcm, dtype=np.int16)
        if samples.ndim != 1:
            raise ValueError("pcm 必须是一维")
        n = int(samples.shape[0])
        if n <= 0:
            return b""
        lib = _lib().lib
        out = (ctypes.c_ubyte * MAX_PACKET)()
        with self._lock_e:
            size = lib.opus_encode(
                self._enc,
                samples.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                n,
                out,
                MAX_PACKET,
            )
        if size < 0:
            raise RuntimeError(f"opus encode 失败: {_lib().strerror(size)}")
        return bytes(out[:size])

    # ------------------------------------------------------------------ 解码

    def _ensure_decoder(self, sample_rate: int) -> int:
        if self._dec is None or self._dec_rate != sample_rate:
            lib = _lib().lib
            err = ctypes.c_int(0)
            dec = lib.opus_decoder_create(sample_rate, 1, ctypes.byref(err))
            if not dec or err.value != 0:
                raise RuntimeError(f"opus_decoder_create 失败: {_lib().strerror(err.value)}")
            if self._dec is not None:
                lib.opus_decoder_destroy(self._dec)
            self._dec = dec
            self._dec_rate = sample_rate
        return self._dec

    def decode(self, packet: bytes, sample_rate: int) -> np.ndarray:
        """解一个 20 ms 的包，返回 int16 PCM。"""
        return self._decode(packet, sample_rate, sample_rate * FRAME_MS // 1000)

    def decode_packet(self, packet: bytes, sample_rate: int) -> np.ndarray:
        """解一个长度不定的包（服务端推的提醒音频包长 5~120 ms 都有）。

        容量按最长帧给，让 Opus 自己决定解多少，返回实际样本数。
        """
        return self._decode(packet, sample_rate, sample_rate * MAX_FRAME_MS // 1000)

    def _decode(self, packet: bytes, sample_rate: int, capacity: int) -> np.ndarray:
        # 少于 2 字节的包不是合法的 Opus 帧（至少要有 TOC 字节）。
        # 调用方（client._handle_binary）本来就会丢掉，这里再挡一道，
        # 免得换一个调用点就被 libopus 解出一堆垃圾样本。
        if len(packet) < 2:
            return np.zeros(0, dtype=np.int16)
        lib = _lib().lib
        data = (ctypes.c_ubyte * len(packet)).from_buffer_copy(packet)
        pcm = np.zeros(capacity, dtype=np.int16)
        with self._lock_d:
            dec = self._ensure_decoder(sample_rate)
            samples = lib.opus_decode(
                dec,
                data,
                len(packet),
                pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                capacity,
                0,
            )
        if samples < 0:
            raise RuntimeError(f"opus decode 失败: {_lib().strerror(samples)}")
        return pcm[:samples]

    # ------------------------------------------------------------------ 杂项

    def reset_decoder(self) -> None:
        """丢掉解码器状态。打断之后用，免得上一句的残留混进新的一句。"""
        with self._lock_d:
            if self._dec is not None:
                _lib().lib.opus_decoder_destroy(self._dec)
            self._dec = None
            self._dec_rate = 0

    def close(self) -> None:
        lib = _lib().lib
        with self._lock_e:
            if self._enc:
                lib.opus_encoder_destroy(self._enc)
                self._enc = 0
        with self._lock_d:
            if self._dec:
                lib.opus_decoder_destroy(self._dec)
                self._dec = None
                self._dec_rate = 0

    def __del__(self) -> None:  # pragma: no cover - 解释器退出时序不定
        try:
            self.close()
        except Exception:
            pass
