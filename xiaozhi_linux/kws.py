"""离线唤醒词检测（对应 Android 版的 ``KwsDetector.kt``）。

待命时一直开着麦克风，把 20 ms 一帧的 PCM 喂给 zipformer-transducer 关键词模型，
命中就回调一次并自行停下——后面接的是一整轮对话，麦克风得让出去。

命中后不会自动重启，交给 [service.AssistantService] 在「这一轮结束回到待命」时再叫起来，
否则 TTS 里念到「小智」会自己把自己叫醒。

模型就是 Android 版 ``assets/kws/`` 里那三个 onnx（zipformer2 中文 KWS），
直接复用，不用重新下载。
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

import numpy as np

from . import log
from .barge import read_wav
from .wake_words import install as install_wake_word

_LOG = log.get("kws")

RATE = 16_000
FRAME = 320
CHUNK = 3200

MODEL_FILES = ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")


class KwsUnavailable(RuntimeError):
    """模型缺失或者 sherpa-onnx 没装。"""


def ensure_model(directory: Path | str) -> Path:
    """确认模型文件齐全，缺哪个直接说清楚。"""
    d = Path(directory)
    missing = [f for f in MODEL_FILES if not (d / f).exists()]
    if missing:
        raise KwsUnavailable(
            f"唤醒词模型缺文件: {', '.join(missing)}\n"
            f"模型目录: {d}\n"
            "从 Android 版仓库拷过来即可：\n"
            "  app/src/main/assets/kws/{encoder,decoder,joiner}.onnx + tokens.txt\n"
            "或者设环境变量 XIAOZHI_MODELS 指向放模型的目录。"
        )
    return d


def _new_spotter(directory: Path):
    """建一个 spotter。

    sherpa-onnx 2.x 的 ``KeywordSpotter`` 是扁平参数；老版本（1.x）是
    ``KeywordSpotterConfig`` 嵌套结构。两种都兼容一下。
    """
    try:
        import sherpa_onnx
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise KwsUnavailable("没装 sherpa-onnx：pip install sherpa-onnx") from exc

    common = dict(
        tokens=str(directory / "tokens.txt"),
        encoder=str(directory / "encoder.onnx"),
        decoder=str(directory / "decoder.onnx"),
        joiner=str(directory / "joiner.onnx"),
        keywords_file=str(directory / "keywords.txt"),
        num_threads=1,
        provider="cpu",
        max_active_paths=4,
        keywords_score=1.5,
        keywords_threshold=0.25,
        num_trailing_blanks=1,
    )

    if hasattr(sherpa_onnx, "KeywordSpotter"):
        # 2.x：扁平参数
        try:
            return sherpa_onnx.KeywordSpotter(
                sample_rate=RATE, feature_dim=80, **common
            )
        except TypeError:
            return sherpa_onnx.KeywordSpotter(**common)

    # 1.x：嵌套 config
    cfg = sherpa_onnx.KeywordSpotterConfig(
        feat_config=sherpa_onnx.FeatureConfig(sample_rate=RATE, feature_dim=80),
        model_config=sherpa_onnx.OnlineModelConfig(
            transducer=sherpa_onnx.OnlineTransducerModelConfig(
                encoder=common["encoder"],
                decoder=common["decoder"],
                joiner=common["joiner"],
            ),
            tokens=common["tokens"],
            num_threads=1,
            provider="cpu",
            model_type="zipformer2",
        ),
        max_active_paths=4,
        keywords_file=common["keywords_file"],
        keywords_score=1.5,
        keywords_threshold=0.25,
        num_trailing_blanks=1,
    )
    return sherpa_onnx.KeywordSpotter(cfg)


def _decode_ready(spotter, stream) -> None:
    """两个版本的 decode 方法名不一样（``decode_stream`` / ``decode``）。"""
    if hasattr(spotter, "decode_stream"):
        while spotter.is_ready(stream):
            spotter.decode_stream(stream)
    else:  # pragma: no cover - 1.x
        while spotter.is_ready(stream):
            spotter.decode(stream)


def _result_keyword(spotter, stream) -> str:
    """两个版本的结果类型不一样（str / 带 .keyword 的对象）。"""
    r = spotter.get_result(stream)
    if isinstance(r, str):
        return r.strip()
    return str(getattr(r, "keyword", "") or "").strip()


def _accept(stream, samples: np.ndarray) -> None:
    """两个版本的参数顺序不一样（2.x 是 rate 在前，1.x 是 samples 在前）。"""
    data = np.ascontiguousarray(samples, dtype=np.float32)
    try:
        stream.accept_waveform(RATE, data)
    except TypeError:  # pragma: no cover - 1.x
        stream.accept_waveform(data, RATE)


class _SpotterCache:
    """唤醒词模型只加载一次。

    播报中要打断时，现加载近两秒根本来不及；缓存一份 spotter，
    第二次起只建 stream（几十毫秒）。同一时刻只借给一个 detector
    （麦克风本来也只能被一个占着），撞车就各自新建一份。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spotter = None
        self._key: str | None = None
        self._busy = False

    def acquire(self, directory: Path, keywords_key: str):
        with self._lock:
            if self._busy:
                return _new_spotter(directory), False
            # 缓存按「模型目录 + 唤醒词」一起认：换了唤醒词就得重新建
            k = f"{directory.resolve()}|{keywords_key}"
            if self._spotter is None or self._key != k:
                self._spotter = _new_spotter(directory)
                self._key = k
            self._busy = True
            return self._spotter, True

    def release(self, spotter, from_cache: bool) -> None:
        with self._lock:
            if from_cache:
                self._busy = False
            else:
                try:
                    del spotter
                except Exception:
                    pass


_CACHE = _SpotterCache()


class KwsDetector:
    """待命时听唤醒词。命中回调一次就自己停下。"""

    def __init__(
        self,
        backend,
        model_dir: Path | str,
        wake_word: str,
        on_keyword: Callable[[str], None],
    ) -> None:
        self.backend = backend
        self.model_dir = Path(model_dir)
        self.wake_word = wake_word
        self.on_keyword = on_keyword
        self._running = False
        self._thread: threading.Thread | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None

    def start(self) -> bool:
        if self._thread is not None:
            return True
        try:
            ensure_model(self.model_dir)
        except KwsUnavailable as exc:
            _LOG.warning("kws 起不来: %s", exc)
            return False
        self._running = True
        t = threading.Thread(target=self._loop, name="kws", daemon=True)
        self._thread = t
        t.start()
        return True

    def stop(self) -> None:
        self._running = False
        t = self._thread
        if t is None or t is threading.current_thread():
            return
        t.join(timeout=0.9)
        self._thread = None

    def _loop(self) -> None:
        spotter = None
        stream = None
        from_cache = False
        hit = ""
        try:
            import time

            t0 = time.monotonic()
            # 把用户选的唤醒词写进 keywords.txt，返回真正生效的那几行
            key = install_wake_word(self.model_dir, self.wake_word)
            spotter, from_cache = _CACHE.acquire(self.model_dir, key)
            stream = spotter.create_stream()
            if not self.backend.open_input(RATE):
                _LOG.warning("kws: 麦克风打不开")
                return
            _LOG.info(
                "kws 就绪 %.0fms (缓存=%s)，开始听「%s」",
                (time.monotonic() - t0) * 1000,
                from_cache,
                " / ".join(w.strip() for w in self.wake_word.split(",") if w.strip())
                or self.wake_word,
            )

            misses = 0
            while self._running:
                chunk = self.backend.read_frame(FRAME)
                if chunk is None:
                    if not self._running:
                        break
                    misses += 1
                    if misses > 300:
                        _LOG.warning("kws: 连续 %d 次读不到音频，放弃本轮", misses)
                        break
                    continue
                misses = 0
                _accept(stream, chunk.astype(np.float32) / 32768.0)
                _decode_ready(spotter, stream)
                kw = _result_keyword(spotter, stream)
                if kw:
                    _LOG.info("kws 命中: %s", kw)
                    hit = kw
                    break
        except Exception as exc:
            _LOG.warning("kws 循环退出: %s %s", type(exc).__name__, exc)
        finally:
            self.backend.close_input()
            try:
                del stream
            except Exception:
                pass
            if spotter is not None:
                _CACHE.release(spotter, from_cache)
            self._running = False
            self._thread = None

        if hit:
            self.on_keyword(hit)

    # ------------------------------------------------------------- 离线自检

    @staticmethod
    def detect_file(model_dir: Path | str, wake_word: str, wav_path: Path | str) -> str:
        """拿一段 WAV 走一遍模型，不碰麦克风。

        用来确认「模型 / 词表 / 关键词」这条链是通的。
        """
        directory = ensure_model(model_dir)
        install_wake_word(directory, wake_word)
        pcm = read_wav(wav_path)
        if pcm is None or pcm.size == 0:
            return "读不出 WAV（要 16bit PCM）"
        floats = to_16k(pcm.astype(np.float32) / 32768.0, RATE)

        spotter = _new_spotter(directory)
        stream = spotter.create_stream()
        hit = ""
        try:
            i = 0
            while i < floats.shape[0]:
                n = min(CHUNK, floats.shape[0] - i)
                _accept(stream, floats[i : i + n])
                i += n
                _decode_ready(spotter, stream)
                kw = _result_keyword(spotter, stream)
                if kw:
                    hit = kw
                    if hasattr(spotter, "reset_stream"):
                        spotter.reset_stream(stream)
        except Exception as exc:
            return f"失败: {exc}"
        finally:
            try:
                del stream
            except Exception:
                pass
        _LOG.info("kws 文件「%s」 -> %s", wav_path, hit or "(没命中)")
        return hit or "(没命中)"


def to_16k(samples: np.ndarray, rate: int) -> np.ndarray:
    """降采样到 16 kHz。48k→16k 正好 3 取 1 平均，顺带把带外的东西压掉。"""
    if rate == RATE or rate <= 0 or samples.size == 0:
        return samples
    step = rate / RATE
    out_len = max(int(samples.shape[0] / step), 1)
    out = np.zeros(out_len, dtype=np.float32)
    for i in range(out_len):
        start = min(int(i * step), samples.shape[0] - 1)
        end = min(int((i + 1) * step), samples.shape[0])
        end = max(end, start + 1)
        out[i] = float(np.mean(samples[start:end]))
    return out
