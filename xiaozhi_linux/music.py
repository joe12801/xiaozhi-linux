"""音乐播放：对接 MeowMusicServer（ESP32 小智那套音乐服务器）。

服务器给嵌入式设备用的接口就两个：

* ``GET /stream_pcm?song=&singer=`` —— 点歌，返回 ``audio_url``（mp3 直链）等
* ``GET /api/search?query=&artist=&limit=`` —— 搜索，返回候选列表（含 duration）

这台机器没有 mp3 解码库，但系统有 ffmpeg，所以播放链是
「服务器 mp3 → ffmpeg 解码成 24k 单声道 PCM → 现有的 alsa 播放后端」。
复用后端而不是自己起 aplay：声卡只有一块，两边各开一个进程必然抢。

播放跑在独立线程里：网络下载 + 解码都是阻塞的，放进 asyncio 事件循环会把
录音、打断判定一起卡住。
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import log

_LOG = log.get("music")

# 服务器给的是 24k 单声道 mp3，解码目标跟它对齐，省一次重采样
PCM_RATE = 24_000
# 一块一块往声卡写：太大内存抖，太小 syscall 密
CHUNK_SAMPLES = 4800  # 200ms
# 点歌接口要跑十个音源回退链路，冷启动十几秒很正常
RESOLVE_TIMEOUT_S = 30.0
SEARCH_TIMEOUT_S = 30.0


@dataclass
class Song:
    title: str
    artist: str = ""
    source: str = ""

    def label(self) -> str:
        return f"{self.title} - {self.artist}" if self.artist else self.title


@dataclass
class Resolved:
    """点歌接口的返回。"""

    song: Song
    audio_url: str = ""
    lyric_url: str = ""
    duration: int = 0

    @property
    def ok(self) -> bool:
        return bool(self.audio_url)


class MusicServerError(RuntimeError):
    """服务器连不上或没给可用结果。"""


def _get_json(url: str, timeout: float) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "xiaozhi-linux/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        raise MusicServerError(f"HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise MusicServerError(f"连不上音乐服务器: {exc}") from exc
    try:
        return json.loads(raw.decode("utf-8", "replace"))
    except json.JSONDecodeError as exc:
        raise MusicServerError("服务器返回的不是 JSON") from exc


class MusicClient:
    """音乐服务器的 HTTP 客户端。只做取数，不碰声卡。"""

    def __init__(self, base_url: str, user_id: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.user_id = user_id.strip()

    @property
    def configured(self) -> bool:
        return bool(self.base_url)

    def _url(self, path: str, **params: str) -> str:
        q = urllib.parse.urlencode({k: v for k, v in params.items() if v})
        return f"{self.base_url}{path}?{q}" if q else f"{self.base_url}{path}"

    def health(self) -> bool:
        """服务器在不在。/healthz 返回的是纯文本而不是 JSON，所以不能走 _get_json。"""
        url = self._url("/healthz")
        req = urllib.request.Request(url, headers={"User-Agent": "xiaozhi-linux/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                return 200 <= resp.status < 400
        except Exception:
            return False

    def resolve(self, song: str, artist: str = "", source: str = "") -> Resolved:
        """点歌：拿到可播放的 mp3 直链。

        ``source`` 留空就是走服务器默认的十层回退链路；填 ``mp3api`` 才是
        强制走外部源（油管），对应用户说「油管的 XX」。
        """
        url = self._url("/stream_pcm", song=song, singer=artist, source=source)
        data = _get_json(url, RESOLVE_TIMEOUT_S)
        if not isinstance(data, dict):
            raise MusicServerError("点歌接口返回格式不对")
        audio = str(data.get("audio_full_url") or data.get("audio_url") or "").strip()
        return Resolved(
            song=Song(
                title=str(data.get("title") or song).strip(),
                artist=str(data.get("artist") or artist).strip(),
                source=source,
            ),
            audio_url=audio,
            lyric_url=str(data.get("lyric_url") or "").strip(),
            duration=int(data.get("duration") or 0),
        )

    def search(self, query: str = "", artist: str = "", limit: int = 10) -> list[Song]:
        """搜索：歌名可空（只按歌手搜），返回候选。"""
        url = self._url(
            "/api/search", query=query, artist=artist, limit=str(max(1, min(limit, 50)))
        )
        data = _get_json(url, SEARCH_TIMEOUT_S)
        if not isinstance(data, list):
            return []
        out: list[Song] = []
        for it in data:
            if not isinstance(it, dict):
                continue
            title = str(it.get("title") or "").strip()
            if not title:
                continue
            out.append(
                Song(
                    title=title,
                    artist=str(it.get("artist") or "").strip(),
                    source=str(it.get("source") or "").strip(),
                )
            )
        return out


class MusicPlayer:
    """播放队列。音乐和 TTS 共用同一个音频后端，所以只允许一路在响。

    线程模型：一个后台线程按队列顺序「解析 → 解码 → 写后端」。
    ``stop()`` 置位后线程自己退出并关掉后端，不会留下野进程。
    """

    def __init__(self, backend: Any, client: MusicClient) -> None:
        self.backend = backend
        self.client = client
        self._queue: list[Song] = []
        # 当前这首在队列里的下标；-1 表示还没开始
        self._index = -1
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._skip = threading.Event()
        self._thread: threading.Thread | None = None
        self._current: Song | None = None
        self._started_at = 0.0
        # 正在跑的 ffmpeg：stop()/pause() 要靠它把阻塞在 read() 里的线程叫醒
        self._proc: subprocess.Popen | None = None
        # 让出过喇叭（用户喊我说话）但队列还在：说完了要能接着放
        self._paused = False
        self._on_change: Callable[[str], None] | None = None

    # ------------------------------------------------------------------ 状态

    @property
    def is_playing(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    @property
    def is_paused(self) -> bool:
        """队列还在、只是让出了喇叭。"""
        return self._paused and not self.is_playing

    @property
    def is_active(self) -> bool:
        """正在放，或者暂停着等说话说完。"""
        return self.is_playing or self.is_paused

    @property
    def current(self) -> Song | None:
        with self._lock:
            return self._current

    def set_on_change(self, fn: Callable[[str], None] | None) -> None:
        self._on_change = fn

    def _emit(self, text: str) -> None:
        fn = self._on_change
        if fn is None:
            return
        try:
            fn(text)
        except Exception as exc:  # 回调出错不能把播放线程带崩
            _LOG.warning("音乐回调出错: %s", exc)

    def status(self) -> str:
        with self._lock:
            cur = self._current
            total = len(self._queue)
            idx = self._index + 1
        if cur is None or not self.is_active:
            return "当前没有在放音乐"
        if self.is_paused:
            return f"已暂停：{cur.label()}（队列第 {idx}/{total} 首）"
        return f"正在播放：{cur.label()}（队列第 {idx}/{total} 首）"

    # ------------------------------------------------------------------ 控制

    def play(self, songs: list[Song]) -> bool:
        """把队列换成 ``songs`` 并从第一首开始放。"""
        if not songs:
            return False
        self.stop()
        with self._lock:
            self._queue = list(songs)
            self._index = 0
        return self._spawn()

    def resume(self) -> bool:
        """暂停之后接着放（当前这首从头再来，我们没有做 seek）。"""
        if self.is_playing:
            return True
        with self._lock:
            if not self._queue or self._index < 0 or self._index >= len(self._queue):
                self._paused = False
                return False
        self._paused = False
        _LOG.info("音乐继续播放")
        return self._spawn()

    def pause(self) -> None:
        """让出喇叭给对话，队列和位置留着。幂等。"""
        if not self.is_playing:
            return
        self._paused = True
        self._halt()
        _LOG.info("音乐已暂停，等这轮说完再放")

    def _spawn(self) -> bool:
        self._stop.clear()
        self._skip.clear()
        t = threading.Thread(target=self._run, name="music-play", daemon=True)
        self._thread = t
        t.start()
        return True

    def _halt(self) -> None:
        """停掉播放线程并放掉声卡。队列留不留由调用方决定。"""
        self._stop.set()
        self._skip.set()
        t, self._thread = self._thread, None
        # 线程多半阻塞在 ffmpeg 的 stdout.read() 上，光置位它醒不过来，先把进程杀了
        with self._lock:
            proc, self._proc = self._proc, None
        if proc is not None:
            self._kill(proc)
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=3.0)
        # 线程可能卡在等网络：声卡得我们自己收回来，不然下一句 TTS 抢不到
        try:
            self.backend.abort_output()
        except Exception as exc:
            _LOG.warning("收回声卡出错: %s", exc)

    def stop(self) -> None:
        """停掉播放、丢掉队列。幂等。"""
        self._paused = False
        self._halt()
        with self._lock:
            self._current = None
            self._queue = []
            self._index = -1
        self._stop.clear()
        self._skip.clear()

    def next(self) -> bool:
        """切到下一首。已经在最后一首就返回 False，当前这首继续放。"""
        with self._lock:
            if not self._queue or self._index + 1 >= len(self._queue):
                return False
            self._index += 1
        self._skip.set()
        return True

    def previous(self) -> bool:
        """回到上一首。已经是第一首就返回 False。"""
        with self._lock:
            if self._index <= 0:
                return False
            self._index -= 1
        self._skip.set()
        return True

    # ------------------------------------------------------------------ 线程

    def _run(self) -> None:
        try:
            self._loop()
        except Exception as exc:
            _LOG.warning("音乐播放线程异常: %s", exc)
        finally:
            # 被 stop()/pause() 掐掉的不算「播完」：暂停时还要留着当前这首，
            # 状态查询和续播都得靠它。
            if not self._stop.is_set():
                with self._lock:
                    self._current = None
                self._emit("音乐播完了")
            try:
                self.backend.close_output()
            except Exception:
                pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                if self._index >= len(self._queue):
                    return
                song = self._queue[self._index]
            self._skip.clear()
            self._play_one(song)
            with self._lock:
                # next()/previous() 已经把下标改好了；自然播完才往后走一格
                if not self._skip.is_set():
                    self._index += 1

    def _play_one(self, song: Song) -> None:
        try:
            res = self.client.resolve(song.title, song.artist, song.source)
        except MusicServerError as exc:
            _LOG.warning("点歌失败 %s: %s", song.label(), exc)
            self._emit(f"《{song.title}》没找到")
            return
        if not res.ok:
            _LOG.warning("点歌无结果: %s", song.label())
            self._emit(f"《{song.title}》没找到")
            return

        with self._lock:
            self._current = res.song
            self._started_at = time.time()
        _LOG.info("开始播放: %s <- %s", res.song.label(), res.audio_url)
        self._emit(f"正在播放：{res.song.label()}")

        if self._stop.is_set() or self._skip.is_set():
            return

        proc = self._spawn_decoder(res.audio_url)
        if proc is None:
            self._emit(f"《{song.title}》解码起不来")
            return
        with self._lock:
            self._proc = proc

        opened = False
        try:
            while not self._stop.is_set() and not self._skip.is_set():
                chunk = proc.stdout.read(CHUNK_SAMPLES * 2) if proc.stdout else b""
                if len(chunk) < 2:
                    break
                pcm = np.frombuffer(chunk, dtype=np.int16)
                if pcm.size == 0:
                    continue
                if not opened:
                    if not self.backend.open_output(PCM_RATE):
                        _LOG.warning("声卡打不开，放弃播放")
                        return
                    opened = True
                self.backend.write(pcm)
        finally:
            with self._lock:
                if self._proc is proc:
                    self._proc = None
            self._kill(proc)
            if opened:
                try:
                    if self._stop.is_set() or self._skip.is_set():
                        # 被叫停：立刻收声，别把尾巴放完才让位
                        self.backend.abort_output()
                    else:
                        # 放完缓冲再关，不然最后一句会被吃掉
                        self.backend.drain_output(timeout=2.0)
                except Exception as exc:
                    _LOG.warning("收尾出错: %s", exc)

    def _spawn_decoder(self, url: str) -> subprocess.Popen | None:
        """ffmpeg 把 mp3 流解成 24k 单声道 s16le。直接流式，不落盘。"""
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-reconnect",
            "1",
            "-reconnect_streamed",
            "1",
            "-reconnect_delay_max",
            "5",
            "-i",
            url,
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            str(PCM_RATE),
            "-",
        ]
        try:
            return subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=CHUNK_SAMPLES * 2 * 4,
            )
        except (OSError, FileNotFoundError) as exc:
            _LOG.warning("ffmpeg 起不来: %s", exc)
            return None

    @staticmethod
    def _kill(proc: subprocess.Popen) -> None:
        """先杀进程再关管道：反过来会让阻塞在 read() 里的线程拿到脏数据。"""
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            if proc.stdout:
                proc.stdout.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass


def ffmpeg_available() -> bool:
    try:
        r = subprocess.run(
            ["ffmpeg", "-version"], capture_output=True, timeout=5.0, check=False
        )
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
