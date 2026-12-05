"""音乐模块的离线测试：不碰声卡、不连服务器。"""

from __future__ import annotations

import json
import threading
import unittest
from unittest import mock

import numpy as np

from xiaozhi_linux.music import (
    MusicClient,
    MusicPlayer,
    MusicServerError,
    Resolved,
    Song,
    _get_json,
)


class FakeBackend:
    """记录播放行为的假后端。"""

    def __init__(self, open_ok: bool = True) -> None:
        self.open_ok = open_ok
        self.opened_rate = 0
        self.written: list[np.ndarray] = []
        self.aborted = 0
        self.closed = 0
        self.drained = 0
        self._lock = threading.Lock()

    def open_output(self, rate: int) -> bool:
        if not self.open_ok:
            return False
        self.opened_rate = rate
        return True

    def write(self, pcm: np.ndarray) -> None:
        with self._lock:
            self.written.append(np.array(pcm, copy=True))

    def drain_output(self, timeout: float = 2.5) -> None:
        self.drained += 1

    def abort_output(self) -> None:
        self.aborted += 1

    def close_output(self) -> None:
        self.closed += 1


class TestMusicClient(unittest.TestCase):
    def test_url_drops_empty_params(self) -> None:
        c = MusicClient("http://x:2233/")
        self.assertEqual(c.base_url, "http://x:2233")
        self.assertEqual(c._url("/healthz"), "http://x:2233/healthz")
        u = c._url("/stream_pcm", song="晴天", singer="", source="")
        self.assertIn("song=%E6%99%B4%E5%A4%A9", u)
        self.assertNotIn("singer=", u)
        self.assertNotIn("source=", u)

    def test_not_configured_when_blank(self) -> None:
        self.assertFalse(MusicClient("").configured)
        self.assertTrue(MusicClient("http://x").configured)

    def test_resolve_prefers_full_url(self) -> None:
        c = MusicClient("http://x:2233")
        payload = {
            "title": "晴天",
            "artist": "周杰伦",
            "audio_url": "http://x/a.mp3",
            "audio_full_url": "http://x/full.mp3",
            "lyric_url": "http://x/l.lrc",
            "duration": 269,
        }
        with mock.patch("xiaozhi_linux.music._get_json", return_value=payload):
            r = c.resolve("晴天", "周杰伦")
        self.assertTrue(r.ok)
        self.assertEqual(r.audio_url, "http://x/full.mp3")
        self.assertEqual(r.duration, 269)
        self.assertEqual(r.song.title, "晴天")

    def test_resolve_falls_back_to_audio_url(self) -> None:
        c = MusicClient("http://x:2233")
        with mock.patch(
            "xiaozhi_linux.music._get_json",
            return_value={"title": "x", "audio_url": "http://x/a.mp3"},
        ):
            r = c.resolve("x")
        self.assertEqual(r.audio_url, "http://x/a.mp3")

    def test_resolve_not_ok_without_url(self) -> None:
        c = MusicClient("http://x:2233")
        with mock.patch("xiaozhi_linux.music._get_json", return_value={"title": "x"}):
            r = c.resolve("x")
        self.assertFalse(r.ok)

    def test_resolve_rejects_non_dict(self) -> None:
        c = MusicClient("http://x:2233")
        with mock.patch("xiaozhi_linux.music._get_json", return_value=[1, 2]):
            with self.assertRaises(MusicServerError):
                c.resolve("x")

    def test_search_filters_blank_and_non_dict(self) -> None:
        c = MusicClient("http://x:2233")
        payload = [
            {"title": "晴天", "artist": "周杰伦", "source": "kuwo"},
            {"title": "  ", "artist": "x"},
            {"artist": "无题"},
            "不是字典",
            {"title": "稻香", "artist": "周杰伦"},
        ]
        with mock.patch("xiaozhi_linux.music._get_json", return_value=payload):
            songs = c.search(artist="周杰伦", limit=5)
        self.assertEqual([s.title for s in songs], ["晴天", "稻香"])
        self.assertEqual(songs[0].source, "kuwo")

    def test_search_handles_non_list(self) -> None:
        c = MusicClient("http://x:2233")
        with mock.patch("xiaozhi_linux.music._get_json", return_value={"err": 1}):
            self.assertEqual(c.search(artist="x"), [])

    def test_search_clamps_limit(self) -> None:
        c = MusicClient("http://x:2233")
        seen = {}

        def spy(url, timeout):
            seen["url"] = url
            return []

        with mock.patch("xiaozhi_linux.music._get_json", side_effect=spy):
            c.search(artist="x", limit=999)
        self.assertIn("limit=50", seen["url"])


class TestGetJson(unittest.TestCase):
    def test_bad_json_raises(self) -> None:
        resp = mock.MagicMock()
        resp.read.return_value = b"not json"
        resp.__enter__ = lambda s: s
        resp.__exit__ = lambda *a: False
        with mock.patch("urllib.request.urlopen", return_value=resp):
            with self.assertRaises(MusicServerError):
                _get_json("http://x", 1.0)


class TestMusicPlayer(unittest.TestCase):
    def _player(self, backend: FakeBackend | None = None) -> tuple[MusicPlayer, FakeBackend]:
        b = backend or FakeBackend()
        c = MusicClient("http://x:2233")
        return MusicPlayer(b, c), b

    def test_play_empty_queue_returns_false(self) -> None:
        p, _ = self._player()
        self.assertFalse(p.play([]))
        self.assertFalse(p.is_playing)

    def test_status_idle(self) -> None:
        p, _ = self._player()
        self.assertIn("没有", p.status())

    def test_stop_is_idempotent(self) -> None:
        p, b = self._player()
        p.stop()
        p.stop()
        self.assertGreaterEqual(b.aborted, 2)

    def test_next_without_queue(self) -> None:
        p, _ = self._player()
        self.assertFalse(p.next())
        self.assertFalse(p.previous())

    def test_next_respects_queue_end(self) -> None:
        p, _ = self._player()
        with p._lock:
            p._queue = [Song("a"), Song("b")]
            p._index = 1
        self.assertFalse(p.next())

    def test_previous_at_first(self) -> None:
        p, _ = self._player()
        with p._lock:
            p._queue = [Song("a"), Song("b")]
            p._index = 0
        self.assertFalse(p.previous())

    def test_previous_rewinds_one(self) -> None:
        """下标现在指向「正在放的那首」，上一首就是 -1。"""
        p, _ = self._player()
        with p._lock:
            p._queue = [Song("a"), Song("b"), Song("c")]
            p._index = 2
        self.assertTrue(p.previous())
        self.assertEqual(p._index, 1)

    def test_next_at_last_keeps_playing(self) -> None:
        """已经是最后一首：返回 False，但不能把当前这首掐掉。"""
        p, _ = self._player()
        with p._lock:
            p._queue = [Song("a"), Song("b")]
            p._index = 1
        self.assertFalse(p.next())
        self.assertFalse(p._skip.is_set())

    def test_pause_keeps_queue_and_resume_restarts(self) -> None:
        """让出喇叭给对话：队列和位置得留着，说完能接回去。"""
        p, _ = self._player()
        with p._lock:
            p._queue = [Song("a"), Song("b")]
            p._index = 1
            p._current = Song("a")
        p._paused = True
        self.assertTrue(p.is_paused)
        self.assertTrue(p.is_active)
        self.assertFalse(p.is_playing)
        self.assertIn("已暂停", p.status())
        with mock.patch.object(p.client, "resolve", side_effect=MusicServerError("连不上")):
            self.assertTrue(p.resume())
            if p._thread is not None:
                p._thread.join(timeout=3.0)
        self.assertFalse(p.is_paused)
        # 从暂停时的那一首（第 2 首）接着走，而不是从头再来
        self.assertEqual(p._index, 2)

    def test_pause_halts_playing_thread(self) -> None:
        p, _ = self._player()
        with mock.patch.object(p.client, "resolve", side_effect=MusicServerError("连不上")):
            p.play([Song("a"), Song("b")])
            p.pause()
        self.assertFalse(p.is_playing)
        self.assertEqual(len(p._queue), 2, "暂停不能把队列丢掉")
        self.assertGreaterEqual(p._index, 0)

    def test_resume_without_queue_is_noop(self) -> None:
        p, _ = self._player()
        self.assertFalse(p.resume())
        self.assertFalse(p.is_paused)

    def test_stop_clears_paused(self) -> None:
        p, _ = self._player()
        p._paused = True
        p.stop()
        self.assertFalse(p.is_paused)
        self.assertFalse(p.is_active)

    def test_next_works_while_paused(self) -> None:
        """用户喊我之后说「下一首」：暂停状态下也要能切。"""
        p, _ = self._player()
        with p._lock:
            p._queue = [Song("a"), Song("b")]
            p._index = 0
        p._paused = True
        self.assertTrue(p.next())
        self.assertEqual(p._index, 1)

    def test_halt_kills_decoder(self) -> None:
        """线程阻塞在 ffmpeg 的 read() 上：停的时候得先把进程杀掉。"""
        p, _ = self._player()
        proc = mock.MagicMock()
        proc.poll.return_value = None
        with p._lock:
            p._proc = proc
        p._halt()
        proc.kill.assert_called_once()
        self.assertIsNone(p._proc)

    def test_play_one_aborts_output_when_halted(self) -> None:
        """被叫停时不能 drain：不然音乐会拖着一截尾巴占住声卡。"""
        p, b = self._player()
        res = Resolved(song=Song("x"), audio_url="http://x/a.mp3")
        pcm = (np.ones(4800, dtype=np.int16) * 100).tobytes()
        proc = mock.MagicMock()
        proc.stdout.read.side_effect = [pcm, b""]
        proc.poll.return_value = 0
        p._stop.set()
        with mock.patch.object(p.client, "resolve", return_value=res), mock.patch.object(
            p, "_spawn_decoder", return_value=proc
        ):
            p._play_one(Song("x"))
        self.assertEqual(b.drained, 0)

    def test_play_one_skips_when_resolve_fails(self) -> None:
        p, b = self._player()
        events: list[str] = []
        p.set_on_change(events.append)
        with mock.patch.object(
            p.client, "resolve", side_effect=MusicServerError("连不上")
        ):
            p._play_one(Song("晴天", "周杰伦"))
        self.assertEqual(b.written, [])
        self.assertTrue(any("没找到" in e for e in events))

    def test_play_one_skips_when_no_url(self) -> None:
        p, b = self._player()
        events: list[str] = []
        p.set_on_change(events.append)
        with mock.patch.object(
            p.client, "resolve", return_value=Resolved(song=Song("x"), audio_url="")
        ):
            p._play_one(Song("x"))
        self.assertEqual(b.written, [])
        self.assertTrue(any("没找到" in e for e in events))

    def test_play_one_bails_when_output_wont_open(self) -> None:
        p, b = self._player(FakeBackend(open_ok=False))
        res = Resolved(song=Song("晴天"), audio_url="http://x/a.mp3")
        pcm = (np.ones(4800, dtype=np.int16) * 100).tobytes()
        proc = mock.MagicMock()
        proc.stdout.read.side_effect = [pcm, b""]
        proc.poll.return_value = 0
        with mock.patch.object(p.client, "resolve", return_value=res), mock.patch.object(
            p, "_spawn_decoder", return_value=proc
        ):
            p._play_one(Song("晴天"))
        self.assertEqual(b.written, [])

    def test_play_one_writes_decoded_audio(self) -> None:
        p, b = self._player()
        res = Resolved(song=Song("晴天", "周杰伦"), audio_url="http://x/a.mp3")
        pcm = (np.arange(4800, dtype=np.int16) % 1000).tobytes()
        proc = mock.MagicMock()
        proc.stdout.read.side_effect = [pcm, pcm, b""]
        proc.poll.return_value = 0
        with mock.patch.object(p.client, "resolve", return_value=res), mock.patch.object(
            p, "_spawn_decoder", return_value=proc
        ):
            p._play_one(Song("晴天", "周杰伦"))
        self.assertEqual(b.opened_rate, 24_000)
        self.assertEqual(len(b.written), 2)
        self.assertEqual(b.written[0].size, 4800)
        self.assertGreaterEqual(b.drained, 1)

    def test_play_one_ignores_odd_trailing_byte(self) -> None:
        """半个样本不能当成一帧喂给声卡。"""
        p, b = self._player()
        res = Resolved(song=Song("x"), audio_url="http://x/a.mp3")
        good = (np.ones(320, dtype=np.int16)).tobytes()
        proc = mock.MagicMock()
        proc.stdout.read.side_effect = [good, b"\x01", b""]
        proc.poll.return_value = 0
        with mock.patch.object(p.client, "resolve", return_value=res), mock.patch.object(
            p, "_spawn_decoder", return_value=proc
        ):
            p._play_one(Song("x"))
        self.assertEqual(len(b.written), 1)

    def test_spawn_decoder_missing_ffmpeg(self) -> None:
        p, _ = self._player()
        with mock.patch("subprocess.Popen", side_effect=FileNotFoundError("no ffmpeg")):
            self.assertIsNone(p._spawn_decoder("http://x/a.mp3"))

    def test_on_change_exception_does_not_crash(self) -> None:
        p, _ = self._player()

        def boom(_text: str) -> None:
            raise RuntimeError("回调炸了")

        p.set_on_change(boom)
        p._emit("x")  # 不应抛出

    def test_loop_emits_done(self) -> None:
        p, _ = self._player()
        events: list[str] = []
        p.set_on_change(events.append)
        p.play([Song("a")])
        if p._thread is not None:
            p._thread.join(timeout=3.0)
        self.assertTrue(any("播完" in e for e in events))


class TestSong(unittest.TestCase):
    def test_label(self) -> None:
        self.assertEqual(Song("晴天", "周杰伦").label(), "晴天 - 周杰伦")
        self.assertEqual(Song("晴天").label(), "晴天")


if __name__ == "__main__":
    unittest.main()
