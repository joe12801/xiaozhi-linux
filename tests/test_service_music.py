"""音乐 vs 云端 TTS：设备自己的确认语不能把刚开的音乐掐掉。

线上踩过的坑：用户说「我想听周杰伦的晴天」→ 工具把歌放出来 → 云端补一句
「好的，正在播放《晴天》」→ ``on_tts_start`` 里的 ``_stop_music("云端要说话")``
把音乐停了。用户听到的就是「歌刚响一声就被它自己的回话打断」。

这里把它钉死：
- 音乐在放时，云端 TTS 整句静音丢弃，音乐不许停；
- 喊唤醒词是「暂停」不是「停」，这轮说完要能接回去；
- 音乐在放时不能自动接着开麦（麦克风会把歌录回去）。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from xiaozhi_linux import log  # noqa: E402
from xiaozhi_linux.config import Prefs  # noqa: E402
from xiaozhi_linux.service import AssistantService, State  # noqa: E402

log.setup("WARNING")


class FakeMusic:
    """只记动作的假播放器。"""

    def __init__(self, playing: bool = False, paused: bool = False) -> None:
        self.playing = playing
        self.paused = paused
        self.calls: list[str] = []

    @property
    def is_playing(self) -> bool:
        return self.playing

    @property
    def is_paused(self) -> bool:
        return self.paused and not self.playing

    @property
    def is_active(self) -> bool:
        return self.playing or self.is_paused

    def pause(self) -> None:
        self.calls.append("pause")
        self.playing = False
        self.paused = True

    def resume(self) -> bool:
        self.calls.append("resume")
        self.paused = False
        self.playing = True
        return True

    def stop(self) -> None:
        self.calls.append("stop")
        self.playing = False
        self.paused = False

    def status(self) -> str:
        return "fake"


def _service(tmp: str, music: FakeMusic) -> AssistantService:
    prefs = Prefs(str(Path(tmp) / "config.json"))
    prefs.audio_backend = "null"
    svc = AssistantService(prefs, on_event=lambda *_a: None)
    svc.music = music  # type: ignore[assignment]
    return svc


class MusicWinsOverCloudTtsTest(unittest.TestCase):
    def test_cloud_tts_does_not_kill_music(self) -> None:
        """核心回归：确认语到了，音乐必须还在放。"""
        with tempfile.TemporaryDirectory() as tmp:
            music = FakeMusic(playing=True)
            svc = _service(tmp, music)
            svc._set_state(State.THINKING, "在想")

            svc.on_tts_start(24_000)
            self.assertNotIn("stop", music.calls, "云端一开口就把音乐停了")
            self.assertTrue(music.playing)
            self.assertTrue(svc._tts_muted)
            self.assertFalse(svc.player.is_started, "静音的句子不该去抢声卡")
            self.assertIsNot(svc.state, State.SPEAKING)

            svc.on_tts_audio(np.zeros(480, dtype=np.int16))
            svc.on_tts_stop()
            self.assertTrue(music.playing, "整句 TTS 结束后音乐还得在放")
            self.assertFalse(svc._tts_muted)
            self.assertIs(svc.state, State.READY)

    def test_muted_tts_does_not_reopen_mic(self) -> None:
        """静音那句收尾后不能接着开麦：麦克风会把歌录回云端。"""
        with tempfile.TemporaryDirectory() as tmp:
            music = FakeMusic(playing=True)
            svc = _service(tmp, music)
            svc._set_state(State.THINKING, "在想")
            svc._session_until = 1e18  # 会话窗口开着
            svc.on_tts_start(24_000)
            svc.on_tts_stop()
            self.assertEqual(svc._session_until, 0.0)
            self.assertFalse(svc._listening)

    def test_tts_plays_normally_when_no_music(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            music = FakeMusic()
            svc = _service(tmp, music)
            svc._set_state(State.THINKING, "在想")
            svc.on_tts_start(24_000)
            self.assertFalse(svc._tts_muted)
            self.assertIs(svc.state, State.SPEAKING)
            self.assertEqual(music.calls, [])


class WakeWordPausesMusicTest(unittest.TestCase):
    def test_wake_pauses_instead_of_stopping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            music = FakeMusic(playing=True)
            svc = _service(tmp, music)
            svc._pause_music("唤醒词")
            self.assertEqual(music.calls, ["pause"])
            self.assertTrue(music.is_paused)

    def test_music_resumes_after_turn(self) -> None:
        """这轮说完：音乐接回去，并且不再自动开麦。"""
        with tempfile.TemporaryDirectory() as tmp:
            music = FakeMusic(paused=True)
            svc = _service(tmp, music)
            svc._set_state(State.SPEAKING, "在说")
            svc._session_until = 1e18
            svc.on_tts_stop()
            self.assertIn("resume", music.calls)
            self.assertTrue(music.playing)
            self.assertEqual(svc._session_until, 0.0)

    def test_explicit_stop_is_not_resumed(self) -> None:
        """用户说「别放了」：队列没了就不能自己接回去。"""
        with tempfile.TemporaryDirectory() as tmp:
            music = FakeMusic()
            svc = _service(tmp, music)
            svc._set_state(State.SPEAKING, "在说")
            svc.on_tts_stop()
            self.assertNotIn("resume", music.calls)

    def test_notify_skipped_while_music_plays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            music = FakeMusic(playing=True)
            svc = _service(tmp, music)
            svc._set_state(State.READY, "待命")
            svc.on_notify("http://x/a.mp3", [(0, "提醒")])
            self.assertFalse(svc._notifying)


if __name__ == "__main__":
    unittest.main()
