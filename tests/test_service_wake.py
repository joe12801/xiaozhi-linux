"""音乐播放期间，待命唤醒必须一直在线。

线上踩过的坑：用户点完歌，音乐在放，喊「天猫精灵」完全没反应，日志里整整 68 秒
没有任何唤醒词监听。根因是打断用的那一路 KwsDetector 和待命唤醒共用 ``_kws``
字段，``_stop_barge_watch()`` 只收人声判定器 ``_vad``，关键词那一路残留占位，
``_start_wake()`` 看到 ``_kws is not None`` 就直接 return——待命唤醒永远起不来。

这里把它钉死：
- 打断那一路单独一个字段，收打断时两路都收；
- 音乐开播就把打断监听收掉，麦克风让给待命唤醒；
- 打断那一路若在待命状态下命中，按正常唤醒处理，不许静默丢弃。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xiaozhi_linux import log  # noqa: E402
from xiaozhi_linux.config import Prefs  # noqa: E402
from xiaozhi_linux.service import AssistantService, State  # noqa: E402

log.setup("WARNING")


class FakeMusic:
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


class FakeDetector:
    """只记 start/stop 的假检测器。"""

    def __init__(self, name: str = "kws") -> None:
        self.name = name
        self.started = False
        self.stopped = False

    def start(self) -> bool:
        self.started = True
        return True

    def stop(self) -> None:
        self.stopped = True

    @property
    def is_running(self) -> bool:
        return self.started and not self.stopped


def _service(tmp: str, music: FakeMusic) -> AssistantService:
    prefs = Prefs(str(Path(tmp) / "config.json"))
    prefs.audio_backend = "null"
    svc = AssistantService(prefs, on_event=lambda *_a: None)
    svc.music = music  # type: ignore[assignment]
    return svc


class FakeClient:
    is_ready = True


class BargeKwsIsSeparateTest(unittest.TestCase):
    def test_stop_barge_watch_clears_keyword_detector(self) -> None:
        """核心回归：收打断监听必须把关键词那一路也收掉。"""
        with tempfile.TemporaryDirectory() as tmp:
            svc = _service(tmp, FakeMusic())
            svc._barge_kws = FakeDetector("barge")  # type: ignore[assignment]

            svc._stop_barge_watch()

            self.assertIsNone(svc._barge_kws, "打断用的 KWS 没被收掉，会占着待命唤醒的位置")

    def test_barge_detector_does_not_occupy_wake_slot(self) -> None:
        """打断那一路还挂着时，待命唤醒照样要能起来（先把它收掉）。"""
        from xiaozhi_linux import service as svc_mod

        with tempfile.TemporaryDirectory() as tmp:
            svc = _service(tmp, FakeMusic())
            svc._set_state(State.READY, "待命")
            svc.client = FakeClient()  # type: ignore[assignment]
            barge = FakeDetector("barge")
            svc._barge_kws = barge  # type: ignore[assignment]

            made: list[FakeDetector] = []

            class _FakeKws(FakeDetector):
                def __init__(self, *_a, **_kw) -> None:
                    super().__init__("wake")
                    made.append(self)

            with mock.patch.object(svc_mod, "KwsDetector", _FakeKws):
                svc._start_wake()

            self.assertTrue(barge.stopped, "待命唤醒开麦前应先把打断那一路收掉")
            self.assertIsNone(svc._barge_kws)
            self.assertIsNotNone(svc._kws, "待命唤醒必须真的起来")
            self.assertEqual(len(made), 1)

    def test_wake_slot_stays_clean_after_barge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = _service(tmp, FakeMusic())
            svc._kws = FakeDetector("wake")  # type: ignore[assignment]
            svc._barge_kws = FakeDetector("barge")  # type: ignore[assignment]

            svc._stop_barge_watch()

            self.assertIsNotNone(svc._kws, "收打断不该把待命唤醒那一路也收掉")
            self.assertIsNone(svc._barge_kws)


class MusicFreesMicForWakeTest(unittest.TestCase):
    def test_music_start_stops_barge_watch(self) -> None:
        """音乐开播：打断那一路要收掉，麦克风让给待命唤醒。"""
        with tempfile.TemporaryDirectory() as tmp:
            svc = _service(tmp, FakeMusic())
            d = FakeDetector("barge")
            svc._barge_kws = d  # type: ignore[assignment]

            svc._music_starting()

            self.assertIsNone(svc._barge_kws)
            self.assertTrue(d.stopped)

    def test_muted_tts_end_schedules_wake(self) -> None:
        """静音那句收尾后必须真的把待命唤醒排上。"""
        with tempfile.TemporaryDirectory() as tmp:
            music = FakeMusic(playing=True)
            svc = _service(tmp, music)
            svc._set_state(State.THINKING, "在想")
            svc.on_tts_start(24_000)
            self.assertTrue(svc._tts_muted)

            svc.on_tts_stop()

            self.assertIsNone(svc._barge_kws, "收尾后打断那一路不能残留")
            self.assertIsNone(svc._kws)


class BargeWordInReadyIsWakeTest(unittest.TestCase):
    def test_barge_word_while_ready_is_treated_as_wake(self) -> None:
        """竞态：打断检测器起来后状态已回待命，命中要按唤醒处理，不能丢。"""
        import asyncio

        with tempfile.TemporaryDirectory() as tmp:
            music = FakeMusic(playing=True)
            svc = _service(tmp, music)
            svc._set_state(State.READY, "待命")
            svc._barge_kws = FakeDetector("barge")  # type: ignore[assignment]

            seen: list[str] = []

            async def _fake_wake(keyword: str) -> None:
                seen.append(keyword)

            svc._on_wake_word = _fake_wake  # type: ignore[method-assign]
            asyncio.run(svc._on_barge_word("天猫精灵"))

            self.assertEqual(seen, ["天猫精灵"], "待命状态下的打断命中被静默丢弃了")

    def test_barge_word_while_speaking_still_barges(self) -> None:
        import asyncio

        with tempfile.TemporaryDirectory() as tmp:
            svc = _service(tmp, FakeMusic())
            svc._set_state(State.SPEAKING, "在说")
            svc._barge_kws = FakeDetector("barge")  # type: ignore[assignment]

            barged: list[int] = []

            async def _fake_barge() -> None:
                barged.append(1)

            svc._barge_in = _fake_barge  # type: ignore[method-assign]
            asyncio.run(svc._on_barge_word("天猫精灵"))

            self.assertEqual(barged, [1], "播报中喊唤醒词应该走打断")


if __name__ == "__main__":
    unittest.main()
