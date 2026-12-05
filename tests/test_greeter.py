"""唤醒应答音（``greeter.py``）的行为测试。

重点是三个容易出错的地方：
- 播完必须回调，且只回调一次（否则 ``_wake_listen`` 会一直等，或者开两次麦）；
- ``stop()`` 之后回调不能再触发（用户打断时不能让上一轮的回调把状态改乱）；
- 连播不能连着同一句（听感上像卡住）。
"""

from __future__ import annotations

import threading
import time
import unittest
from pathlib import Path

import numpy as np

from xiaozhi_linux.audio_backends import NullBackend
from xiaozhi_linux.greeter import COUNT, Greeter, _decode

GREET_DIR = Path(__file__).resolve().parent.parent / "models" / "greet"


class Probe(NullBackend):
    """记下写了多少样本、drain 了几次。"""

    def __init__(self, delay: float = 0.0) -> None:
        super().__init__()
        self.written = 0
        self.drains = 0
        self.delay = delay

    def write(self, pcm: np.ndarray) -> None:
        self.written += int(pcm.size)
        if self.delay:
            time.sleep(self.delay)

    def drain_output(self, timeout: float = 2.5) -> None:
        self.drains += 1


class TestDecode(unittest.TestCase):
    def test_all_clips_decode(self):
        for i in range(1, COUNT + 1):
            with self.subTest(index=i):
                pcm = _decode(GREET_DIR / f"greet{i}.wav")
                self.assertIsNotNone(pcm)
                self.assertEqual(pcm.dtype, np.int16)
                self.assertGreater(pcm.size, 0)

    def test_missing_file_returns_none(self):
        self.assertIsNone(_decode(GREET_DIR / "nope.wav"))


class TestGreeter(unittest.TestCase):
    def setUp(self):
        self.backend = Probe()
        self.greeter = Greeter(self.backend, GREET_DIR)

    def test_available_with_models(self):
        self.assertTrue(self.greeter.available)
        self.assertEqual(len(self.greeter._clips), COUNT)

    def test_callback_fires_once_after_play(self):
        calls = []
        done = threading.Event()

        def on_done():
            calls.append(1)
            done.set()

        self.greeter.play(on_done)
        self.assertTrue(done.wait(5), "播完没回调")
        time.sleep(0.2)
        self.assertEqual(len(calls), 1, "回调触发了不止一次")

    def test_writes_all_samples_and_drains(self):
        """播的那一条要整条写完，并且走 drain（不然尾巴被掐）。"""
        done = threading.Event()
        self.greeter.play(done.set)
        self.assertTrue(done.wait(5))
        played = self.greeter._clips[self.greeter._last]
        self.assertEqual(self.backend.written, played.size)
        self.assertEqual(self.backend.drains, 1)

    def test_stop_cancels_callback(self):
        """播放中 stop：回调不该触发。

        NullBackend 写得太快，线程可能已经跑完才轮到 stop，
        所以把写放慢，保证 stop 打在播放中途。
        """
        slow = Probe(delay=0.05)
        g = Greeter(slow, GREET_DIR)
        done = threading.Event()
        g.play(done.set)
        g.stop()
        time.sleep(0.8)
        self.assertFalse(done.is_set(), "stop 之后回调不该触发")

    def test_no_consecutive_repeats(self):
        picks = []
        for _ in range(8):
            done = threading.Event()
            self.greeter.play(done.set)
            self.assertTrue(done.wait(5))
            picks.append(self.greeter._last)
        for a, b in zip(picks, picks[1:]):
            self.assertNotEqual(a, b, f"连着两次播了同一条: {picks}")

    def test_all_clips_get_used(self):
        seen = set()
        for _ in range(COUNT * 3):
            done = threading.Event()
            self.greeter.play(done.set)
            self.assertTrue(done.wait(5))
            seen.add(self.greeter._last)
        self.assertEqual(len(seen), COUNT, "有应答音从没被播过")

    def test_no_models_still_calls_back(self):
        """缺 wav 不能把开麦卡住 —— 回调照常触发。"""
        g = Greeter(Probe(), Path("/nonexistent-dir"))
        self.assertFalse(g.available)
        done = threading.Event()
        g.play(done.set)
        self.assertTrue(done.wait(2), "缺模型时没回调，会把开麦卡死")

    def test_shutdown_is_safe(self):
        self.greeter.play(lambda: None)
        self.greeter.shutdown()  # 不该抛
        self.greeter.shutdown()


if __name__ == "__main__":
    unittest.main()
