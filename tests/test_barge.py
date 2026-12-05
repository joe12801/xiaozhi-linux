"""打断判定器测试。

重点验三件事：
1. 安静环境里，人声能被打断；
2. TTS 句间的换气（100~300 ms）不会被当成用户开口——这是 Android 版修过的自问自答 bug；
3. 喇叭一直在响的时候，必须明显盖过回声才算插话。
"""

from __future__ import annotations

import unittest

import numpy as np

from xiaozhi_linux.barge import FRAME, RATE, Judge, Sensitivity, dbfs


def _tone(frames: int, amp: float, freq: float = 200.0) -> list[float]:
    """生成若干帧的固定电平（dBFS 近似）。"""
    n = FRAME * frames
    t = np.arange(n) / RATE
    sig = (np.sin(2 * np.pi * freq * t) * amp * 32768).astype(np.int16)
    out = []
    for i in range(frames):
        chunk = sig[i * FRAME : (i + 1) * FRAME]
        out.append(dbfs(chunk))
    return out


def _silence(frames: int, amp: float = 0.0005) -> list[float]:
    return _tone(frames, amp)


class DbfsTest(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(dbfs(np.zeros(0, dtype=np.int16)), -120.0)

    def test_full_scale(self):
        # 满幅正弦的 RMS 是 -3 dB
        t = np.arange(FRAME) / RATE
        sig = (np.sin(2 * np.pi * 1000 * t) * 32767).astype(np.int16)
        self.assertAlmostEqual(dbfs(sig), -3.0, delta=0.2)

    def test_silence(self):
        self.assertEqual(dbfs(np.zeros(FRAME, dtype=np.int16)), -120.0)


class JudgeTest(unittest.TestCase):
    def test_voice_after_quiet_triggers(self):
        """安静一段之后有人说话，应该命中。"""
        j = Judge(Sensitivity.MID)
        hit = False
        for db in _silence(60):  # 1.2 秒安静，让底噪和门限稳下来
            hit = j.feed(db) or hit
        for db in _tone(30, 0.1):  # 明显的人声
            if j.feed(db):
                hit = True
                break
        self.assertTrue(hit, f"应该命中，实际没命中（{j.describe()}）")

    def test_pure_silence_never_triggers(self):
        j = Judge(Sensitivity.MID)
        for db in _silence(300):
            self.assertFalse(j.feed(db), f"静音不该命中（{j.describe()}）")

    def test_tts_breath_gap_does_not_trigger(self):
        """TTS 句间的换气（100~300 ms）不该被当成用户开口。

        这是 Android 版修过的 bug：只要有一帧安静就置 quiet，
        下一句起音立刻顶过门限 → 判成插话 → 自己掐自己 → 自问自答。
        """
        j = Judge(Sensitivity.MID)
        j.arm()  # 云端开始念了
        hit = False
        for db in _tone(40, 0.05):  # 第一句 TTS 在响
            hit = j.feed(db) or hit
        for db in _silence(10):  # 200 ms 换气
            hit = j.feed(db) or hit
        for db in _tone(40, 0.05):  # 第二句起音
            hit = j.feed(db) or hit
        self.assertFalse(hit, f"换气不该触发打断（{j.describe()}）")

    def test_loud_voice_over_tts_triggers(self):
        """喇叭还在响的时候，明显盖过回声的近场人声应该能掐。"""
        j = Judge(Sensitivity.LOW)
        j.arm()
        hit = False
        for db in _tone(120, 0.02):  # 2.4 秒 TTS 回声
            hit = j.feed(db) or hit
        for db in _tone(60, 0.5):  # 大声插话
            if j.feed(db):
                hit = True
                break
        self.assertTrue(hit, f"大声插话应该命中（{j.describe()}）")

    def test_disarm_blocks_detection(self):
        """刚说完 / 刚开麦那段时间不该判。"""
        j = Judge(Sensitivity.HIGH)
        for db in _silence(60):
            j.feed(db)
        j.disarm(700)  # 按住 700 ms
        hit = False
        for db in _tone(20, 0.3):  # 400 ms 的人声，全在按住期内
            hit = j.feed(db) or hit
        self.assertFalse(hit, "按住期内不该命中")

    def test_threshold_is_capped(self):
        """门限不该抬到 -26 dB 以上，否则正常说话都过不去。"""
        j = Judge(Sensitivity.MID)
        for db in _tone(200, 0.5):  # 一直很吵
            j.feed(db)
        self.assertLessEqual(j.threshold, -26.0 + 1e-9)

    def test_sensitivity_levels(self):
        """三档灵敏度：灵敏的 hold 帧数更少。"""
        self.assertLess(Sensitivity.HIGH.hold_frames, Sensitivity.MID.hold_frames)
        self.assertLess(Sensitivity.MID.hold_frames, Sensitivity.LOW.hold_frames)
        self.assertEqual(Sensitivity.of(0), Sensitivity.HIGH)
        self.assertEqual(Sensitivity.of(2), Sensitivity.LOW)
        self.assertEqual(Sensitivity.of(1), Sensitivity.MID)
        self.assertEqual(Sensitivity.of(99), Sensitivity.MID)

    def test_sensitive_triggers_earlier_than_dull(self):
        """同样的人声，灵敏档应该比迟钝档更早命中。"""
        results = {}
        for sens in (Sensitivity.HIGH, Sensitivity.LOW):
            j = Judge(sens)
            for db in _silence(60):
                j.feed(db)
            for i, db in enumerate(_tone(40, 0.05)):
                if j.feed(db):
                    results[sens] = i
                    break
        self.assertIn(Sensitivity.HIGH, results)
        self.assertIn(Sensitivity.LOW, results)
        self.assertLessEqual(results[Sensitivity.HIGH], results[Sensitivity.LOW])


if __name__ == "__main__":
    unittest.main()
