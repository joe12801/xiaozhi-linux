"""Opus 编解码测试。

Opus 是有损编码，所以不验「完全相等」，验的是：
- 样本数对得上；
- 对齐延迟之后波形高度相关（延迟是 Opus 算法固有的 lookahead）；
- 采样率切换、变长包、空包这些边界不出错。
"""

from __future__ import annotations

import unittest

import numpy as np

from xiaozhi_linux.opus_codec import (
    FRAME_MS,
    FRAME_SAMPLES,
    INPUT_RATE,
    MAX_PACKET,
    OpusCodec,
    available,
)


def _speech_like(frames: int, seed: int = 7) -> np.ndarray:
    """基频 + 谐波 + 少量噪声，模拟浊音。"""
    rng = np.random.default_rng(seed)
    n = FRAME_SAMPLES * frames
    t = np.arange(n) / INPUT_RATE
    sig = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 25))
    sig = sig / np.max(np.abs(sig)) * 9000 + rng.standard_normal(n) * 120
    return sig.astype(np.int16)


@unittest.skipUnless(available(), "系统里没有 libopus")
class OpusCodecTest(unittest.TestCase):
    def setUp(self):
        self.codec = OpusCodec()

    def tearDown(self):
        self.codec.close()

    def test_constants(self):
        self.assertEqual(INPUT_RATE, 16_000)
        self.assertEqual(FRAME_MS, 20)
        self.assertEqual(FRAME_SAMPLES, 320)

    def test_encode_returns_bytes(self):
        pcm = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        packet = self.codec.encode(pcm)
        self.assertIsInstance(packet, bytes)
        self.assertGreater(len(packet), 0)
        self.assertLessEqual(len(packet), MAX_PACKET)

    def test_roundtrip_sample_count(self):
        pcm = _speech_like(20)
        frames = pcm.reshape(-1, FRAME_SAMPLES)
        out = np.concatenate([self.codec.decode(self.codec.encode(f), INPUT_RATE) for f in frames])
        self.assertEqual(out.shape[0], pcm.shape[0])

    def test_roundtrip_correlation_after_alignment(self):
        """对齐延迟之后，波形应该高度相关。"""
        pcm = _speech_like(60)
        frames = pcm.reshape(-1, FRAME_SAMPLES)
        dec = np.concatenate([self.codec.decode(self.codec.encode(f), INPUT_RATE) for f in frames])
        n = min(dec.shape[0], pcm.shape[0])
        a, b = dec[:n].astype(float), pcm[:n].astype(float)
        best = 0.0
        for lag in range(0, 400):
            m = n - lag
            if m < 2000:
                break
            r = float(np.corrcoef(a[lag:], b[:m])[0, 1])
            best = max(best, r)
        self.assertGreater(best, 0.7, f"对齐后相关系数只有 {best:.3f}")

    def test_decode_at_24k(self):
        """下行的 TTS 是 24 kHz，一帧应该解出 480 个样本。"""
        pcm = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        packet = self.codec.encode(pcm)
        out = self.codec.decode(packet, 24_000)
        self.assertEqual(out.shape[0], 480)

    def test_decode_packet_variable_length(self):
        pcm = _speech_like(1)
        packet = self.codec.encode(pcm)
        out = self.codec.decode_packet(packet, 24_000)
        self.assertGreater(out.shape[0], 0)

    def test_empty_packet(self):
        out = self.codec.decode(b"", INPUT_RATE)
        self.assertEqual(out.shape[0], 0)

    def test_short_packet_is_ignored(self):
        """客户端那边 <2 字节的包直接丢，这里也解不出东西。"""
        out = self.codec.decode(b"\x00", INPUT_RATE)
        self.assertEqual(out.shape[0], 0)

    def test_encode_empty(self):
        self.assertEqual(self.codec.encode(np.zeros(0, dtype=np.int16)), b"")

    def test_silence_packet_is_small(self):
        """静音帧应该被压得很小。"""
        packet = self.codec.encode(np.zeros(FRAME_SAMPLES, dtype=np.int16))
        self.assertLess(len(packet), 60)

    def test_voice_packet_is_larger_than_silence(self):
        voice = self.codec.encode(_speech_like(1))
        silence = self.codec.encode(np.zeros(FRAME_SAMPLES, dtype=np.int16))
        self.assertGreater(len(voice), len(silence))

    def test_encoder_rejects_2d(self):
        with self.assertRaises(ValueError):
            self.codec.encode(np.zeros((2, FRAME_SAMPLES), dtype=np.int16))

    def test_reset_decoder(self):
        pcm = _speech_like(5)
        frames = pcm.reshape(-1, FRAME_SAMPLES)
        self.codec.decode(self.codec.encode(frames[0]), INPUT_RATE)
        self.codec.reset_decoder()
        # 重置之后照样能解
        out = self.codec.decode(self.codec.encode(frames[0]), INPUT_RATE)
        self.assertEqual(out.shape[0], FRAME_SAMPLES)

    def test_sample_rate_switch(self):
        """采样率变了要重建解码器，不能崩。"""
        pcm = _speech_like(1)
        packet = self.codec.encode(pcm)
        self.assertEqual(self.codec.decode(packet, 16_000).shape[0], 320)
        self.assertEqual(self.codec.decode(packet, 24_000).shape[0], 480)
        self.assertEqual(self.codec.decode(packet, 16_000).shape[0], 320)

    def test_realtime_budget(self):
        """编码一帧必须远快于 20 ms，否则实时通话就爆了。"""
        import time

        frames = _speech_like(50).reshape(-1, FRAME_SAMPLES)
        t0 = time.monotonic()
        for f in frames:
            self.codec.encode(f)
        per_frame_ms = (time.monotonic() - t0) * 1000 / len(frames)
        self.assertLess(per_frame_ms, 5.0, f"每帧 {per_frame_ms:.2f}ms，太慢了")


if __name__ == "__main__":
    unittest.main()
