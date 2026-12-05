"""唤醒词表测试。

换唤醒词不用重训模型，靠的是把中文换成带调拼音写进 keywords.txt。
所以这块要验：合法拼音能落盘、非法拼音整串退回默认、token 校验真的起作用。
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from xiaozhi_linux.wake_words import DEFAULT, PRESETS, install, label_of, pinyin_of

MODELS = Path(__file__).resolve().parent.parent / "models" / "kws"


class WakeWordsTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        if (MODELS / "tokens.txt").exists():
            shutil.copy(MODELS / "tokens.txt", self.dir / "tokens.txt")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_default(self):
        self.assertEqual(DEFAULT, "小智小智")

    def test_presets_have_pinyin(self):
        for p in PRESETS:
            with self.subTest(label=p.label):
                self.assertTrue(p.pinyin)
                self.assertTrue(p.label)

    def test_pinyin_of_preset(self):
        self.assertEqual(pinyin_of("小智小智"), "x iǎo zh ì x iǎo zh ì")
        self.assertEqual(pinyin_of("天猫精灵"), "t iān m āo j īng l íng")
        self.assertEqual(pinyin_of("  小智  "), "x iǎo zh ì")

    def test_pinyin_of_custom_passes_through(self):
        # 认不出就当用户自己填了一串拼音
        self.assertEqual(pinyin_of("n ǐ h ǎo"), "n ǐ h ǎo")

    def test_label_of_blank_falls_back(self):
        self.assertEqual(label_of(""), DEFAULT)
        self.assertEqual(label_of("   "), DEFAULT)
        self.assertEqual(label_of("小智"), "小智")

    @unittest.skipUnless((MODELS / "tokens.txt").exists(), "缺 tokens.txt")
    def test_install_preset(self):
        line = install(self.dir, "天猫精灵")
        self.assertIn("t iān m āo j īng l íng", line)
        self.assertTrue(line.endswith("@天猫精灵"))
        self.assertEqual((self.dir / "keywords.txt").read_text(encoding="utf-8").strip(), line)

    @unittest.skipUnless((MODELS / "tokens.txt").exists(), "缺 tokens.txt")
    def test_all_presets_are_valid(self):
        """预置词的每个 token 都必须在词表里，否则 sherpa 会直接 abort。"""
        for p in PRESETS:
            with self.subTest(label=p.label):
                line = install(self.dir, p.label)
                self.assertIn(p.pinyin, line, f"{p.label} 的拼音被退回了")

    @unittest.skipUnless((MODELS / "tokens.txt").exists(), "缺 tokens.txt")
    def test_invalid_pinyin_falls_back(self):
        """有 token 不在词表里就整串退回默认词。"""
        for bad in ("xiao zhi", "x iao zhi", "hello world", "zzz"):
            with self.subTest(bad=bad):
                line = install(self.dir, bad)
                self.assertIn("x iǎo zh ì x iǎo zh ì", line)
                self.assertTrue(line.endswith(f"@{DEFAULT}"))

    @unittest.skipUnless((MODELS / "tokens.txt").exists(), "缺 tokens.txt")
    def test_blank_falls_back(self):
        self.assertIn("x iǎo zh ì x iǎo zh ì", install(self.dir, ""))

    @unittest.skipUnless((MODELS / "tokens.txt").exists(), "缺 tokens.txt")
    def test_custom_valid_pinyin_accepted(self):
        line = install(self.dir, "x iǎo zh ì")
        self.assertEqual(line, "x iǎo zh ì @x iǎo zh ì")

    def test_missing_tokens_file_falls_back(self):
        """词表读不到时宁可退回默认词，也不能把进程搞崩。"""
        d = Path(tempfile.mkdtemp())
        try:
            line = install(d, "天猫精灵")
            self.assertIn("x iǎo zh ì x iǎo zh ì", line)
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
