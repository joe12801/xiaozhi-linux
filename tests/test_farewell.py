"""告别语判定测试。

这一块最容易出错：把「退出高德地图」当成告别，助手就自己把麦克风关了。
用例直接照着 Android 版的语义写。
"""

from __future__ import annotations

import unittest

from xiaozhi_linux.farewell import is_farewell


class FarewellTest(unittest.TestCase):
    def test_plain_farewells(self):
        for word in ("再见", "拜拜", "88", "退出", "挂了", "晚安", "先这样", "结束通话"):
            with self.subTest(word=word):
                self.assertTrue(is_farewell(word))

    def test_with_politeness_prefix(self):
        for word in ("小智再见", "好吧先这样", "嗯好先这样", "我先走了", "行吧挂了"):
            with self.subTest(word=word):
                self.assertTrue(is_farewell(word))

    def test_prefix_alone_is_not_farewell(self):
        """只剥掉称呼、剩下的不是告别词，就不算告别。"""
        for word in ("嗯好的", "好的", "行吧", "哦", "小智"):
            with self.subTest(word=word):
                self.assertFalse(is_farewell(word))

    def test_with_tail_particles(self):
        for word in ("挂了吧", "再见啦", "先这样吧", "退出啊", "拜拜了"):
            with self.subTest(word=word):
                self.assertTrue(is_farewell(word))

    def test_punctuation_is_stripped(self):
        for word in ("再见。", "拜拜！", "88~", "先这样，", "  再见  "):
            with self.subTest(word=word):
                self.assertTrue(is_farewell(word))

    def test_object_prefix_is_not_farewell(self):
        """「把…」「帮…」开头是在指挥我去操作别的应用，不是告别。"""
        for word in ("把微信退出了", "帮我把音乐关了", "给我退出高德地图", "替我关掉浏览器", "麻烦退出一下"):
            with self.subTest(word=word):
                self.assertFalse(is_farewell(word))

    def test_longer_sentence_with_object(self):
        """带宾语的「退出」不算告别。"""
        for word in ("退出高德地图", "关闭浏览器", "关掉终端", "结束这个会议"):
            with self.subTest(word=word):
                self.assertFalse(is_farewell(word))

    def test_normal_speech(self):
        for word in ("今天天气怎么样", "帮我定个闹钟", "放首歌", "你叫什么名字", "现在几点"):
            with self.subTest(word=word):
                self.assertFalse(is_farewell(word))

    def test_too_long_is_not_farewell(self):
        # 整句太长就不算，免得「我们今天就聊到这儿吧再见」这种被误判
        self.assertFalse(is_farewell("我们今天就聊到这儿吧再见"))

    def test_empty(self):
        self.assertFalse(is_farewell(""))
        self.assertFalse(is_farewell("   "))
        self.assertFalse(is_farewell("，。！"))

    def test_prefix_stripping_is_limited(self):
        """前缀最多剥三次，这是 Android 版的原始行为。

        剥完剩下的部分只要「以告别词收尾」且长度在 2~6 字内，仍然算告别。
        这两句本来都不该说，行为和 Android 版保持一致，不额外加规则。
        """
        self.assertTrue(is_farewell("你我我我再见"))  # 剥 3 次剩「我再见」
        self.assertTrue(is_farewell("你我我我我我再见"))  # 剥 3 次剩「我我我再见」
        # 剥三次还剩 6 字以上的，不算
        self.assertFalse(is_farewell("你我我我我我我我再见"))


if __name__ == "__main__":
    unittest.main()
