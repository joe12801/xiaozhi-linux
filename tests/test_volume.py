"""音量控制：声卡上控件名各家不一样，不能写死 Master。

这台随身 WiFi 刷的 Armbian 只有 ``Speaker`` / ``Mic`` / ``Auto Gain Control``，
没有 ``Master``；PulseAudio 又是被屏蔽的（``pactl`` 装着但连不上）。
旧实现写死 ``amixer set Master`` + 无条件先试 ``pactl``，结果就是
「调不了音量：这台机器没有 pactl 也没有 amixer」——工具明明都在。
"""

from __future__ import annotations

import unittest
from unittest import mock

from xiaozhi_linux import system_ops as ops


class CardArgsTest(unittest.TestCase):
    def test_plain_number(self) -> None:
        self.assertEqual(ops._alsa_card_args("1"), ["-c", "1"])

    def test_hw_prefix(self) -> None:
        self.assertEqual(ops._alsa_card_args("hw:1"), ["-c", "1"])

    def test_plughw_with_device(self) -> None:
        self.assertEqual(ops._alsa_card_args("plughw:1,0"), ["-c", "1"])

    def test_blank_uses_default_card(self) -> None:
        self.assertEqual(ops._alsa_card_args(""), [])
        self.assertEqual(ops._alsa_card_args("   "), [])

    def test_pulse_device_name_is_not_a_card(self) -> None:
        """PulseAudio 的设备名不能当 ALSA 卡号传给 amixer。"""
        self.assertEqual(ops._alsa_card_args("alsa_output.usb-Generic"), [])


def _fake_run(responses: dict[tuple[str, ...], tuple[int, str, str]]):
    """按命令前缀返回预设结果。"""

    def run(cmd: list[str], timeout: int = 8):
        key = tuple(cmd)
        for k, v in responses.items():
            if key[: len(k)] == k:
                return v
        return (1, "", "not matched")

    return run


class PlaybackControlDiscoveryTest(unittest.TestCase):
    def test_picks_speaker_when_no_master(self) -> None:
        """设备只有 Speaker：必须选中它，而不是硬找 Master 然后放弃。"""
        scontrols = (
            0,
            "Simple mixer control 'Speaker',0\n"
            "Simple mixer control 'Mic',0\n"
            "Simple mixer control 'Auto Gain Control',0\n",
            "",
        )
        with mock.patch.object(ops, "_which", return_value=True), mock.patch.object(
            ops, "_run", side_effect=_fake_run({("amixer", "-c", "1", "scontrols"): scontrols})
        ):
            self.assertEqual(ops._alsa_playback_control("plughw:1,0"), "Speaker")

    def test_prefers_master_when_present(self) -> None:
        scontrols = (
            0,
            "Simple mixer control 'Master',0\nSimple mixer control 'Speaker',0\n",
            "",
        )
        with mock.patch.object(ops, "_which", return_value=True), mock.patch.object(
            ops, "_run", side_effect=_fake_run({("amixer", "scontrols"): scontrols})
        ):
            self.assertEqual(ops._alsa_playback_control(""), "Master")

    def test_falls_back_to_any_pvolume_control(self) -> None:
        """名字不在候选里，但有 pvolume 能力也算数。"""
        scontrols = (0, "Simple mixer control 'Weird Amp',0\n", "")
        sget = (0, "  Capabilities: pvolume pswitch\n", "")
        with mock.patch.object(ops, "_which", return_value=True), mock.patch.object(
            ops,
            "_run",
            side_effect=_fake_run(
                {("amixer", "scontrols"): scontrols, ("amixer", "sget"): sget}
            ),
        ):
            self.assertEqual(ops._alsa_playback_control(""), "Weird Amp")

    def test_no_amixer_returns_blank(self) -> None:
        with mock.patch.object(ops, "_which", return_value=False):
            self.assertEqual(ops._alsa_playback_control("1"), "")


class PulseGuardTest(unittest.TestCase):
    def test_pactl_installed_but_server_down(self) -> None:
        """pactl 装着但连不上（PulseAudio 被 mask）——不能当它可用。"""
        with mock.patch.object(ops, "_which", return_value=True), mock.patch.object(
            ops, "_run", return_value=(1, "", "Connection refused")
        ):
            self.assertFalse(ops._pulse_ok())

    def test_pulse_usable(self) -> None:
        with mock.patch.object(ops, "_which", return_value=True), mock.patch.object(
            ops, "_run", return_value=(0, "Server Name: PulseAudio", "")
        ):
            self.assertTrue(ops._pulse_ok())


class VolumeSetTest(unittest.TestCase):
    def test_set_uses_alsa_when_pulse_is_dead(self) -> None:
        """这台设备的真实场景：pactl 连不上，必须落到 amixer Speaker 上。"""
        calls: list[list[str]] = []

        def run(cmd: list[str], timeout: int = 8):
            calls.append(cmd)
            if cmd[:1] == ["pactl"]:
                return (1, "", "Connection refused")
            if "scontrols" in cmd:
                return (0, "Simple mixer control 'Speaker',0\n", "")
            if "sset" in cmd:
                return (0, "", "")
            return (1, "", "")

        with mock.patch.object(ops, "_which", return_value=True), mock.patch.object(
            ops, "_run", side_effect=run
        ):
            got = ops.set_volume(30, "plughw:1,0")

        self.assertEqual(got, "音量调到 30%")
        sset = [c for c in calls if "sset" in c]
        self.assertEqual(len(sset), 1)
        self.assertIn("Speaker", sset[0])
        self.assertIn("30%", sset[0])
        self.assertIn("-c", sset[0])
        self.assertIn("1", sset[0])

    def test_set_clamps_out_of_range(self) -> None:
        def run(cmd: list[str], timeout: int = 8):
            if cmd[:1] == ["pactl"]:
                return (1, "", "")
            if "scontrols" in cmd:
                return (0, "Simple mixer control 'Speaker',0\n", "")
            return (0, "", "")

        with mock.patch.object(ops, "_which", return_value=True), mock.patch.object(
            ops, "_run", side_effect=run
        ):
            self.assertEqual(ops.set_volume(250), "音量调到 100%")
            self.assertEqual(ops.set_volume(-5), "音量调到 0%")

    def test_honest_when_no_control(self) -> None:
        """真调不了就要明说，不能谎报成功。"""
        with mock.patch.object(ops, "_which", return_value=False):
            self.assertIn("调不了", ops.set_volume(50))
            self.assertIn("读不到", ops.get_volume())


class VolumeStepTest(unittest.TestCase):
    def _run_with(self, current: int, calls: list[list[str]]):
        def run(cmd: list[str], timeout: int = 8):
            calls.append(cmd)
            if cmd[:1] == ["pactl"]:
                return (1, "", "Connection refused")
            if "scontrols" in cmd:
                return (0, "Simple mixer control 'Speaker',0\n", "")
            if "sget" in cmd:
                return (0, f"  Front Left: Playback 151 [{current}%] [on]\n", "")
            if "sset" in cmd:
                return (0, "", "")
            return (1, "", "")

        return run

    def test_up_steps_by_ten_from_current(self) -> None:
        calls: list[list[str]] = []
        with mock.patch.object(ops, "_which", return_value=True), mock.patch.object(
            ops, "_run", side_effect=self._run_with(40, calls)
        ):
            got = ops.volume_step("up")
        self.assertIn("50%", got)
        self.assertIn("调大", got)

    def test_down_steps_by_ten_from_current(self) -> None:
        calls: list[list[str]] = []
        with mock.patch.object(ops, "_which", return_value=True), mock.patch.object(
            ops, "_run", side_effect=self._run_with(40, calls)
        ):
            got = ops.volume_step("down")
        self.assertIn("30%", got)
        self.assertIn("调小", got)

    def test_up_at_ceiling_says_so(self) -> None:
        calls: list[list[str]] = []
        with mock.patch.object(ops, "_which", return_value=True), mock.patch.object(
            ops, "_run", side_effect=self._run_with(100, calls)
        ):
            got = ops.volume_step("up")
        self.assertIn("最大", got)
        self.assertFalse([c for c in calls if "sset" in c], "已经最大了就不该再写一次")

    def test_max_and_min(self) -> None:
        calls: list[list[str]] = []
        with mock.patch.object(ops, "_which", return_value=True), mock.patch.object(
            ops, "_run", side_effect=self._run_with(40, calls)
        ):
            self.assertEqual(ops.volume_step("max"), "音量调到 100%")
            self.assertEqual(ops.volume_step("min"), "音量调到 0%")

    def test_mute_and_unmute(self) -> None:
        calls: list[list[str]] = []
        with mock.patch.object(ops, "_which", return_value=True), mock.patch.object(
            ops, "_run", side_effect=self._run_with(40, calls)
        ):
            self.assertEqual(ops.volume_step("mute"), "已静音")
            self.assertEqual(ops.volume_step("unmute"), "已取消静音")

    def test_unknown_action_is_honest(self) -> None:
        got = ops.volume_step("louder")
        self.assertIn("不认得", got)


if __name__ == "__main__":
    unittest.main()
