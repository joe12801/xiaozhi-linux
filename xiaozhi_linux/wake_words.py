"""唤醒词表（对应 Android 版的 ``WakeWords.kt``）。

模型是 sherpa-onnx 的中文 KWS（zipformer2），``tokens.txt`` 里是整套带声调的
拼音声韵母表，所以换词**不用重训模型**：把词的拼音拼成一行写进 ``keywords.txt`` 就行。

格式：每个字拆成「声母 + 带调韵母」，空格分开，行尾 ``@`` 后面跟给人看的名字。
    小智     = ``x iǎo zh ì``
    天猫精灵 = ``t iān m āo j īng l íng``

声调必须写在韵母上（iǎo、āo、īng），因为模型就是按带调的 token 训的；
写成 ``xiao zhi`` 一个 token 都对不上，sherpa 会直接起不来。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import log

_LOG = log.get("wake")

DEFAULT = "小智小智"


@dataclass(frozen=True)
class Preset:
    label: str
    pinyin: str


# 预置词。都验过 tokens.txt 里每个 token 存在，改这里要顺手核一遍词表。
PRESETS: list[Preset] = [
    Preset("小智小智", "x iǎo zh ì x iǎo zh ì"),
    Preset("小智", "x iǎo zh ì"),
    Preset("你好小智", "n ǐ h ǎo x iǎo zh ì"),
    Preset("天猫精灵", "t iān m āo j īng l íng"),
    Preset("你好天猫", "n ǐ h ǎo t iān m āo"),
    Preset("小爱同学", "x iǎo ài t óng x ué"),
    Preset("豆包豆包", "d òu b āo d òu b āo"),
    Preset("嘿小智", "h ēi x iǎo zh ì"),
]


def pinyin_of(word: str) -> str:
    """认得出是预置词就给预置拼音，认不出就当用户自己填了一串拼音。"""
    w = word.strip()
    for p in PRESETS:
        if p.label == w:
            return p.pinyin
    return w


def label_of(word: str) -> str:
    return word.strip() or DEFAULT


def split_words(word: str) -> list[str]:
    """把配置里的唤醒词拆成一个个词。

    配置可以写多个词同时听：``天猫精灵,小智小智``。分隔符用逗号 / 顿号 / 竖线，
    **不能用空格**——自定义拼音本身就是用空格分隔声韵母的。
    """
    parts = [p.strip() for p in re.split(r"[,，、|]+", word or "") if p.strip()]
    return parts or [DEFAULT]


def _line_of(word: str) -> str:
    return f"{pinyin_of(word)} @{label_of(word)}"


def _tokens_of(directory: Path) -> set[str]:
    f = directory / "tokens.txt"
    try:
        out: set[str] = set()
        for line in f.read_text(encoding="utf-8").splitlines():
            tok = line.split(" ", 1)[0].strip()
            if tok:
                out.add(tok)
        return out
    except Exception:
        return set()


def _valid(line: str, tokens: set[str]) -> bool:
    """每行 ``pinyin… @名字``：@ 前面那串才是喂模型的。"""
    body = line.split("@", 1)[0].strip()
    if not body:
        return False
    parts = [p for p in re.split(r"\s+", body) if p]
    return bool(parts) and all(p in tokens for p in parts)


def install(directory: Path | str, word: str) -> str:
    """把当前唤醒词落到模型目录的 ``keywords.txt`` 上。

    ``word`` 可以是逗号分隔的多个词（``天猫精灵,小智小智``），会写成多行，
    sherpa 会同时监听全部——用户换了习惯、或者家里两个人叫法不一样时不用改配置。

    拼音里只要有一个 token 不在词表里，这一个词就跳过；**全都**不行才退回默认词。
    写进去 sherpa 会直接 abort，宁可少听一个词也不能把进程搞崩。
    返回真正生效的内容（多行用 ``\\n`` 连起来），调用方拿它当缓存键。
    """
    directory = Path(directory)
    tokens = _tokens_of(directory)
    wanted = split_words(word)

    lines: list[str] = []
    for w in wanted:
        line = _line_of(w)
        if _valid(line, tokens):
            if line not in lines:
                lines.append(line)
        else:
            _LOG.warning("唤醒词「%s」拼音不在词表里，跳过", w)
    if not lines:
        _LOG.warning("一个能用的唤醒词都没有，退回 %s", DEFAULT)
        lines = [_line_of(DEFAULT)]

    text = "\n".join(lines)
    f = directory / "keywords.txt"
    try:
        current = f.read_text(encoding="utf-8").strip() if f.exists() else ""
        if current != text:
            f.write_text(text + "\n", encoding="utf-8")
            _LOG.info("唤醒词换成「%s」 -> %s", " / ".join(wanted), text.replace("\n", " | "))
    except Exception as exc:
        _LOG.warning("keywords.txt 写不进去: %s", exc)
    return text
