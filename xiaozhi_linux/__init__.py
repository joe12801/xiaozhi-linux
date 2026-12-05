"""小智 Linux 语音助手。

把一台 Linux 机器（树莓派、迷你主机、旧笔记本、容器）变成语音助手：
喊一声「小智小智」就能对话，能打断、能连续聊，还能替你打开应用、调音量、截图识图。

基于 xiaozhi.me 的 WebSocket 协议（OTA 激活 → Opus 双向音频 → STT / TTS / MCP 工具调用），
是 phone-ai-assistant（Android / Kotlin）的 Python 移植版。
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
