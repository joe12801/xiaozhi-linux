# xiaozhi-linux

把一台 Linux 机器（树莓派、迷你主机、旧笔记本、容器）变成语音助手：喊一声「小智小智」就能对话，能打断、能连续聊，还能替你打开应用、调音量、截图识图。唤醒词可以换成「天猫精灵」「小爱同学」这些，不用重训模型。

这是 [phone-ai-assistant](https://github.com/joe12801/phone-ai-assistant)（Android / Kotlin）的 **Python 移植版**，协议和算法一比一照搬，平台相关的部分换成 Linux 的等价物。

项目基于 [xiaozhi.me](https://xiaozhi.me) 的 WebSocket 协议（官方固件那套：OTA 激活 → Opus 双向音频 → STT / TTS / MCP 工具调用），客户端完全自己实现，不依赖官方 App。

## 快速开始

```bash
# 1. 装依赖
pip install -r requirements.txt

# 2. 系统要有 libopus（语音编解码用）
#    Debian/Ubuntu: sudo apt install libopus0
#    Alpine:        apk add opus
#    Arch:          sudo pacman -S opus
#    树莓派一般自带

# 3. 环境自检
python -m xiaozhi_linux --check

# 4. 起服务
python -m xiaozhi_linux
```

第一次运行会打印一个 6 位验证码：

```
⚠️  设备还没绑定。到 https://xiaozhi.me 输入验证码：860504
   （绑好后这边会自动继续，不用重启）
```

去 [xiaozhi.me](https://xiaozhi.me) 把设备加到自己账号下，绑一次就够（Device-Id 落在 `~/.config/xiaozhi/config.json`，不会变）。

### 运行时怎么操作

| 敲什么 | 干什么 |
|---|---|
| 回车 | 叫醒 / 开始说话（正在播报时就是**打断**） |
| `call` | 接通话：麦克风常驻，像打电话一样不用每轮喊唤醒词 |
| `end` | 挂断通话 |
| `sleep` | 退出并把麦克风彻底交还 |
| `status` | 看当前状态 |
| `q` | 退出程序 |

## 功能

**语音对话**

- 本地唤醒词，sherpa-onnx 离线 KWS，不上传音频
- **唤醒词可换**：8 个预置词（`--list-wake-words` 看全部），也可以自己填带调拼音。换词只改 `keywords.txt`，模型不用重训
- 上行 Opus 16 kHz / 下行 24 kHz，支持流式 TTS
- 说完自动接着听（连续对话），不用每轮重新喊唤醒词

**随时打断**

- 播报中直接开口就停（自适应能量 VAD），也可以关掉退回「喊小智小智打断」
- **三档灵敏度**：灵敏 / 标准 / 迟钝。播报会被自己声音掐断就调「迟钝」
- 判定分「喇叭安静」和「喇叭还在响」两种情形：后者要求明显盖过回声，不会再把自己念的话当成插话
- 只有连续安静 600 ms 才算「喇叭停了」——TTS 句间的换气（100~300 ms）不会被当成用户开口，不会再出现「它掐掉自己、把回声送去识别、又开始自问自答」
- 打断瞬间把最近 400 ms 的麦克风数据一起补发，第一个字不会被切掉
- **最后一句不会被切**：`tts stop` 后把缓冲里的音频放完再关

**通话模式**

- 接通后麦克风常驻、状态机一直挂在「听」，像打电话
- 说话 → 打断 → 回答 → 再听，全程不用碰键盘
- 断线自动重拨

**说走就走**

- 说一句「退出」「再见」「拜拜」「88」「挂了」「先这样」，等它把告别语念完就**真的退出**：通话挂断、唤醒词一起停掉，麦克风全部释放
- 退出后按回车才会重新醒过来
- 只认短句和句尾：「退出高德地图」「把微信退出了」这类带宾语的话不会被当成告别

**MCP 工具（云端下发调用）**

`self.application.launch` / `list_installed` / `stop`、`self.system.home` / `windows` / `now` / `battery` / `set_alarm`、
`self.audio_speaker.set_volume` / `get_volume` / `volume`、`self.screen.set_brightness` / `look` / `capture`、
`self.media.play` / `now`、`self.web.open`、`self.camera.take_photo`、`self.get_device_status`、`self.express.query`

共 20 个。`python -m xiaozhi_linux --list-tools` 看完整说明。

**一个原则：不谎报成功**

每个操作都要能验证才报成功。台式机没有背光就说调不了亮度，没配快递鸟账号就说查不了，没装 `playerctl` 就说控制不了媒体——不会编一个结果糊弄过去。

## 换唤醒词

```bash
python -m xiaozhi_linux --list-wake-words        # 看预置词
python -m xiaozhi_linux --wake-word 天猫精灵      # 换预置词
python -m xiaozhi_linux --wake-word 't iān m āo j īng l íng'   # 自定义拼音
```

模型是 sherpa-onnx 的中文 KWS（zipformer2），`models/kws/tokens.txt` 里是整套带声调的拼音声韵母表（227 个），所以换词**不用重训**，只要把词的拼音写进 `keywords.txt`：

```
x iǎo zh ì x iǎo zh ì @小智小智
t iān m āo j īng l íng @天猫精灵
```

规则：

- 每个字拆成「声母 + 带调韵母」，空格隔开，声调必须写在韵母上（`iǎo` / `āo` / `īng`）；写成 `xiao zhi` 一个 token 都对不上
- 行尾 `@` 后面是给人看的名字，命中时回传的就是它
- 写入前会拿 `tokens.txt` 校验，有不认识的 token 就整串退回默认词，不会把进程搞崩

## 音频后端

Linux 上没有 Android 那种统一的音频接口，所以做成了可插拔的：

| 后端 | 用什么 | 适合 |
|---|---|---|
| `pulse` | `parec` / `pacat` | 桌面发行版默认（PulseAudio / PipeWire） |
| `alsa` | `arecord` / `aplay` | 精简系统、树莓派 |
| `null` | 不收也不发，只按真实时间空转 | 容器、CI、没声卡的机器 |

`auto`（默认）依次试 pulse → alsa，都不行退到 `null`——**保证进程一定能起来**，只是听不见也录不到，协议链路照样能验证。

```bash
python -m xiaozhi_linux --list-devices              # 看有哪些设备
python -m xiaozhi_linux --backend alsa              # 指定后端
python -m xiaozhi_linux --input-device hw:1,0       # 指定设备
```

## 调试

```bash
# 直接跑一个工具，不走语音
python -m xiaozhi_linux --tool self.system.now
python -m xiaozhi_linux --tool self.get_device_status
python -m xiaozhi_linux --tool self.audio_speaker.set_volume '{"volume": 30}'

# 重置设备身份（下次启动要重新绑定）
python -m xiaozhi_linux --reset-identity

# 看详细日志
python -m xiaozhi_linux --log-level DEBUG
```

日志统一 tag `Xz`，和 Android 版一致。

## 测试

```bash
# 单元测试
python -m unittest discover -s tests

# 端到端：用假服务端把整条协议链跑一遍（不需要声卡、不需要联网）
python tests/e2e_mock_server.py
```

## 代码结构

```
xiaozhi_linux/
├── service.py         常驻服务：连接、状态机、录音上行 / 播放下行
├── client.py          WebSocket + 协议（hello / listen / stt / tts / mcp）
├── ota.py             OTA 激活与配置下发
├── opus_codec.py      Opus 编解码（ctypes 调 libopus，零编译依赖）
├── audio_backends.py  可插拔音频后端（pulse / alsa / null）
├── recorder.py        上行录音（普通模式 / 通话模式的管道输入）
├── player.py          播放（最后一句会 drain 完再关）
├── barge.py           打断判定：自适应门限 VAD + 预录环形缓冲
├── kws.py             本地唤醒词（sherpa-onnx）
├── wake_words.py      唤醒词表：中文 → 带调拼音 → keywords.txt
├── farewell.py        告别语判定
├── mcp.py             MCP 工具实现
├── system_ops.py      Linux 系统能力（音量 / 亮度 / 应用 / 截图 / 拍照…）
├── vision.py          多模态识图
├── config.py          设备身份与配置
└── __main__.py        命令行入口
```

## 和 Android 版的差别

| | Android 版 | Linux 版 |
|---|---|---|
| 语言 | Kotlin | Python 3.10+ |
| 音频 | `AudioRecord` / `AudioTrack` | PulseAudio / ALSA 子进程 |
| 回声消除 | 系统 AEC（`VOICE_COMMUNICATION` 音源） | **没有**，纯靠自适应门限 |
| Opus | Concentus（纯 Java） | ctypes 调系统 `libopus` |
| 界面 | 悬浮球 + 悬浮面板 + 设置页 | 终端（命令行交互） |
| 打断 | 另开一路监听 | 同一个判定器 |
| 截图识图 | 相机拍照 | 截屏 + 摄像头拍照 |
| 读屏 | 无障碍服务 dump 控件树 | 截图 + 识图 + 当前窗口标题 |
| 唤醒应答音 | `MediaPlayer` 播 assets 里的 wav | 内存直读 wav，零准备延迟 |
| 手机专属工具 | 打电话、拼多多、菜鸟、代操作、飞牛音乐 | **不提供**（Linux 上没有对应物） |

**`self.screen.task`（GUI 代操作）故意没做**：Android 靠无障碍服务拿控件树，Linux 只能用 `xdotool` 照着坐标盲点，点错地方可能误删文件。报给云端一个不靠谱的工具比不报更糟，所以直接不注册。

**读屏比 Android 版弱一档**：Android 能直接拿到控件的文字和按钮名，Linux 这边得靠识图服务看截图猜。窗口标题是本地硬拿的，那部分准。

**最需要注意的是回声消除**：Android 上系统会把喇叭里自己的 TTS 当回声消掉，Linux 的 PulseAudio 没有等价的「通话音源」概念。所以「一开口就打断」全靠门限压——外放音量大、麦克风离喇叭近的时候容易自激，把灵敏度调成「迟钝」：

```json
{ "barge_level": 2 }
```

或者干脆退回「必须喊唤醒词才能打断」：

```json
{ "barge_any_speech": false }
```

## 配置

默认在 `~/.config/xiaozhi/config.json`（权限 0600，里面有 token），用 `--config` 或环境变量 `XIAOZHI_CONFIG` 改位置。

| 键 | 默认 | 说明 |
|---|---|---|
| `device_id` / `client_id` | 自动生成 | **不要改**，改了就是新设备，要重新绑定 |
| `ws_url` / `token` | OTA 下发 | 一般不用手动改 |
| `wake_enabled` | `true` | 待命时听不听唤醒词 |
| `wake_word` | `小智小智` | 唤醒词 |
| `continuous_chat` | `true` | 说完接着听 |
| `barge_in` | `true` | 播报中能不能打断 |
| `barge_any_speech` | `true` | `true` = 一开口就打断，`false` = 必须喊唤醒词 |
| `barge_level` | `1` | 0 灵敏 / 1 标准 / 2 迟钝 |
| `greet_on_wake` | `true` | 唤醒后先垫一句本地应答音，再开麦 |
| `call_mode` | `false` | 唤醒后直接进通话模式 |
| `audio_backend` | `auto` | `auto` / `pulse` / `alsa` / `null` |
| `input_device` / `output_device` | 空 | 指定音频设备 |
| `vision_base_url` | 空 | OpenAI 兼容识图网关，写到 `/v1` 为止 |
| `vision_api_key` / `vision_model` | 空 | 识图的 key 和模型名 |
| `express_ebusiness_id` / `express_app_key` | 空 | 快递鸟账号（[kdniao.com](https://kdniao.com) 个人认证有免费额度） |

## 已知限制

- **没有系统级回声消除**，见上面「和 Android 版的差别」
- 没有说话人识别：电视、旁人说话同样会打断
- 唤醒词模型是中文的，英文唤醒词用不了
- 部分工具依赖外部命令（`pactl` / `amixer` / `playerctl` / `wmctrl` / `xdg-open` / `brightnessctl` / `at`），没装会如实告诉你
- 容器里通常没有 `/dev/snd`，会自动退到 `null` 后端：链路能验证，但听不见也录不到

## License

[MIT](LICENSE)

语音识别与对话能力来自 xiaozhi.me 服务端，本项目只包含客户端。
