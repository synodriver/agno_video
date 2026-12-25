# agno-video

给 Agno Agent 添加本地视频工具。模型可以在运行时从用户消息或其他工具获得路径，自行选择时间窗口、采样帧率和分辨率。

## 统一挂载 video_view 和原生 video_read

使用 Agno 的 `OpenAIResponses` 时，只需挂载一个 `VideoTools`。初始化时可以省略视频路径。

```python
from agno.agent import Agent
from agno.models.openai import OpenAIResponses
from agno_video import VideoTools

agent = Agent(
    model=OpenAIResponses(id="gpt-6.3-astra"),
    tools=[VideoTools()],
)
print(agent.run("分析 recordings/demo.mp4，给出关键时间点。").content)
```

已有 Agent 可通过 `add_tool` 添加同一工具。每个 Agent 只挂载一次。

```python
from agno_video import video_tool

agent.add_tool(video_tool(mode="auto"))
```

- `video_tool(mode="auto")` 和 `VideoTools()` 等价。默认按模型 ID 和服务地址选择协议，实际请求只包含选中的一套视频工具。此规则不会探测服务端能力，也不会在 HTTP 错误后重试另一种协议。
- `VideoTools(mode="video_view")` 选择支持音画的函数调用模式。若后端支持原生协议，可用 `VideoTools(mode="video_read")` 强制选择。动态路径在原生模式下先调用 `video_open(path)`，后续通过视频 ID 读取。
- `VideoTools(allowed_roots=["recordings"])` 限制访问范围，`VideoTools("demo.mp4")` 绑定固定附件。路径规则与下文的普通函数一致。
- 挂载工具后，首次运行时会把当前 Agent 的 `model` 切换为匹配的 Responses 适配器，沿用模型配置并复用已有客户端。共享原模型的其他 Agent 不受影响。移除工具后适配器仍保留。希望保留原 Agent 时可使用 `with_video` 创建副本。
- 统一入口支持标准 `OpenAIResponses` 和本库的两个适配器，要求 `send_media_to_model=True`。它依赖 Agno 3.1.10 在处理 Toolkit 函数前绑定 Agent 的行为，升级 Agno 后建议运行集成测试。

## 普通函数入口

使用 `OpenAIChat` 等其他视觉模型，或者只需要图片、希望沿用当前模型对象时，省略 `mode`。

```python
from agno_video import video_tool

agent.add_tool(video_tool())
print(agent.run("分析 recordings/demo.mp4，给出关键时间点。").content)
```

`video_tool()` 返回一个名为 `video_view` 的 Agno `Function`。它沿用当前 Agent 的模型、指令和其他工具。模型和服务需要支持函数调用和图片输入，Agent 需开启 `send_media_to_model`（默认开启）。普通适配器收到图片和有序的 `frame_times_seconds`，无法通过此工具接收声音时会看到 `audio_input_supported=false`。

## 安装

使用 Python 3.12 及以上版本，在目标项目的虚拟环境中安装本地 wheel。将文件路径替换为实际位置。

```shell
python -m pip install ./dist/agno_video-0.3.0-py3-none-any.whl
```

也可以在源码目录运行 `python -m pip install -e .` 进行可编辑安装。PyAV 在进程内解码，正常运行无需 FFmpeg 命令行程序。安装包只提供 `agno_video` 命名空间和 `agno-video` 命令。

## 让 Agent 在运行时选择路径

创建 Agent 时可以完全不知道视频文件名。模型可以从用户消息、其他工具或上下文中拿到路径，再调用 `video_view(path=..., modalities=[])` 查询元数据，按需选择帧率和时间段。工具只读取指定文件。搜索目录请交给已有的文件工具或应用逻辑。

```python
from pathlib import Path

from agno.agent import Agent
from agno.models.openai import OpenAIResponses
from agno_video import video_tool

recordings = Path("recordings").resolve()


def latest_recording() -> str:
    """返回最近修改的 MP4 录像路径。"""
    newest = max(recordings.glob("*.mp4"), key=lambda p: p.stat().st_mtime, default=None)
    return str(newest) if newest else "没有可用录像"


agent = Agent(
    model=OpenAIResponses(id="gpt-6.3-astra"),
    tools=[latest_recording, video_tool(allowed_roots=[recordings])],
)
print(agent.run("找到最新录像，分析里面发生了什么。").content)
```

| 传给 Agent 的工具 | 可读范围 | 相对路径起点 |
| --- | --- | --- |
| `video_tool()` | 创建工具时的工作目录及子目录 | 创建工具时的工作目录 |
| `video_tool(allowed_roots=[root_a, root_b])` | 列出的目录及子目录 | 第一个目录，其他目录请传绝对路径 |
| `video_tool(allow_any_local_path=True)` | 进程能读取的本地文件，仅建议在可信环境使用 | 创建工具时的工作目录 |
| `from agno_video import video_view` 后传入 `tools=[video_view]` | 调用时的工作目录及子目录 | 调用时的工作目录 |
| `video_tool("demo.mp4")` | 仅预先绑定的附件 | 模型使用 `source_ref` |

- `allowed_roots` 需要已存在的目录。它和 `allow_any_local_path=True` 互斥，两者均不能与固定附件混用。模型无法通过工具参数修改访问范围。
- 动态模式会解析真实路径，检查目录边界，只接受本地普通文件，拒绝 URL 和 UNC 路径。请选用独立的视频文件。访问范围只约束视频工具，其他文件工具需要单独配置。
- 动态模式下，模型选择的路径会出现在工具调用和对话记录中。若需隐藏真实路径，请使用固定附件。两种方式都会将选取的画面、时间信息及启用的声音发送给服务商。
- 首次读取才探测视频，最近 128 个文件的元数据会保存在内存中。文件标识、大小或修改时间变化，以及缓存条目被淘汰时，旧分页游标和视频 ID 会失效。请重新从第一页开始，原生模式重新调用 `video_open`。

## 预先绑定固定附件

下面的示例从环境变量读取 `OPENAI_API_KEY`，可用 `OPENAI_BASE_URL` 指定兼容服务。模型 ID 请按服务商可用的模型调整。

```python
from agno.agent import Agent
from agno.models.openai import OpenAIResponses
from agno_video import video_tool

agent = Agent(
    model=OpenAIResponses(id="gpt-6.3-astra"),
    tools=[video_tool(["before.mp4", "after.mp4"])],
)
print(agent.run("对比 video_1 和 video_2 中的操作顺序。").content)
```

- 每个 Agent 只注册一次 `video_view`。多个文件一起传入，按顺序分配 `video_1`、`video_2` 等 ID。若使用动态工具工厂，在工厂返回的列表中加入 `video_tool(...)`。
- 接受单个路径、路径序列或 `VideoRegistry`。创建工具时会读取元数据并固定附件集合，之后注册的文件不会加入旧工具。请保留源文件直到调用完成。
- 只绑定可信的本地文件。工具通过 ID 接受模型请求，原始文件和路径留在本机。选取的画面、时间戳和启用的音频会发送给模型服务，按服务商用量计费。

## 需要声音或原生 video_read

Agno 3.1.10 的标准 `OpenAIResponses` 忽略音频。已有该模型的 Agent 时，可以对尚未添加视频工具的原始 Agent 使用 `with_video`。它返回一个配置了视频适配器和工具的副本，保留原指令、工具及调用次数限制，复用已有的 SDK 客户端和 HTTP 连接。会话和存储沿用 Agno 的复制规则。

```python
from agno.agent import Agent
from agno.models.openai import OpenAIResponses
from agno_video import with_video

base = Agent(model=OpenAIResponses(id="gpt-6.3-astra"))
video_agent = with_video(base, mode="video_view")
print(video_agent.run("对照 demo.mp4 的画面和声音，说明第 10 到 15 秒发生了什么。").content)
```

也可以直接用 `Agent(model=VideoResponses(id=...), tools=[video_tool(...)])` 传递音画。原生 `video_read` 需要在 Responses 请求中声明视频引用并处理专用返回类型，单独挂载普通函数无法启用该协议。

动态路径同样适用于 `with_video` 和 `make_agent`。两者都接受 `allowed_roots` 和 `allow_any_local_path`，指定固定附件时仍可用 `with_video(base, "demo.mp4", mode="video_view")`。

```python
native_agent = with_video(base, mode="video_read", allowed_roots=["recordings"])
print(native_agent.run("分析 demo.mp4 的左上角。").content)
```

原生协议只接受视频 ID。动态模式会先提供普通函数 `video_open(path)`，成功后返回元数据和 ID，并在下一轮添加 `input_video_reference` 和原生 `video_read`。每次会话的引用来自本次消息历史。固定附件模式从首轮开始提供原生工具，无需 `video_open`。

没有现成 Agent 时，可使用带视频分析指令的快捷构造函数。额外的关键字参数传给 Responses 模型。

```python
from agno_video import make_agent

agent = make_agent("demo.mp4", mode="video_view", id="gpt-6.3-astra")
print(agent.run("找出视频中第一次出现音乐的时刻。").content)
```

## VideoTools、with_video、make_agent 和命令行的模式选择

| `mode` | 适用情况 | 发送给模型的内容 |
| --- | --- | --- |
| `auto`（默认） | 根据模型 ID 和服务地址选择 | 对 `api.openai.com` 上的 `gpt-6.3-astra` 选择 `video_read`，其余选择 `video_view` |
| `video_view` | 支持多模态函数返回值的 Responses 兼容服务 | `function_call_output` 中交替放入时间戳和 PNG。音频在同批工具全部返回后作为用户消息发送 |
| `video_read` | 支持[原生视频工具](https://developers.openai.com/api/docs/guides/tools-video-understanding)的 Responses 服务 | `input_video_reference`、`video_metadata_call_output` 和 `video_read_call_output`，含 JPEG 和可选 M4A |

自动选择只检查地址和模型名，不探测账户权限。支持原生协议的代理可以显式指定 `video_read`。如果服务拒绝原生类型，改用 `video_view`。普通函数模式使用音频还需要后端支持 [input_audio](https://developers.openai.com/api/docs/guides/audio-understanding)。两种模式都使用 Responses 接口，需要 API 凭证，不读取 Codex 登录状态。

## 命令行

设置 `OPENAI_API_KEY` 后运行。也可以用 `python -m agno_video` 调用相同入口。

```shell
python -m agno-video demo.mp4 "概括视频内容并标出时间。"
python -m agno-video --mode video_view a.mp4 "比较两个视频的开头。" --attach b.mp4
```

## `只做本地预览和抽帧`

下面的代码不调用模型。应用层的 `read_video` 注册附件并生成最多六张图组成的预览，预览不会自动发送给模型。已有路径时也可以直接将路径传给两个工具工厂。注册完成后可将 `registry` 作为 `make_agent` 的第一个参数。

```python
from agno_video import VideoRegistry, make_video_read, make_video_view, read_video

registry = VideoRegistry()
preview = read_video(registry, "demo.mp4")
print(preview.content)
view = make_video_view(registry)
page = view("video_1", start=0, end=3, fps=2, resolution={"width": 640, "height": 360})
print(page.content)
print(page.metadata["frame_times_seconds"])
read = make_video_read(registry)
result = read(
    "read", "video_1", start_seconds=0, end_seconds=3, modalities=["frames", "audio"], frames={"fps": 2}
)
print(result.content)
for image in result.images or []:
    print(image.metadata["video_time"], len(image.content))
```

## 协议和限制

- `video_view` 用 `modalities=[]` 查询元数据，默认只读画面。指定 `["audio"]` 只读声音，指定 `["frames", "audio"]` 同时读取。默认窗口 600 秒，最长 3 小时。每页最多 12 帧和 24 秒音频，两者独立推进。保持其他参数不变，将 `next_cursor` 传回 `cursor` 续读。默认短边 360 像素，也可指定宽高，参数范围 16 到 2048。
- `video_read` 使用 `execution="client"` 和 `store=False`。适配器把原生请求交给 Agno 的工具循环，按原始 `call_id` 回填结果。每轮重放完整输出，包括加密推理和 `compression`。压缩由服务端处理。画面请求可包含 `frames.crop={x,y,width,height}` 和 `frames.size={width,height}`，先在旋转后的显示坐标中裁剪再缩放。每次最多 16,384 帧，无 12 帧分页。输出边长上限 8192 像素，总像素上限 33,554,432。
- 两种模式使用左闭右开时间窗口。PyAV 在进程内调用 FFmpeg 的滤镜。分页模式先用 `fps` 的 `round=up:eof_action=pass` 取样再缩放。原生模式先裁剪、缩放，再以 `round=near` 取样并裁去预留片段。时间标签按请求采样网格计算，可能与源视频实际帧 PTS 不同。分页模式优先使用画面流时长，原生模式优先使用容器时长。
- 两种模式的音频都在内存中封装成 AAC-LC 单声道 M4A，MIME 为 `audio/mp4`。采样率上限 24 kHz，目标码率上限 128 kbps，保留较低的源参数。分页偏移量始终按 24 kHz 时间基准计算。单段音频限制为 12.5 毫秒至 20 分钟。
- 单张图片的编码大小或单个音频数据 URL 上限为 50 MiB。本库的 Responses 适配器每轮对工具生成的媒体及其历史重放累计检查，数据 URL 总量须小于 512 MiB，估算解码音频最多 64 MiB。服务商或代理可能有更低限制。
- `make_agent()` 和命令行每次运行最多执行 12 次工具调用。长视频适合先低帧率概览，再局部复查。切勿将缺失的帧或音频当作已经检查过的内容。
- `agno_video/responses.py` 覆盖了 Agno 3.1.10 的内部方法。本地使用 OpenAI SDK 2.26.0 和 PyAV 19.1.0 验证。升级依赖后建议重跑测试。测试使用真实合成视频和模拟 HTTP/SSE 响应，检查 SDK 实际发出的请求体，不验证线上模型权限或识别准确度。

## 从旧版源码迁移

- 已安装的项目统一从 `agno_video` 导入。源码目录保留了 `main.py`、`video_tool.py` 和 `video` 兼容入口。

- `video_view` 的 `next_cursor` 现在包含 24 位十六进制摘要、画面偏移及音频采样偏移。旧版游标需要从第一页重新获取。续读时保持原始参数，包括宽高对象的键顺序。
- 本地调用返回的 `frame_times_seconds` 与 `audio_seconds` 已移到 `ToolResult.metadata`。模型接收的首个文本块包含 `timestamp_basis="research_fps_grid"` 和 `audio_status`。仅请求音频时，工具结果为文本，音频单独发送。
- 若代理只接受字符串类型的 `function_call_output.output`，可使用普通 `OpenAIResponses` 直接挂载 `video_tool()`，由 Agno 在后续用户消息中发送图片。

## 测试和构建

在源码目录执行以下命令。测试使用模拟服务，无需 API 密钥。

```shell
python -m unittest -v
python -m pip wheel . --no-deps --wheel-dir dist
```

### 与 FFmpeg CLI 对照

常规运行不依赖 CLI。设置 `FFMPEG_BIN` 或把 FFmpeg 放入 PATH 后，测试会额外生成动态图案和音频，按 OMP 的滤镜参数对比帧数、标注时间、解码后像素、音频参数和波形。未找到 CLI 时只跳过这组对照测试。不同版本的缩放器、编码器可能产生不同的像素值和文件大小。

```powershell
$env:FFMPEG_BIN = 'C:\ffmpeg\bin\ffmpeg.exe'
python -m unittest -v
```

## 参考

[Codex issue #68179](https://github.com/openai/codex/issues/68179) 记录了部分会话能发现 `get_metadata` 和 `video_view`。[官方帮助](https://help.openai.com/en/articles/20001708-analyze-uploaded-videos-with-video-understanding) 确认可以查看选定帧并回看。两者都未公开 Codex 服务端或本地解码器的完整实现。

参考项目的 [工具选择](https://github.com/shoucandanghehe/oh-my-pi/blob/89039b157bcc05b2bcf22c52aefdac44630fe312/packages/coding-agent/src/tools/video-read.ts#L23-L27)、[本地解码](https://github.com/shoucandanghehe/oh-my-pi/blob/89039b157bcc05b2bcf22c52aefdac44630fe312/packages/coding-agent/src/utils/video-read.ts) 和 [协议测试](https://github.com/shoucandanghehe/oh-my-pi/blob/89039b157bcc05b2bcf22c52aefdac44630fe312/packages/ai/test/openai-audio-video-contract.test.ts#L414-L427) 展示了两种方式。
