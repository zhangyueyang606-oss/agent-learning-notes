# 从大语言模型到智能体：Agent 核心原理与 smolagents 开发实战

**基于 DeepSeek API 的模型调用、ReAct 机制、工具封装与 Gradio 可视化交互**

2026 年 12 月 22—24 日 · Windows / Jupyter Notebook · 对话详录与补充笔记

## 这份笔记怎么读？

最初的问题是怎样让大模型使用一个乘法工具，最后在浏览器里跑通了可交互的 Agent。中间有两次值得对照的变化。第一次换了请求地址，密钥、模型名和计费平台也跟着变了。第二次只改了聊天组件的高度，模型和工具全都留在原处。沿着这两条线，可以看清哪些代码负责模型调用，哪些负责执行任务，哪些只负责展示。

| 想做什么 | 从哪里开始 |
|---|---|
| 只想重新跑通实验 | [DeepSeek 直连](#api8) → [第十步](#practice) → [网页完整代码](#uicode) → [已成功的布局](#fix) |
| 学习底层原理 | [服务商映射](#mapping) → [执行时序图](#sequence) → [自己写 CodeAgent](#agent) |
| 回看 Python 细节 | [装饰器](#tools) · [温度公式](#temp) · [YAML 与 TXT 对照实验](#txt) · [日志](#logs) |
| 查错误 | [400](#api1) · [找不到服务商](#api2) · [密钥输入](#api6) · [402](#api7) · [WinError 32](#win) |

> **编排说明**　按可见对话正文重新录入，回答编号 01—21 对应原先的先后顺序。多主题回答拆开归类，原有局部编号、重复解释、失败尝试和后续改法均保留。新增标题概括提问，导读、补充和复盘与原答分开。标题层级、引用链接和数学公式格式适配 Markdown。文中的“现在”“之前”均指当时的对话，模型可用性、费用和库版本请以实际环境为准。历史报错、输出和伪代码仅供阅读，避免把全部代码块按顺序执行。

## 问题目录

**1　从提示词读懂 ReAct**

- [第一张截图里的 system_message 在要求什么？](#prompt)

**2　从 Hugging Face 报错到 DeepSeek 直连**

- [为什么指定的 hf-inference 不支持 Llama？](#api1)
- [为什么 provider="auto" 仍找不到服务商？](#api2)
- [Token 是在官网申请的，还要排查什么？](#api3)
- [创建 Token 时，Fine-grained 和 Presets 应该选哪个？](#api4)
- [更换 Token 后仍报错，如何改用统一对话接口？](#api5)
- [为什么 Key 后面又出现了一个密码输入框？](#api6)
- [为什么这次变成了 402？需要充值吗？](#api7)
- [如何把原代码改为直连 DeepSeek 官方 API？](#api8)

**3　模型、SDK、API 与推理服务商**

- [为什么能用 OpenAI 的包、DeepSeek 的模型和 HF 的 Key？](#sdk)
- [追问第 8 点：为什么前者要映射，后者就不用？](#mapping)
- [接回第 9～11 点：接口就是服务商吗？对开发 Agent 有什么意义？](#provider)

**4　课程原理与 CodeAgent 运行过程**

- [这篇中英文教程到底想教什么？为什么引入 smolagents？](#course)
- [查询纽约时间和乘积时，模型、执行器如何交互？](#sequence)
- [图中的 CodeAgent 具体是什么？模型为什么不能独自完成所有步骤？](#agent)

**5　从 Space 模板逐行读 app.py**

- [为什么复制 Space？项目里有哪些文件？如何定义工具？](#space)
- [追问：@tool 从哪里来？装饰器做了什么？](#tools)
- [时区工具、最终答案和 Qwen 模型是怎样接入的？](#time)
- [追问：temperature 范围和概率公式是什么？](#temp)
- [如何加载其他工具和 prompts.yaml？](#yaml)
- [追问：YAML 和 TXT 到底差在哪里？为什么不直接用 TXT？](#txt)
- [CodeAgent 构造参数逐项是什么意思？](#create)
- [追问：verbosity_level=2 控制什么？如何看源码？](#logs)
- [为什么写好了工具还不能用？如何启动课程界面？](#register)

**6　在 Jupyter 里完成 DeepSeek 实验**

- [第十步完整代码怎样运行？](#practice)
- [为什么调用 agent.run 和请求一次模型不一样？](#run)
- [哪些知识要优先掌握？课程十二节如何串起来？](#summary)

**7　把 Agent 接进 GradioUI**

- [已有 agent，怎样添加网页界面？](#ui)
- [安装追问：下载超时、10054 和 WinError 32 分别是什么？](#win)
- [如何导入、启动、设置记忆并测试网页？](#uicode)
- [怎样让聊天区占满窗口、输入框靠近底部？](#css)
- [追问：CSS 没变化怎么办？直接设置高度的成功方案](#fix)

**8　笔记命名与 GitHub 提交**

- [第一版笔记当时是怎样整理的？](#first)
- [根据内容应该给 Markdown 文件取什么标题？](#title)
- [GitHub 的 Commit changes 上下两个框有什么区别？](#git)

---

## 1　从提示词读懂 ReAct

> **补充导读**　先分清三件事。提示词说明有哪些工具，模型给出动作，程序执行动作并提供观察结果。读到工具装饰器时，可以回来看最初手写的工具描述。

<a id="prompt"></a>

### 第一张截图里的 system_message 在要求什么？

**回答 01**

```python
system_message="""你是一个旨在高效、准确地帮助用户的 AI 助手。
你的主要目标是提供有帮助、精准且清晰的回答。

你可以使用以下工具：
工具名称：calculator（计算器）
工具描述：将两个整数相乘。
输入参数：a: int（整数），b: int（整数）
输出类型：int（整数）

为了完成目标，你应该逐步进行思考，并将推理过程划分为以下三个步骤：
Thought（思考）/ Action（行动）/ Observation（观察）。
如果有需要，可以多次重复这些步骤。

你应该首先使用 `Thought: {your_thoughts}` 的格式对当前情况进行思考，
然后（如果有必要），使用正确的 JSON 格式 `Action: {JSON_BLOB}` 调用工具，
或者直接输出以 `Final Answer:` 为前缀的最终答案。
"""
```

这里的几个关键词是 ReAct 智能体框架中的核心概念。

| 关键词 | 中文含义 | 作用 |
|---|---|---|
| Thought | 思考 | 分析当前情况，决定下一步操作 |
| Action | 行动 | 调用相应的工具 |
| Observation | 观察 | 获取工具返回的执行结果 |
| Final Answer | 最终答案 | 向用户输出最终结果 |
| JSON_BLOB | JSON 数据块 | 用于指定调用的工具及其参数 |

这段 `system_message` 本质上是一段**系统提示词（System Prompt）**，用于规定大语言模型的角色、可用工具、任务执行流程以及输出格式。

---

## 2　从 Hugging Face 报错到 DeepSeek 直连

> **补充导读**　这些代码记录了排查过程。要复现成功路径，可以直接从本章的 DeepSeek 直连开始。密钥输入框只粘贴给对应平台，避免把真实密钥写进笔记或提交到 GitHub。

<a id="api1"></a>

### 为什么指定的 hf-inference 不支持 Llama？

**回答 02**

> **补充说明**　原始请求明确指向 hf-inference，但仅凭 URL 无法判断是手动指定还是客户端默认选择。

这个报错的核心原因在最后一行：

```python
Bad request: Model not supported by provider hf-inference
```

翻译过来就是：**当前推理服务提供商 `hf-inference` 不支持你所选择的模型。**

#### 1. 为什么会出现这个错误？

你目前调用的模型是：

```python
meta-llama/Llama-3.3-70B-Instruct
```

从报错中的请求地址可以看出：

```text
https://router.huggingface.co/hf-inference/models/meta-llama/Llama-3.3-70B-Instruct
```

你的请求被发送到了 `hf-inference` 服务商，而该服务商不支持这个模型。

这里需要区分几个概念。

| 名称 | 含义 |
|---|---|
| Hugging Face | 模型托管和推理服务平台 |
| meta-llama | 模型的发布组织 |
| Llama-3.3-70B-Instruct | 你要调用的大语言模型 |
| hf-inference | Hugging Face 自己的推理服务商 |
| InferenceClient | 用于调用推理服务的 Python 客户端 |
| provider | 指定由哪个服务商运行模型 |

Hugging Face 上可以下载的模型，并不一定都能通过 `hf-inference` 在线调用。

#### 2. 如何解决？

建议同时修改 `provider` 和模型调用方法。

Hugging Face 官方支持设置 `provider="auto"`，自动选择可用的推理服务商。[官方文档](https://huggingface.co/docs/huggingface_hub/en/package_reference/inference_client)

你可以在 Jupyter Notebook 中尝试以下完整代码。

```python
import os
from huggingface_hub import InferenceClient

client = InferenceClient(
    model="meta-llama/Llama-3.3-70B-Instruct",
    provider="auto",
    token=os.getenv("HF_TOKEN")
)

output = client.chat_completion(
    messages=[
        {
            "role": "user",
            "content": "What is the capital of France?"
        }
    ],
    max_tokens=100
)

print(output.choices[0].message.content)
```

如果你之前已经设置好了 Token，可以沿用原来的 Token 传入方式。

预期输出：

```text
The capital of France is Paris.
```

我暂时未能核实该模型当前的在线服务商列表，因此自动选择能否成功，还取决于是否有可用的服务商。

#### 3. 为什么要修改 `text_generation()`？

你原来的代码是：

```python
output = client.text_generation(
    "The capital of France is",
    max_new_tokens=100,
)

print(output)
```

这里使用的是文本续写接口，而你选择的是经过指令微调的 Instruct 模型，更适合使用对话接口。

两者的区别如下。

| 对比项 | text_generation() | chat_completion() |
|---|---|---|
| 功能 | 文本续写 | 对话生成 |
| 输入 | 字符串 | 消息列表 |
| 长度参数 | max_new_tokens | max_tokens |
| 返回结果 | 默认直接返回字符串 | 返回结构化对象 |
| 角色设置 | 无独立角色字段 | 支持 system、user、assistant |
| 适用场景 | 文本补全 | 智能助手、Agent 开发 |

例如：

**文本续写**

```python
"The capital of France is"
```

模型接着往下写：

```text
 Paris.
```

**对话生成**

```python
messages=[
    {"role": "user", "content": "法国的首都是哪里？"}
]
```

模型回答：

```text
法国的首都是巴黎。
```

#### 4. 修改前后的代码对比

主要修改以下四个地方。

| 修改前 | 修改后 |
|---|---|
| `provider="hf-inference"` | `provider="auto"` |
| `client.text_generation()` | `client.chat_completion()` |
| `max_new_tokens=100` | `max_tokens=100` |
| `print(output)` | `print(output.choices[0].message.content)` |

**注意：修改完初始化代码后，记得在 Jupyter 中重新运行创建 `client` 的单元格**，否则仍然会使用之前创建的客户端对象。

另外，你如果正在学习前面提到的 ReAct 智能体，那么建议使用 `chat_completion()`，后续可以直接传入 `system_message`，也方便管理多轮对话和工具调用。

<a id="api2"></a>

### 为什么 provider="auto" 仍找不到服务商？

**回答 03**

> **补充说明**　这次更换模型后依然报错。这里保留失败尝试，便于理解下一步为什么要查服务商列表。

这次的报错说明，即使设置了 `provider="auto"`，Hugging Face 依然没有为该模型找到可用的推理服务商。

```python
ValueError: No Inference Provider available for model
meta-llama/Llama-3.3-70B-Instruct
```

翻译：**模型 meta-llama/Llama-3.3-70B-Instruct 没有可用的推理服务提供商。**

#### 1. 直接尝试更换模型

如果你只是跟着教程学习 Agent 开发，没有必要限定使用 Llama 模型。

可以尝试下面的代码，使用 DeepSeek 模型。

```python
import os
from huggingface_hub import InferenceClient

client = InferenceClient(
    provider="auto",
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    token=os.getenv("HF_TOKEN")
)

output = client.chat_completion(
    messages=[
        {"role": "user", "content": "法国的首都是哪里？"}
    ],
    max_tokens=100
)

print(output.choices[0].message.content)
```

这个模型出现在 Hugging Face 官方接口文档的示例中，实际可用性以实时查询结果为准。[官方文档](https://huggingface.co/docs/inference-providers/hub-api)

#### 2. 如何查询目前有哪些模型可以使用？

我更推荐你先在 Jupyter 中运行下面这段代码，以后就不用一个个尝试模型了。

```python
import requests

url = "https://router.huggingface.co/v1/models"

response = requests.get(url, timeout=30)
response.raise_for_status()

models = response.json()["data"]

for model in models:
    providers = [
        p["provider"]
        for p in model.get("providers", [])
        if p["status"] == "live"
    ]

    if providers:
        print(model["id"], providers)
```

这段代码通过 Hugging Face 官方接口查询模型及其在线服务商。[官方文档](https://huggingface.co/docs/inference-providers/hub-api)

如果只想查看 Qwen、DeepSeek、Llama 系列模型，可以将循环部分替换为：

```python
for model in models:
    name = model["id"]

    if any(i in name.lower() for i in ["qwen", "deepseek", "llama"]):
        providers = [
            p["provider"]
            for p in model.get("providers", [])
            if p["status"] == "live"
        ]

        if providers:
            print(name, providers)
```

然后将查询出来的模型名称复制到 `model` 参数中即可。

#### 3. 两次报错有什么区别？

| 报错 | 原因 |
|---|---|
| Model not supported by provider hf-inference | 指定的服务商不支持该模型 |
| No Inference Provider available for model | 客户端没有找到任何可用的服务商 |

#### 4. 建议

如果你正在跟着 Hugging Face 的 AI Agents 教程学习，教程编写时使用的模型可能已经发生了服务变更。

**学习 Agent 的核心是掌握 Prompt、ReAct、工具调用和智能体执行流程，底层大语言模型可以替换。** 后续你甚至可以直接使用之前接触过的 DeepSeek 官方 API 来完成这些实验。

<a id="api3"></a>

### Token 是在官网申请的，还要排查什么？

**回答 04**

> **补充说明**　建议先确认实际访问地址，再用密钥验证身份。whoami 通过只能证明身份验证成功。

你的 Token 申请地址是正确的，Hugging Face 官方就是在这里申请 API Token 的。

https://hf.co/settings/tokens

但是，**申请了 Token 不代表一定拥有模型推理的调用权限。** 现在连续更换两个模型都出现相同的错误，建议先排查 Token 权限和客户端配置。

#### 1. 检查 Token 权限

进入 [Hugging Face Token 管理页面](https://huggingface.co/settings/tokens)，查看你创建的 Token。

如果是 `Fine-grained` 类型，检查是否勾选了以下权限。

在 **Inference（推理）** 栏目下：

- ☑ Make calls to Inference Providers
- ☐ Make calls to your Inference Endpoints
- ☐ Manage your Inference Endpoints

只需要勾选第一项即可，这是官方文档要求的推理调用权限。[官方文档](https://huggingface.co/docs/inference-providers/index)

#### 2. 检查 Python 是否成功读取 Token

在 Jupyter Notebook 中新建一个单元格，运行：

```python
import os
from dotenv import load_dotenv

load_dotenv()

token = os.getenv("HF_TOKEN")

print("是否成功读取Token：", bool(token))
```

正常情况下应该输出：

```python
是否成功读取Token： True
```

如果输出 `False`，说明你的环境变量没有成功读取。

如果你直接在代码中填写了 Token，可以跳过这一步，后续使用你原来的 Token 变量。

#### 3. 检查 Token 是否有效

```python
from huggingface_hub import whoami

user_info = whoami(token=token)

print(user_info["name"])
```

如果能够正常输出你的 Hugging Face 用户名，说明身份验证成功，但还需要确认推理权限。

#### 4. 检查是否设置了国内镜像

**这一点也值得重点排查。** 如果你之前为了下载 Hugging Face 模型设置过国内镜像，可能会影响服务商信息的获取。

运行：

```python
import os
import huggingface_hub
from huggingface_hub import constants

print("huggingface_hub版本：", huggingface_hub.__version__)
print("环境变量：", os.getenv("HF_ENDPOINT"))
print("实际访问地址：", constants.ENDPOINT)
```

正常的官方访问地址应该是：

```python
https://huggingface.co
```

如果出现：

```python
https://hf-mirror.com
```

可以先重启 Jupyter 内核，然后在导入 `huggingface_hub` 之前运行：

```python
import os

os.environ["HF_ENDPOINT"] = "https://huggingface.co"
```

#### 5. 检查模型是否真的有推理服务商

```python
from huggingface_hub import model_info

info = model_info(
    "meta-llama/Llama-3.3-70B-Instruct",
    expand=["inferenceProviderMapping"],
    token=token
)

print(info.inference_provider_mapping)
```

这是官方提供的查询模型推理服务商的方法。[官方文档](https://huggingface.co/docs/inference-providers/hub-api)

如果返回空列表或 `None`，说明当前客户端没有获取到该模型的服务商信息。

---

**你先把以下三项发给我，我可以进一步定位问题。**

1. 你创建 Token 时的权限设置截图。
2. 你初始化 `InferenceClient` 的完整代码。
3. 上面第 4 步和第 5 步的运行结果。

注意把 Token 具体内容打码，不要将密钥发给我。

<a id="api4"></a>

### 创建 Token 时，Fine-grained 和 Presets 应该选哪个？

**回答 05**

按照你截图中的界面，选择以下配置即可。

1. **Token type**：选择 `Fine-grained`（保持当前选择）。
2. **Token name**：填写 `token2` 即可，名称随意。
3. **Presets**：选择第二个 **⚡ Inference（推理）**。

然后往下滑，确认以下权限已勾选：

- ☑ `Make calls to Inference Providers`

最后点击 `Create token` 创建并保存密钥。

各个预设的区别如下：

| Presets | 用途 |
|---|---|
| Read-Only | 读取、下载模型和数据集 |
| **Inference** | **在线调用大语言模型，适合你目前的需求** |
| Write | 上传和修改仓库内容 |
| CI/CD | 自动化部署 |
| Full Access | 完全访问权限 |
| Custom | 自定义权限 |

你目前学习 Agent 开发，选择 **Inference** 就可以了，无需开放全部权限。

创建完成后，记得将代码中的旧 Token 替换掉，并重新运行初始化代码。不过之前的服务商报错是否由权限导致，还需要进一步验证。

<a id="api5"></a>

### 更换 Token 后仍报错，如何改用统一对话接口？

**回答 06**

先不用重新申请 Token 了。你已经修改了权限，而且两个不同的模型都出现相同的错误，现在应该重点排查 `InferenceClient` 的服务商匹配问题。

**建议直接使用 Hugging Face 官方提供的 OpenAI 兼容接口，跳过 `InferenceClient` 的自动服务商匹配流程。** [官方示例](https://huggingface.co/docs/inference-providers/index)

#### 1. 安装 OpenAI 库

在 Jupyter Notebook 中运行：

```python
%pip install -U openai
```

#### 2. 使用以下代码调用模型

```python
from openai import OpenAI
from getpass import getpass

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=getpass("请输入 Hugging Face Token：")
)

response = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=[
        {
            "role": "user",
            "content": "法国的首都是哪里？"
        }
    ],
    max_tokens=200
)

print(response.choices[0].message.content)
```

运行后输入你刚刚申请的 Hugging Face Token。

注意：

- 不需要申请 OpenAI 的 API Key。
- 仍然使用你的 `hf_` 开头的 Token。
- 使用的是 Hugging Face 的推理服务和额度。
- `openai` 在这里仅作为调用接口的 Python 客户端。

#### 3. 为什么这样修改？

两种调用方式的区别如下。

| 对比项 | 原来的方式 | 现在的方式 |
|---|---|---|
| Python 库 | huggingface_hub | openai |
| 客户端 | InferenceClient | OpenAI |
| 密钥 | HF Token | HF Token |
| 推理平台 | Hugging Face | Hugging Face |
| 服务商匹配 | 涉及 SDK 的服务商匹配逻辑 | 交给服务端路由处理 |

这种方式可以帮助我们判断问题是否出在 `huggingface_hub` 的客户端匹配过程中，但不能保证模型本身一定可用。

#### 4. 如果仍然报错

再运行下面这段代码：

```python
import huggingface_hub
from huggingface_hub import constants
import os

print("当前版本：", huggingface_hub.__version__)
print("环境变量：", os.getenv("HF_ENDPOINT"))
print("实际访问地址：", constants.ENDPOINT)
```

把这段代码的运行结果和新的报错发给我。

**尤其是 `实际访问地址` 这一项，我想确认你是否配置过 Hugging Face 国内镜像。** 如果镜像没有提供完整的推理服务商信息，就可能出现你现在遇到的问题。

<a id="api6"></a>

### 为什么 Key 后面又出现了一个密码输入框？

**回答 07**

> **补充说明**　第一种写法只演示参数位置。实际优先用 getpass 或未纳入版本控制的 .env。已公开的密钥应撤销并重新生成。

这是因为你可能把 Key 填到了 `getpass()` 的括号里面。

例如你写的是：

```python
api_key=getpass("hf_xxxxxxxxxxxxx")
```

`getpass()` 括号里面的字符串是**输入提示语**，所以它会先显示你的 Key，然后等待你输入内容。

你并不需要额外设置密码。

#### 方法一：直接填写 Key

```python
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key="hf_xxxxxxxxxxxxx"
)
```

这样就不会弹出输入框了。

#### 方法二：使用 getpass（推荐）

```python
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=getpass("请输入你的HF Token：")
)
```

运行后，在弹出的输入框中粘贴你的 Key，然后按回车即可。输入内容会被隐藏。

#### 方法三：使用 .env 文件

如果你后续经常需要调用模型，推荐使用这种方式。

在 `.env` 文件中保存：

```env
HF_TOKEN=hf_xxxxxxxxxxxxx
```

Python 代码：

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HF_TOKEN")
)
```

这样每次运行都不需要手动输入 Key。

**另外，如果你的真实 Key 已经明文显示在 Notebook 中，建议清除该单元格的输出，并避免分享包含密钥的代码或截图。**

<a id="api7"></a>

### 为什么这次变成了 402？需要充值吗？

**回答 08**

> **补充说明**　以下额度为当时的文档记录，复习时以账户页面为准。仅有 402 不能确认实际余额。

这次的报错已经发生变化了，问题也更加明确了。

```python
APIStatusError: Error code: 402
```

**402（Payment Required）表示需要付费，通常是账户没有可用的推理额度。**

#### 1. Hugging Face 现在需要付费吗？

我查询了 Hugging Face 最新的官方计费文档，目前的政策如下。[计费文档](https://huggingface.co/docs/inference-providers/pricing)

| 账户类型 | 每月赠送推理额度 |
|---|---:|
| Free（免费用户） | 0 美元 |
| PRO（付费用户） | 2 美元 |
| Team / Enterprise | 每人 2 美元 |

如果你是免费用户，需要购买额度才能使用 Hugging Face 的在线推理服务。

**Token 可以免费申请，但调用模型需要有可用额度。**

#### 2. 如何确认自己的余额？

打开以下页面：

- [账户余额与账单](https://huggingface.co/settings/billing)
- [模型推理使用情况](https://huggingface.co/settings/inference-providers)

查看自己的 Credits（额度）是否为 0。

#### 3. 如何查看具体报错原因？

你可以直接在当前 Jupyter Notebook 的下一个单元格运行：

```python
import sys

error = sys.last_value
print(error.response.text)
```

如果上一次异常仍然保留，就能看到服务器返回的详细错误信息，无需重新调用模型。

#### 4. 如果只是学习 Agent，有必要充值吗？

我建议你暂时不用充值，可以考虑以下几种方式。

| 方案 | 费用 | 推荐程度 |
|---|---|---|
| Hugging Face 在线推理 | 需要购买额度 | 一般 |
| DeepSeek 官方 API | 按量付费 | 推荐 |
| Ollama 本地部署 | 无 API 调用费 | 推荐 |
| Google Gemini API | 部分模型有免费额度，受地区等限制 | 推荐 |

结合你之前学习 Hello Agents、ReAct 和 OpenAI SDK 的情况，我更建议你使用 **DeepSeek 官方 API 或 Ollama 本地模型**。

另外，你目前的 ChatGPT Plus 会员也不能抵扣 Hugging Face 的 API 调用费用。

**现在先不用继续更换 Token、模型或者重装 Python 库了，优先确认账户余额。**

<a id="api8"></a>

### 如何把原代码改为直连 DeepSeek 官方 API？

**回答 09**

> **补充说明**　用户随后反馈“好了”。本次跑通的路径使用 DeepSeek 官方地址、DeepSeek Key 和该平台认可的模型名。

直接改成下面的代码即可，继续使用 OpenAI SDK 调用 DeepSeek 官方 API。

```python
from openai import OpenAI
from getpass import getpass

client = OpenAI(
    base_url="https://api.deepseek.com",
    api_key=getpass("请输入 DeepSeek API Key：")
)

response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {
            "role": "user",
            "content": "法国的首都是哪里？"
        }
    ],
    max_tokens=200
)

print(response.choices[0].message.content)
```

#### 1. 修改的地方

| 参数 | 修改前 | 修改后 |
|---|---|---|
| base_url | `https://router.huggingface.co/v1` | `https://api.deepseek.com` |
| api_key | Hugging Face Token | DeepSeek API Key |
| model | `deepseek-ai/DeepSeek-V4.1-Flash` | `deepseek-flash` |

#### 2. 可选模型

根据 DeepSeek 最新官方文档，目前推荐使用以下模型名称。[官方文档](https://api-docs.deepseek.com/zh-cn/)

| 模型名称 | 对应模型 |
|---|---|
| `deepseek-flash` | DeepSeek-V4.1-Flash |
| `deepseek-v4-pro` | DeepSeek-V4-Pro |

日常学习 Agent 使用 `deepseek-flash` 就可以了。

#### 3. 如果不想每次都输入 Key

可以在 `.env` 文件中配置：

```env
DEEPSEEK_API_KEY=你的DeepSeek密钥
```

然后将初始化部分替换为：

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://api.deepseek.com",
    api_key=os.getenv("DEEPSEEK_API_KEY")
)
```

后面的模型调用代码保持不变即可。

---

## 3　模型、SDK、API 与推理服务商

> **补充导读**　先看请求地址决定交给谁，再看服务商映射决定如何找到后端。第 8 点后的追问保留完整模拟代码，里面的 get_providers、build_url 等是示意函数。

<a id="sdk"></a>

### 为什么能用 OpenAI 的包、DeepSeek 的模型和 HF 的 Key？

**回答 10**

你这个问题涉及大模型 API 调用中几个非常重要的概念：**SDK、API 接口、模型、API Key、推理服务商（Inference Provider）和路由（Router）**。

尤其是你以后要学习 Agent 开发，这些概念一定要区分清楚。我们就结合你前面运行的代码，逐条分析。

#### 1. 为什么接口用 OpenAI 的，模型可以用 DeepSeek 的，API Key 却是 Hugging Face 的？

首先看你的代码。

```python
from openai import OpenAI
from getpass import getpass

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=getpass("请输入 Hugging Face Token：")
)

response = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=[
        {
            "role": "user",
            "content": "法国的首都是哪里？"
        }
    ],
    max_tokens=200
)

print(response.choices[0].message.content)
```

将这段代码拆开来看。

| 代码 | 所属方 | 作用 |
|---|---|---|
| `from openai import OpenAI` | OpenAI | 提供 Python SDK |
| `base_url` | Hugging Face | 指定请求发送到哪里 |
| `api_key` | Hugging Face | 验证用户身份和调用权限 |
| `model` | DeepSeek | 指定使用哪个模型 |
| `chat.completions.create()` | OpenAI SDK | 按照约定的格式发送请求 |
| `messages` | 用户 | 提供模型的输入内容 |

这里最重要的一点是：

**你使用了 OpenAI 开发的 Python 工具包，但整个请求并没有发送给 OpenAI 的服务器。**

真正决定请求发送到哪里的参数是：

```python
base_url="https://router.huggingface.co/v1"
```

整个调用过程如下。

```mermaid
flowchart TD
    A["你的 Python 程序"] --> B["OpenAI SDK"]
    B -->|"按照 OpenAI API 格式发送请求"| C["Hugging Face Router"]
    C --> D["验证 Hugging Face Token 和额度"]
    D --> E["选择推理服务商"]
    E --> F["运行 DeepSeek 模型"]
    F --> G["返回生成结果"]
    G --> H["OpenAI SDK 解析结果"]
    H --> I["print 输出"]
```

在这个过程中，OpenAI 提供了客户端工具，Hugging Face 负责接收和转发请求，DeepSeek 提供模型，推理服务商负责运行模型。

---

#### 2. 这些东西可以分开使用，互不影响吗？

可以分开使用，但是**不能随意组合，彼此之间存在一定的约束关系。**

##### 2.1 SDK 可以相对独立地选择

SDK 全称为 Software Development Kit，即软件开发工具包。

例如：

```python
from openai import OpenAI
```

你可以将它理解为别人提前封装好的一套 Python 代码，帮助你完成：

1. 构造 HTTP 请求。
2. 设置身份验证信息。
3. 将 Python 数据转换成 JSON。
4. 向服务器发送请求。
5. 接收服务器返回的数据。
6. 将返回数据转换成 Python 对象。
7. 处理异常、超时和重试。

只要目标平台支持 OpenAI 的 API 格式，就可以在兼容范围内使用 OpenAI SDK。

例如：

```python
# 调用 OpenAI
client = OpenAI(
    base_url="https://api.openai.com/v1",
    api_key=openai_key
)
```

```python
# 调用 DeepSeek
client = OpenAI(
    base_url="https://api.deepseek.com",
    api_key=deepseek_key
)
```

```python
# 调用 Hugging Face
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=hf_token
)
```

你会发现，三个平台都可以使用同一个 `OpenAI` 类。

##### 2.2 base_url 和 API Key 通常需要配套

`base_url` 决定你访问哪个平台。

`api_key` 用于向该平台证明你的身份。

| base_url 所属平台 | API Key 所属平台 | 是否可行 |
|---|---|---|
| OpenAI | OpenAI | 可以 |
| DeepSeek | DeepSeek | 可以 |
| Hugging Face Router | Hugging Face | 可以 |
| OpenAI | DeepSeek | 通常不可以 |
| DeepSeek | Hugging Face | 通常不可以 |
| Hugging Face Router | OpenAI | 通常不可以 |

例如：

```python
client = OpenAI(
    base_url="https://api.deepseek.com",
    api_key="你的HuggingFace密钥"
)
```

DeepSeek 的服务器无法通过自己的身份验证系统识别这个 Hugging Face 密钥，通常就会返回身份验证错误。

##### 2.3 model 必须是当前平台支持的模型

例如你现在使用 DeepSeek 官方平台：

```python
base_url="https://api.deepseek.com"
```

那么就应该使用其官方支持的模型名称，例如：

```python
model="deepseek-flash"
```

而在 Hugging Face 平台，同一个模型系列可能使用这样的名称：

```python
model="deepseek-ai/DeepSeek-V4.1-Flash"
```

不同平台可以对同一模型使用不同的标识符。

你不能直接在 DeepSeek 官方接口中填写一个它没有提供的 Llama 模型名称。

##### 2.4 总结它们之间的约束关系

| 参数 | 能否独立选择 | 限制条件 |
|---|---|---|
| SDK | 可以 | 目标平台需要兼容其请求格式 |
| base_url | 可以 | 地址必须正确 |
| api_key | 有限制 | 必须被目标平台认可 |
| model | 有限制 | 必须是目标平台支持的模型标识 |
| messages | 有限制 | 必须符合接口的数据格式 |
| max_tokens | 有限制 | 必须符合模型和服务商的参数要求 |

---

#### 3. 什么是 OpenAI 兼容接口？

要理解这个问题，首先需要知道 API 是什么。

API 全称为 Application Programming Interface，即应用程序编程接口。

假设我们不使用 OpenAI SDK，直接使用 Python 的 `requests` 库调用 DeepSeek。

```python
import requests
from getpass import getpass

api_key = getpass("请输入DeepSeek API Key：")

url = "https://api.deepseek.com/chat/completions"

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

data = {
    "model": "deepseek-flash",
    "messages": [
        {
            "role": "user",
            "content": "法国的首都是哪里？"
        }
    ],
    "max_tokens": 200
}

response = requests.post(
    url,
    headers=headers,
    json=data,
    timeout=60
)

response.raise_for_status()

print(response.json()["choices"][0]["message"]["content"])
```

这段代码和你刚才成功运行的代码，在功能上基本相同。

对比一下。

| 使用 requests | 使用 OpenAI SDK |
|---|---|
| 手动拼接 URL | SDK 自动拼接 |
| 手动设置 headers | SDK 自动设置 |
| 手动设置 Authorization | 传入 api_key |
| 手动构造 JSON 请求 | 传入相应参数 |
| 手动发送 POST 请求 | 调用 `create()` |
| 手动解析 JSON | SDK 自动解析 |
| 字典方式获取结果 | 对象属性方式获取结果 |

OpenAI 制定了一套自己的大模型调用格式，包括：

- 请求地址的路径。
- 身份验证方式。
- 输入数据格式。
- 输出数据格式。
- 流式响应格式。
- 工具调用格式。

例如请求数据：

```json
{
    "model": "模型名称",
    "messages": [
        {
            "role": "user",
            "content": "法国的首都是哪里？"
        }
    ],
    "max_tokens": 200
}
```

返回数据的简化形式：

```json
{
    "choices": [
        {
            "message": {
                "role": "assistant",
                "content": "法国的首都是巴黎。"
            }
        }
    ]
}
```

由于 OpenAI 的使用者非常多，其他大模型平台为了降低开发者的迁移成本，也提供了相同或相近的 API 格式。

这就是所谓的 **OpenAI 兼容接口（OpenAI-compatible API）**。

因此，你可以继续使用：

```python
client.chat.completions.create()
```

以及：

```python
response.choices[0].message.content
```

只需要根据平台修改地址、密钥和模型名称。

不过，兼容并不意味着所有功能完全一致。例如某个平台可能支持 `chat.completions`，却不支持 `responses`，这也是你之前使用 Codex 接入 DeepSeek 时遇到 `/responses` 404 这类问题的一种可能原因。

---

#### 4. 什么是推理服务商（Inference Provider）？

首先理解什么是推理（Inference）。

大模型主要有两个阶段。

| 阶段 | 英文 | 作用 |
|---|---|---|
| 训练 | Training | 利用数据学习模型参数 |
| 推理 | Inference | 利用训练好的模型生成结果 |

例如 DeepSeek 团队训练出了一个模型。

这个模型本质上包含大量已经训练好的参数。

但是仅仅拥有模型参数，还不能直接提供在线问答服务，还需要：

1. 准备 GPU 等计算资源。
2. 将模型参数加载到显存中。
3. 部署模型推理程序。
4. 接收用户请求。
5. 执行模型计算。
6. 将计算结果返回给用户。
7. 管理并发、显存、负载和请求队列。

负责提供这些模型运行服务的公司或平台，就叫作**推理服务商**。

例如：

| 推理服务商 | 说明 |
|---|---|
| hf-inference | Hugging Face 自己的推理服务 |
| Together AI | 第三方模型推理服务商 |
| DeepInfra | 第三方模型推理服务商 |
| Fireworks AI | 第三方模型推理服务商 |
| DeepSeek 官方 | 提供自家模型的推理服务 |
| OpenAI 官方 | 提供自家模型的推理服务 |

这里有一个非常重要的概念：

**模型的开发者和模型的运行者可以是不同的公司。**

例如某个开源模型由 DeepSeek 训练并发布，其他有条件的公司也可以在遵守模型许可的前提下部署它，向用户提供推理服务。

甚至你自己通过 Ollama 在电脑上部署一个开源模型，也可以成为这个模型的本地推理服务提供者。

---

#### 5. 为什么同一个模型可以有多个推理服务商？

假设 DeepSeek 发布了一个开放权重的模型，多个公司都可以部署它。

```mermaid
flowchart TD
    A["DeepSeek 开发并发布模型"] --> B["模型权重"]
    B --> C["DeepSeek 官方部署"]
    B --> D["第三方服务商 A 部署"]
    B --> E["第三方服务商 B 部署"]
    B --> F["个人本地部署"]
    C --> G["官方推理服务"]
    D --> H["第三方推理服务"]
    E --> I["第三方推理服务"]
    F --> J["Ollama 本地服务"]
```

虽然使用的是同一系列的模型，但是不同的服务商可能存在以下差异。

| 对比项目 | 服务商 A | 服务商 B |
|---|---|---|
| 使用模型 | 相同 | 相同 |
| GPU 配置 | 不同 | 不同 |
| 推理速度 | 不同 | 不同 |
| 调用价格 | 不同 | 不同 |
| 最大上下文长度 | 可能不同 | 可能不同 |
| 量化精度 | 可能不同 | 可能不同 |
| 并发限制 | 不同 | 不同 |
| 工具调用支持 | 可能不同 | 可能不同 |

因此，即使模型名称相同，不同服务商提供的实际体验也可能存在差异。

---

#### 6. 什么是自动服务商匹配？

回到你最开始使用的代码。

```python
from huggingface_hub import InferenceClient

client = InferenceClient(
    model="meta-llama/Llama-3.3-70B-Instruct",
    provider="auto",
    token=token
)
```

重点是这一行：

```python
provider="auto"
```

这里的 `auto` 表示自动选择推理服务商。

假设 Hugging Face 平台上某个模型有以下三个服务商提供推理服务。

| 服务商 | 是否支持该模型 | 当前状态 |
|---|---|---|
| 服务商 A | 支持 | 正常 |
| 服务商 B | 支持 | 正常 |
| 服务商 C | 不支持 | 正常 |

当你设置：

```python
provider="auto"
```

系统就会根据模型、任务类型、服务商可用状态以及路由策略等因素，自动选择合适的服务商。

可以将其简化理解为以下过程。

```mermaid
flowchart TD
    A["指定模型"] --> B["查询模型对应的服务商"]
    B --> C["检查任务类型和可用状态"]
    C --> D{"是否存在可用服务商"}
    D -->|"有"| E["根据路由策略选择服务商"]
    D -->|"没有"| F["No Inference Provider available"]
    E --> G["发送推理请求"]
    G --> H["返回结果"]
```

如果你想自己指定服务商，也可以写成：

```python
client = InferenceClient(
    model="模型名称",
    provider="together",
    token=token
)
```

或者：

```python
client = InferenceClient(
    model="模型名称",
    provider="hf-inference",
    token=token
)
```

前提是对应的服务商确实支持这个模型和任务类型。

---

#### 7. 我之前使用的服务商到底是谁？

我们按照你之前的操作顺序来分析。

##### 7.1 第一次报错

```python
Bad request: Model not supported by provider hf-inference
```

你的请求地址是：

```text
https://router.huggingface.co/hf-inference/models/meta-llama/Llama-3.3-70B-Instruct
```

这次可以明确判断：

| 项目 | 内容 |
|---|---|
| SDK | huggingface_hub |
| 请求平台 | Hugging Face |
| 模型开发者 | Meta |
| 模型 | Llama-3.3-70B-Instruct |
| 目标推理服务商 | hf-inference |
| 失败原因 | 该服务商不支持这个模型 |

##### 7.2 第二次报错

修改成：

```python
provider="auto"
```

然后出现：

```python
ValueError: No Inference Provider available for model ...
```

这次客户端没有找到可用的推理服务商。

因此无法确定一个实际运行模型的服务商，请求在服务商匹配阶段就失败了。

##### 7.3 第三次报错

我们将代码修改为：

```python
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=hf_token
)
```

随后出现：

```python
APIStatusError: Error code: 402
```

这次请求已经发送给 Hugging Face Router，返回了需要付费的错误。

但是，仅凭这个错误无法判断 Hugging Face 最终选择了哪个底层推理服务商，也不能证明模型已经实际运行。

##### 7.4 最后一次成功运行

```python
client = OpenAI(
    base_url="https://api.deepseek.com",
    api_key=deepseek_key
)
```

```python
model="deepseek-flash"
```

这次你直接访问 DeepSeek 官方平台，使用 DeepSeek 官方提供的推理服务。

##### 7.5 四次调用对比

| 项目 | 第一次 | 第二次 | 第三次 | 第四次 |
|---|---|---|---|---|
| SDK | HF SDK | HF SDK | OpenAI SDK | OpenAI SDK |
| 请求平台 | Hugging Face | Hugging Face | Hugging Face | DeepSeek |
| API Key | HF | HF | HF | DeepSeek |
| 模型 | Llama | Llama / DeepSeek | DeepSeek | DeepSeek |
| 推理服务商 | hf-inference | 自动匹配失败 | 未确定 | DeepSeek 官方 |
| 结果 | 400 | ValueError | 402 | 成功 |

---

#### 8. 为什么换成 OpenAI 兼容接口，就可以跳过 InferenceClient 的自动匹配流程？

这是你这几个问题中比较核心的一个。

之前我说的这句话需要更准确地解释。

**跳过的是 `InferenceClient` 在客户端执行的服务商匹配逻辑，服务端仍然需要选择实际运行模型的服务商。**

##### 第一种方式：使用 InferenceClient

```python
client = InferenceClient(
    provider="auto",
    model="模型名称",
    token=token
)
```

在你遇到报错的调用路径中，SDK 需要获取模型和服务商之间的映射信息，才能为相应的任务构造请求。

简化流程如下：

```mermaid
flowchart TD
    A["你的 Python 程序"] --> B["InferenceClient"]
    B --> C["获取模型与服务商映射"]
    C --> D{"匹配成功？"}
    D -->|"否"| E["客户端抛出 ValueError"]
    D -->|"是"| F["构造推理请求"]
    F --> G["Hugging Face 路由服务"]
    G --> H["推理服务商运行模型"]
```

##### 第二种方式：使用 OpenAI SDK

```python
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=token
)
```

OpenAI SDK 并不需要在本地理解 Hugging Face 有哪些推理服务商。

它只负责按照约定的格式，将请求发送到：

```text
https://router.huggingface.co/v1/chat/completions
```

然后由 Hugging Face 的服务端处理路由。

```mermaid
flowchart TD
    A["你的 Python 程序"] --> B["OpenAI SDK"]
    B --> C["直接发送标准对话请求"]
    C --> D["Hugging Face Router"]
    D --> E["身份验证、计费检查和服务商路由"]
    E --> F["推理服务商运行模型"]
    F --> G["返回结果"]
```

两者的区别如下。

| 对比项 | InferenceClient | OpenAI SDK + HF Router |
|---|---|---|
| 客户端是否需要理解 HF 服务商映射 | 取决于具体调用路径，你之前的路径需要 | 不需要 |
| 是否经过 Hugging Face | 是 | 是 |
| 是否需要底层推理服务商 | 需要 | 需要 |
| 是否需要有效调用权限 | 需要 | 需要 |
| 是否可以绕过计费 | 不可以 | 不可以 |

所以，你之前从 `ValueError` 变成了 `402`，是因为调用路径发生了变化，暴露出了另一个问题。

---

<a id="mapping"></a>

### 追问第 8 点：为什么前者要映射，后者就不用？

**回答 11**

你这里产生疑惑，可能是因为我之前没有解释清楚**为什么需要映射，以及这个映射过程究竟发生在哪里**。

实际上，两种方式都需要解决“这个模型由哪个服务商运行”的问题，区别在于由谁来解决这个问题。

我们从代码底层的执行逻辑来理解。

#### 1. 首先，什么是服务商映射？

映射（Mapping）可以简单理解为一种对应关系。

假设 Hugging Face 平台维护着这样一张表（以下为模拟数据）。

| 模型 | 推理服务商 | 是否可用 |
|---|---|---|
| DeepSeek | Together AI | 是 |
| DeepSeek | DeepInfra | 是 |
| DeepSeek | hf-inference | 否 |
| Llama | Together AI | 是 |
| Llama | DeepInfra | 是 |
| Qwen | hf-inference | 是 |

如果用你熟悉的 Python 字典来表示，可以写成：

```python
provider_mapping = {
    "DeepSeek": ["together", "deepinfra"],
    "Llama": ["together", "deepinfra"],
    "Qwen": ["hf-inference"]
}
```

当你想调用 DeepSeek 时：

```python
model = "DeepSeek"

providers = provider_mapping.get(model, [])

print(providers)
```

输出：

```python
["together", "deepinfra"]
```

这就是一次简单的映射查询。

通过模型名称，找到对应的推理服务商。

实际上 Hugging Face 确实提供了一个叫作 `inferenceProviderMapping` 的属性，里面还包含服务商名称、模型标识、支持的任务类型、运行状态等信息。[官方文档](https://huggingface.co/docs/inference-providers/hub-api)

---

#### 2. 第一种方式为什么需要映射？

你最开始使用的是 Hugging Face 自己开发的 SDK。

```python
from huggingface_hub import InferenceClient

client = InferenceClient(
    model="meta-llama/Llama-3.3-70B-Instruct",
    provider="auto",
    token=token
)
```

注意这个参数：

```python
provider="auto"
```

在你之前遇到报错的调用路径中，`InferenceClient` 需要根据模型信息确定如何调用对应的推理服务商。

为什么要这么做？

因为不同的服务商可能拥有不同的：

- 请求地址
- 模型名称
- 请求参数
- 数据格式
- 返回结果格式
- 支持的任务类型

假设不同服务商要求的请求地址如下（仅作示意）。

```python
# 服务商 A
https://router.huggingface.co/provider_A/...

# 服务商 B
https://router.huggingface.co/provider_B/...

# 服务商 C
https://router.huggingface.co/provider_C/...
```

如果 SDK 要构造这种包含服务商名称的请求地址，它就必须提前知道应该使用哪个服务商。

我们可以用一段**简化的模拟源码**来理解这个过程。

```python
class InferenceClient:

    def __init__(self, model, provider, token):
        self.model = model
        self.provider = provider
        self.token = token

    def chat_completion(self, messages):

        # 1. 判断是否需要自动选择服务商
        if self.provider == "auto":

            # 2. 向 Hugging Face 查询模型对应的服务商
            providers = get_providers(self.model)

            # 3. 判断是否存在可用的服务商
            if not providers:
                raise ValueError(
                    f"No Inference Provider available "
                    f"for model {self.model}"
                )

            # 4. 选择一个服务商
            provider = providers[0]

        else:
            provider = self.provider

        # 5. 根据服务商构造请求
        url = build_url(provider, self.model)

        # 6. 发送推理请求
        response = send_request(url, messages)

        return response
```

你重点关注第 2、3、4 步。

```python
providers = get_providers(self.model)
```

```python
if not providers:
    raise ValueError(...)
```

```python
provider = providers[0]
```

这几个步骤就是客户端参与服务商匹配的过程。

##### 执行流程

```mermaid
sequenceDiagram
    participant A as 你的电脑
    participant B as HF 模型信息服务
    participant C as HF 推理路由
    participant D as 推理服务商

    A->>B: 查询该模型有哪些服务商
    B-->>A: 返回服务商映射信息
    A->>A: 匹配服务商并构造请求
    A->>C: 发送推理请求
    C->>D: 转发请求
    D-->>C: 返回模型结果
    C-->>A: 返回结果
```

如果查询到的服务商列表为空，程序就可能在发送真正的推理请求之前报错。

这也解释了你之前遇到的：

```python
ValueError: No Inference Provider available for model ...
```

---

#### 3. 第二种方式为什么不需要客户端映射？

再看我们后来使用的代码。

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=token
)
```

```python
response = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=[
        {"role": "user", "content": "法国的首都是哪里？"}
    ]
)
```

注意这里，我们已经明确指定了一个统一的请求地址。

```python
base_url="https://router.huggingface.co/v1"
```

当你调用：

```python
client.chat.completions.create()
```

SDK 会在 `base_url` 后面拼接：

```python
/chat/completions
```

最终得到：

```text
https://router.huggingface.co/v1/chat/completions
```

这个地址不包含任何具体的推理服务商名称。

无论你调用 DeepSeek、Llama 还是 Qwen，只要是通过这个统一的对话接口，请求地址都可以保持一致。

变化的是请求体中的 `model` 参数。

##### 调用 DeepSeek

```python
data = {
    "model": "deepseek-ai/DeepSeek-V4.1-Flash",
    "messages": [...]
}
```

##### 调用 Llama

```python
data = {
    "model": "meta-llama/Llama-3.3-70B-Instruct",
    "messages": [...]
}
```

OpenAI SDK 只需要把这些数据发送给 Hugging Face 即可。

它甚至不需要知道 Hugging Face 平台上存在 Together AI、DeepInfra 这些服务商。

同样，我们用简化的模拟源码来理解。

```python
class OpenAIClient:

    def __init__(self, base_url, api_key):
        self.base_url = base_url
        self.api_key = api_key

    def create(self, model, messages):

        # 1. 拼接统一的请求地址
        url = self.base_url + "/chat/completions"

        # 2. 构造请求数据
        data = {
            "model": model,
            "messages": messages
        }

        # 3. 直接发送请求
        response = send_request(url, data)

        return response
```

你会发现，这里没有出现：

```python
providers = get_providers(model)
```

也没有出现：

```python
provider = providers[0]
```

因为这些工作交给了 Hugging Face 的服务器处理。

##### 执行流程

```mermaid
sequenceDiagram
    participant A as 你的电脑
    participant B as HF Router
    participant C as 推理服务商

    A->>B: 发送模型名称和用户问题
    B->>B: 查询并匹配推理服务商
    B->>C: 转发推理请求
    C-->>B: 返回模型结果
    B-->>A: 返回结果
```

---

#### 4. 那第二种方式的映射代码去哪了？

这就是整个问题的关键。

映射逻辑可以在 Hugging Face 的服务器端执行。

假设 Hugging Face 服务器端的程序如下（模拟代码）。

```python
provider_mapping = {
    "DeepSeek": ["together", "deepinfra"],
    "Llama": ["together", "deepinfra"],
    "Qwen": ["hf-inference"]
}


def huggingface_router(request):

    # 1. 获取客户端传来的模型名称
    model = request["model"]

    # 2. 获取用户输入
    messages = request["messages"]

    # 3. 查询可用的服务商
    providers = provider_mapping.get(model, [])

    # 4. 判断是否有可用服务商
    if not providers:
        return {"error": "没有可用的推理服务商"}

    # 5. 选择服务商
    provider = providers[0]

    # 6. 调用对应的服务商
    result = call_provider(provider, model, messages)

    # 7. 返回结果
    return result
```

你可以看到，之前模拟代码中的映射逻辑仍然存在，只不过执行这些代码的计算机变了。

| 对比项 | 第一种方式 | 第二种方式 |
|---|---|---|
| 映射信息由谁维护 | Hugging Face | Hugging Face |
| 谁负责查询和匹配 | 本地 SDK 参与 | HF 服务器负责 |
| 映射逻辑在哪里执行 | 你的电脑参与执行 | HF 服务器执行 |
| 本地是否需要获取服务商信息 | 需要 | 不需要 |
| 是否需要实际推理服务商 | 需要 | 需要 |
| 是否需要调用额度 | 需要 | 需要 |

这里描述的是你之前遇到的两条调用路径，具体实现也会随 SDK 版本和任务类型变化。

---

#### 5. 两种方式最直观的区别

把两种方式放在一张图中，你就比较容易理解了。

```mermaid
flowchart TB
    subgraph A["第一种方式：InferenceClient"]
        direction TB
        A1["你的电脑接收模型名称"]
        A2["你的电脑获取服务商映射"]
        A3["你的电脑匹配服务商"]
        A4["发送推理请求"]
        A5["HF 路由转发请求"]
        A6["服务商运行模型"]
        A1 --> A2 --> A3 --> A4 --> A5 --> A6
    end

    subgraph B["第二种方式：OpenAI SDK"]
        direction TB
        B1["你的电脑接收模型名称"]
        B2["直接发送统一格式的请求"]
        B3["HF 服务器查询服务商映射"]
        B4["HF 服务器匹配服务商"]
        B5["HF 路由转发请求"]
        B6["服务商运行模型"]
        B1 --> B2 --> B3 --> B4 --> B5 --> B6
    end

    style A2 fill:#FFE0A3,color:#222
    style A3 fill:#FFE0A3,color:#222
    style B3 fill:#B9E5CA,color:#222
    style B4 fill:#B9E5CA,color:#222
```

黄色部分代表客户端参与的匹配逻辑，绿色部分代表服务器端的匹配逻辑。

---

#### 6. 为什么 Hugging Face 要提供两种不同的调用方式？

因为两者的设计目的有所不同。

##### InferenceClient

Hugging Face 自己开发的 SDK，需要支持更加丰富的任务，例如：

```python
client.text_generation()          # 文本生成
client.chat_completion()          # 对话生成
client.text_to_image()            # 文本生成图片
client.image_to_text()            # 图片生成文本
client.feature_extraction()       # 特征提取
client.text_classification()      # 文本分类
```

不同任务可能由不同的服务商提供，而且请求格式可能存在较大差异。

所以 SDK 需要具备一定的服务商适配能力。

##### OpenAI SDK + HF Router

这种方式主要是为了让已经使用 OpenAI API 格式的开发者能够方便地迁移到 Hugging Face 平台。

客户端只需要遵守统一的接口规范，服务器负责处理不同服务商之间的差异。

因此客户端的调用逻辑更加简单。

另外，`provider="auto"` 也并不必然意味着所有匹配工作都在本地完成。具体由客户端还是服务器处理，取决于 SDK 的实现和调用路径。

---

#### 7. 用生活中的例子再理解一下

假设你现在要打车。

##### 第一种方式：客户端参与匹配

1. 你打开手机打车软件。
2. 手机向平台查询附近有哪些司机。
3. 平台向手机返回可用司机列表。
4. 手机根据一定的规则选择司机。
5. 手机向平台提交包含司机信息的订单。
6. 司机接单。

如果手机没有获取到司机列表，就无法继续下单。

##### 第二种方式：服务器端匹配

1. 你打开手机打车软件。
2. 手机直接将出发地和目的地发送给平台。
3. 平台服务器查询附近有哪些司机。
4. 平台服务器自动匹配司机。
5. 司机接单。

在第二种方式中，你的手机完全不需要提前获取司机列表。

但是两种方式最终都需要一名司机来完成订单。

---

**所以，回到你最开始的问题，为什么前者需要映射，后者不需要？**

更准确的说法应该是：

> 第一种方式中，客户端需要参与确定请求应该如何发送给哪个服务商；第二种方式中，客户端只需要知道统一的请求地址，具体由哪个服务商处理请求，交给服务器决定。

二者本质上体现了软件开发中一个很常见的设计问题——**客户端与服务端的职责划分（Client-Server Responsibility）**。

<a id="provider"></a>

### 接回第 9～11 点：接口就是服务商吗？对开发 Agent 有什么意义？

**回答 10**

#### 9. 接口就是服务商吗？

接口和服务商是两个不同层面的概念。

- **接口（API）**：规定外部程序如何请求某项服务。
- **服务商（Provider）**：实际提供某项服务的主体。
- **接口地址（Endpoint）**：访问某项服务的具体网络地址。
- **路由器（Router）**：负责将请求分配给合适的服务商。

一个服务商可以提供多个接口，一个接口背后也可以连接多个服务商。

##### 情况一：一个服务商提供多个接口

```mermaid
flowchart TD
    A["某个模型服务商"] --> B["对话生成接口"]
    A --> C["模型列表接口"]
    A --> D["文本向量接口"]
    A --> E["图像生成接口"]
```

##### 情况二：一个接口连接多个服务商

```mermaid
flowchart TD
    A["Python 程序"] --> B["统一 API 接口"]
    B --> C["Router"]
    C --> D["服务商 A"]
    C --> E["服务商 B"]
    C --> F["服务商 C"]
```

Hugging Face Router 就属于第二种情况。

DeepSeek 官方平台则同时承担了模型开发者、API 平台和推理服务商等多个角色。

---

#### 10. 用一个生活中的例子理解所有概念

我们可以用外卖平台来类比。

假设你想点一份宫保鸡丁。

| 大模型相关概念 | 外卖场景中的对应物 |
|---|---|
| 用户 | 点外卖的人 |
| Python 程序 | 你的下单程序 |
| SDK | 帮你填写并提交订单的软件 |
| API | 下单规则和数据格式 |
| base_url | 外卖平台的入口地址 |
| API Key | 你的账号身份凭证 |
| Hugging Face | 外卖聚合平台 |
| Router | 订单分配系统 |
| Model | 宫保鸡丁的制作配方 |
| 模型开发者 | 配方研发者 |
| Inference Provider | 实际做菜的餐厅 |
| GPU | 厨房设备 |
| Inference | 做菜的过程 |
| Prompt | 你提出的口味要求 |
| Response | 最终送到你手中的菜 |
| Token 费用 | 本次订单的费用 |

当你通过 Hugging Face 调用模型时，相当于通过外卖平台下单，由平台寻找能够制作这道菜的餐厅。

当你直接调用 DeepSeek 官方 API 时，相当于直接向研发这道菜的餐厅下单。

而你使用 OpenAI SDK，相当于使用一套通用的下单软件，只要商家支持相同的下单格式，就可以使用它。

---

#### 11. 对以后学习 Agent 有什么意义？

你之前学习的 Hello Agents 中，应该见过类似这样的代码。

```python
class HelloAgentsLLM:

    def __init__(self, model, api_key, base_url, timeout=60):

        self.model = model

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout
        )
```

现在你应该能够理解，为什么初始化大模型客户端时，要将这三个参数单独提取出来。

```python
model
api_key
base_url
```

因为开发者希望将底层模型调用和上层 Agent 的业务逻辑分离。

```mermaid
flowchart TD
    A["Agent"] --> B["任务规划、记忆、工具调用"]
    B --> C["HelloAgentsLLM"]
    C --> D["OpenAI 兼容 SDK"]
    D --> E["DeepSeek"]
    D --> F["OpenAI"]
    D --> G["Hugging Face"]
    D --> H["Ollama"]
```

以后你自己开发 Agent 时，只要各平台的接口及所需功能兼容，就可以通过修改配置替换底层模型，而无需重新编写整个 Agent。

**最后，记住以下六句话。**

1. SDK 决定你用什么工具发送请求。
2. API 决定你按照什么规则发送请求。
3. base_url 决定你的请求发送到哪里。
4. API Key 决定你以什么身份访问该平台。
5. Model 决定你希望调用哪个模型。
6. Inference Provider 决定由谁实际提供模型运行的计算服务。

---

## 4　课程原理与 CodeAgent 运行过程

> **补充导读**　这一章把原教程第九节的时间查询时序图提前到 CodeAgent 概念之后。紧接着用本地库存问题解释时序图中每条消息由谁发送。

<a id="course"></a>

### 这篇中英文教程到底想教什么？为什么引入 smolagents？

**回答 12**

我对照阅读了你发的[中文版教程](https://huggingface.co/learn/agents-course/zh-CN/unit1/tutorial)和[英文版教程](https://huggingface.co/learn/agents-course/en/unit1/tutorial)。

这篇文章的标题是 **Let's Create Our First Agent Using smolagents（使用 smolagents 创建我们的第一个智能体）**。

我觉得你没看懂有几个原因：

1. 这篇教程从前面的 Agent 底层原理突然跳到了框架的使用，中间省略了很多实现细节。
2. 它将 Agent 开发、模型调用、工具定义、项目部署、前端界面混在了一起讲。
3. 它默认读者已经了解 Hugging Face Spaces 的使用方式。
4. 很多代码只告诉你怎么写，没有解释为什么这么写，以及代码之间有什么联系。

所以我重新组织一下这篇文章的逻辑，结合你之前学习的 ReAct、ToolExecutor 和 DeepSeek API，按照从原理到代码的顺序给你讲解。

---

#### 一、这篇文章到底想教你什么？

其实整篇文章的核心目标可以概括成一句话：

**使用现成的 Agent 框架，将大语言模型、外部工具、系统提示词组合起来，构建一个能够自主调用工具完成任务的智能体。**

例如，你现在已经能够调用 DeepSeek 了。

```python
response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {
            "role": "user",
            "content": "法国的首都是哪里？"
        }
    ]
)
```

DeepSeek 可以直接回答：

```text
法国的首都是巴黎。
```

但是如果你问：

```text
现在纽约的准确时间是多少？
```

一个没有接入实时时钟的语言模型无法可靠地知道当前时间。

假设我们提供一个 Python 函数。

```python
import datetime
import pytz

def get_current_time(timezone):
    tz = pytz.timezone(timezone)
    return datetime.datetime.now(tz)
```

现在我们希望模型能够完成以下操作：

1. 理解用户想查询纽约时间。
2. 判断需要使用时间查询工具。
3. 确定纽约对应的时区为 `America/New_York`。
4. 生成调用工具的代码。
5. 由程序执行代码并获得真实时间。
6. 根据返回结果组织最终答案。

这就是这篇文章想让你实现的功能。

```mermaid
flowchart TD
    A["用户提出问题"] --> B["Agent"]
    B --> C["大语言模型分析任务"]
    C --> D{"是否需要调用工具"}
    D -->|"需要"| E["生成工具调用代码"]
    E --> F["执行 Python 代码"]
    F --> G["获得执行结果 Observation"]
    G --> C
    D -->|"任务已完成"| H["返回最终答案"]
```

实际上，这就是你前面学习的 **ReAct 循环**。

---

#### 二、为什么要引入 smolagents？

##### 2.1 回顾之前手动实现 Agent 的方式

你之前学习过类似这样的系统提示词。

```python
system_message = """
You are an AI assistant.

You have access to the following tools:
Tool Name: calculator

Thought:
Action:
Observation:
Final Answer:
"""
```

还学习过类似这样的工具管理器。

```python
class ToolExecutor:

    def __init__(self):
        self.tools = {}

    def registerTool(self, name, description, func):
        self.tools[name] = {
            "description": description,
            "func": func
        }

    def getTool(self, name):
        return self.tools.get(name, {}).get("func")
```

以及解析模型输出的代码。

```python
def _parse_output(self, text):
    ...
```

```python
def _parse_action(self, action_text):
    ...
```

如果要自己从零开始实现一个 Agent，你需要解决很多问题。

1. 如何调用大语言模型。
2. 如何编写系统提示词。
3. 如何注册工具。
4. 如何将工具信息告诉模型。
5. 如何解析模型输出。
6. 如何调用对应的 Python 函数。
7. 如何将工具执行结果返回给模型。
8. 如何保存历史对话。
9. 如何控制循环次数。
10. 如何判断任务是否完成。
11. 如何处理执行过程中出现的异常。

每次创建一个 Agent 都重新写一遍这些代码，显然比较麻烦。

于是就有了 Agent 框架。

##### 2.2 smolagents 是什么？

`smolagents` 是 Hugging Face 开发的一个轻量级智能体开发框架。

它将上述很多通用功能进行了封装，让开发者能够将精力放在模型选择、工具设计和智能体行为上。[英文课程](https://huggingface.co/learn/agents-course/en/unit1/tutorial)

你可以理解为：

| 之前自己实现的功能 | smolagents 中对应的功能 |
|---|---|
| HelloAgentsLLM | 模型封装类 |
| ToolExecutor | 工具管理机制 |
| registerTool() | `@tool` 和 `tools` 参数 |
| system_message | 系统提示词模板 |
| _parse_output() | 模型输出解析机制 |
| _parse_action() | 动作解析机制 |
| while 循环 | Agent 内部执行循环 |
| 最大循环次数 | `max_steps` |
| Observation | 工具执行结果及反馈 |
| Final Answer | `final_answer` |
| 完整 ReActAgent 类 | `CodeAgent` 等 Agent 类 |

所以使用框架之后，一个简单的 Agent 可以缩减为：

```python
agent = CodeAgent(
    model=model,
    tools=[calculator, get_current_time],
    max_steps=6
)

agent.run("现在纽约几点？")
```

你不用自己再去实现完整的执行循环。

---

#### 三、这篇文章最重要的概念：CodeAgent

原文中有一段非常重要，但中文版可能读起来比较抽象。

它的大意是，smolagents 重点介绍了一种通过生成代码执行动作，并通过执行代码获得观察结果的智能体。[英文课程](https://huggingface.co/learn/agents-course/en/unit1/tutorial)

这里需要结合你之前学习的 ReAct Agent 来理解。

##### 3.1 之前学习的 Agent

假设用户输入：

```text
计算 12345 乘以 6789 的结果。
```

传统的基于文本格式的 ReAct Agent，可能生成这样的动作：

```text
Action: calculator[12345, 6789]
```

然后你需要使用正则表达式解析。

```python
match = re.match(
    r"(\w+)\[(.*)\]",
    action_text
)
```

得到：

```python
tool_name = "calculator"

tool_input = "12345, 6789"
```

接着找到工具：

```python
tool = tool_executor.getTool(tool_name)
```

最后将参数转换为整数并执行：

```python
result = tool(12345, 6789)
```

得到：

```text
83810205
```

再将结果返回给模型。

##### 3.2 CodeAgent 的执行方式

CodeAgent 可以让大语言模型直接生成 Python 代码。

例如：

```python
result = calculator(12345, 6789)

print(result)
```

框架中的代码执行器运行这段代码，获取结果。

```text
83810205
```

模型可以根据结果继续生成动作，或者调用：

```python
final_answer(result)
```

完成任务。

##### 3.3 两者的区别

| 对比项 | 传统文本格式 ReAct | CodeAgent |
|---|---|---|
| 动作表达方式 | 特定格式的字符串 | Python 代码 |
| 动作示例 | `calculator[2,3]` | `calculator(2,3)` |
| 动作解析 | 正则表达式等 | 代码提取与解释执行 |
| 工具执行 | 根据名称查找函数 | 通过代码调用工具 |
| 条件判断 | 通常由外部程序控制 | 可以生成 if 语句 |
| 循环处理 | 通常由外部程序控制 | 可以生成 for 循环 |
| 多个工具组合 | 可能需要多次交互 | 可以在一个代码块中组合 |

例如用户提出一个更复杂的问题：

```text
分别计算以下三组数字的乘积，然后求和。
(12, 15)
(23, 18)
(32, 24)
```

CodeAgent 可以生成：

```python
numbers = [
    (12, 15),
    (23, 18),
    (32, 24)
]

total = 0

for a, b in numbers:
    total += calculator(a, b)

final_answer(total)
```

这就是 CodeAgent 的优势之一。

**模型可以利用编程语言本身的变量、循环、条件判断等能力来组织多个动作。**

当然，代码执行也会引入安全风险，因此实际框架会对执行环境、可导入的模块等进行限制。使用时也应该注意代码执行权限。

---

<a id="sequence"></a>

### 查询纽约时间和乘积时，模型、执行器如何交互？

**回答 12**

> **补充说明**　图示是一种可能的顺序。模型也能在同一段代码里直接把工具结果交给 final_answer，不一定需要第二次模型调用。

#### 九、完整模拟一次 Agent 的执行过程

假设我们已经完成了如下配置。

```python
agent = CodeAgent(
    model=model,
    tools=[
        calculator,
        get_current_time_in_timezone
    ],
    max_steps=6
)
```

现在用户提出：

```python
agent.run(
    "帮我查询纽约当前时间，并计算123与456的乘积。"
)
```

我们模拟一下内部可能发生的过程。

##### 第一步：接收任务

Agent 获取用户的输入。

```text
帮我查询纽约当前时间，并计算123与456的乘积。
```

##### 第二步：将工具信息和任务发送给模型

框架会根据系统提示词和工具列表，构建模型可以理解的输入信息，主要包含：

```text
可使用的工具

1. calculator
   功能：计算两个整数的乘积
   参数：a、b

2. get_current_time_in_timezone
   功能：查询指定时区的当前时间
   参数：timezone

3. final_answer
   功能：提交最终答案
```

##### 第三步：模型生成执行代码

模型可能一次生成以下代码。

```python
time_result = get_current_time_in_timezone(
    "America/New_York"
)

number_result = calculator(123, 456)

print(time_result)
print(number_result)
```

##### 第四步：执行器执行代码

Python 实际执行上述函数。

假设获取到以下结果：

```text
America/New_York 当前时间为 2026-12-23 02:30:00
56088
```

时间为模拟示例。

##### 第五步：Observation

框架将工具执行结果作为观察信息反馈给大语言模型。

模型现在拥有了真实的时间查询结果和计算结果。

##### 第六步：生成最终答案

模型可以生成：

```python
final_answer(
    f"纽约时间为{time_result}，123与456的乘积为{number_result}。"
)
```

##### 第七步：结束循环

框架识别到 `final_answer`，结束本次任务。

整个过程如下。

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as CodeAgent
    participant L as DeepSeek
    participant T as Python工具

    U->>A: 查询纽约时间并计算乘积
    A->>L: 发送任务、提示词和工具说明
    L-->>A: 生成Python调用代码
    A->>T: 执行时间查询工具
    T-->>A: 返回当前时间
    A->>T: 执行乘法工具
    T-->>A: 返回56088
    A->>L: 反馈Observation
    L-->>A: 生成final_answer调用
    A-->>U: 返回最终答案
```

你会发现，整个过程仍然符合之前学习的：

**Thought → Action → Observation → Final Answer**

只是其中的很多代码已经被 smolagents 封装起来了。

---

<a id="agent"></a>

### 图中的 CodeAgent 具体是什么？模型为什么不能独自完成所有步骤？

**回答 13**

> **补充说明**　库存示例里的普通函数用于解释本地调用。实际传给 CodeAgent 前请补上类型、参数说明和 @tool；若业务上要区分“查无此 SKU”和“库存为零”，不要给两者返回相同的 0。

你对 Agent 的理解其实已经基本正确了，只是还缺少一个非常重要的环节——**谁来控制整个智能体的运行过程？**

你现在的理解是：

$$
\text{Agent}=\text{大语言模型}+\text{工具}
$$

这个理解从功能层面来说没有问题，但是从程序实现的角度来看，还需要进一步补充。

我们分两个问题来讲。

#### 一、CodeAgent 究竟是什么？

##### 1. 先分析一下你的理解

你刚才说：

> 用户发出请求，DS 分析请求并制定运行步骤和每一步的工具调用，以及代码编写，实际调用工具，然后根据结论总结回答，再输出给用户。

这里绝大部分是正确的，但是有一个非常关键的地方需要区分。

**DeepSeek 可以决定调用什么工具，也可以编写调用工具的代码，但是在我们当前的 API 调用方式中，DeepSeek 本身不会执行你电脑上的 Python 代码。**

我们将你刚才描述的过程拆开来看。

| 步骤 | 具体操作 | 实际执行者 |
|---|---|---|
| 1 | 接收用户输入 | CodeAgent |
| 2 | 将用户问题、工具说明、提示词发送给模型 | CodeAgent |
| 3 | 理解用户需求 | DeepSeek |
| 4 | 制定解决方案 | DeepSeek |
| 5 | 判断需要使用哪些工具 | DeepSeek |
| 6 | 编写工具调用代码 | DeepSeek |
| 7 | 提取模型生成的代码 | CodeAgent |
| 8 | 实际执行代码 | CodeAgent 管理的代码执行器 |
| 9 | 获取工具返回结果 | CodeAgent |
| 10 | 将执行结果重新发送给模型 | CodeAgent |
| 11 | 根据结果决定下一步操作 | DeepSeek |
| 12 | 生成最终答案 | DeepSeek |
| 13 | 结束循环并向用户返回结果 | CodeAgent |

所以你所理解的整个过程，实际上是 DeepSeek 和 CodeAgent 共同完成的。

---

##### 2. 为什么 DeepSeek 不能自己执行工具？

我们先暂时忘掉 Agent，回到你之前已经成功运行的代码。

```python
from openai import OpenAI
from getpass import getpass

client = OpenAI(
    base_url="https://api.deepseek.com",
    api_key=getpass("请输入DeepSeek API Key：")
)

response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {
            "role": "user",
            "content": "请你编写一个Python程序，计算123乘以456"
        }
    ]
)

print(response.choices[0].message.content)
```

假设 DeepSeek 返回：

```python
result = 123 * 456
print(result)
```

那么我问你一个问题：

此时你的电脑有没有真正执行下面这行代码？

```python
result = 123 * 456
```

答案是没有。

因为模型返回给你的内容，本质上仍然是一个字符串。

你可以通过以下代码验证。

```python
output = response.choices[0].message.content

print(type(output))
```

输出：

```python
<class 'str'>
```

也就是说，模型返回的内容相当于：

```python
output = """
result = 123 * 456
print(result)
"""
```

你执行：

```python
print(output)
```

得到的是代码文本：

```python
result = 123 * 456
print(result)
```

这个字符串本身并不会自动执行。

那么谁来负责将字符串中的 Python 代码提取出来，交给执行器运行，再获取结果呢？

**这就是 CodeAgent 所负责的工作之一。**

---

##### 3. 为什么 DeepSeek 不知道工具执行的结果？

再举一个更有代表性的例子。

假设你在 Jupyter Notebook 中定义了一个函数。

```python
def get_inventory(sku):

    inventory = {
        "SKU001": 100,
        "SKU002": 250,
        "SKU003": 380
    }

    return inventory.get(sku, 0)
```

这是你电脑上的一个库存查询工具。

现在你向 DeepSeek 提问：

```text
请问 SKU002 的库存是多少？
```

并且在系统提示词中告诉它：

```text
你有一个工具叫作 get_inventory。

该工具可以根据 SKU 查询库存。

输入参数为字符串类型。
```

DeepSeek 可能生成：

```python
result = get_inventory("SKU002")
print(result)
```

但是 DeepSeek 能够直接知道结果是 250 吗？

不能可靠地知道。

因为：

- DeepSeek 模型运行在远程服务器上。
- `get_inventory()` 函数定义在你的电脑上。
- 库存数据保存在你的电脑上。
- 你只向模型提供了工具说明，并没有将库存数据发送给它。

所以必须有一个程序负责在这两者之间进行交互。

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as 本地控制程序
    participant D as DeepSeek服务器
    participant T as 本地库存函数

    U->>A: 查询SKU002库存
    A->>D: 发送问题和工具说明
    D-->>A: 返回get_inventory调用代码
    A->>T: 执行get_inventory
    T-->>A: 返回250
    A->>D: 将执行结果250发送给模型
    D-->>A: SKU002的库存为250件
    A-->>U: 返回最终答案
```

图中的这个**本地控制程序**，就是我们当前讨论的 CodeAgent 所扮演的角色。

---

##### 4. CodeAgent 本质上是什么？

从 Python 编程的角度来讲：

**CodeAgent 是 smolagents 框架中已经编写好的一个 Python 类（Class）。**

它内部封装了智能体运行所需要的各种方法和控制逻辑。

例如：

```python
from smolagents import CodeAgent
```

你导入的是一个类。

然后：

```python
agent = CodeAgent(
    model=model,
    tools=[calculator, get_inventory],
    max_steps=6
)
```

这一步是实例化一个对象。

最后：

```python
agent.run("查询SKU002的库存")
```

这一步是调用该对象的 `run()` 方法。

和你之前学习过的面向对象编程完全一致。

例如：

```python
class Student:

    def __init__(self, name):
        self.name = name

    def study(self):
        print("开始学习")
```

实例化：

```python
student = Student("张三")
```

调用方法：

```python
student.study()
```

两者的对应关系如下。

| 普通 Python 类 | Agent 框架 |
|---|---|
| `Student` | `CodeAgent` |
| `student` | `agent` |
| `name` | `model`、`tools`、`max_steps` |
| `student.study()` | `agent.run()` |

所以 CodeAgent 并没有你想象得那么神秘。

它就是开发人员提前编写好的一个负责管理智能体运行流程的 Python 类。

---

##### 5. 如果我们自己编写一个 CodeAgent，会是什么样子？

我觉得这是帮助你理解 CodeAgent 最重要的部分。

暂时不使用 smolagents，我们自己模拟一个简化版的 CodeAgent。

以下是为了讲解原理编写的伪代码，省略了代码解析、执行安全和异常处理的具体实现。

```python
class CodeAgent:

    def __init__(self, model, tools, max_steps=6):

        # 保存大语言模型
        self.model = model

        # 保存工具
        self.tools = tools

        # 保存最大执行步数
        self.max_steps = max_steps

        # 保存历史消息
        self.messages = []

    def run(self, task):

        # 第一步：添加用户任务
        self.messages.append({
            "role": "user",
            "content": task
        })

        # 第二步：开始执行循环
        for step in range(self.max_steps):

            # 第三步：调用大语言模型
            response = self.model.generate(
                self.messages,
                self.tools
            )

            # 第四步：保存模型输出
            self.messages.append({
                "role": "assistant",
                "content": response
            })

            # 第五步：提取模型生成的代码
            code = self.parse_code(response)

            # 第六步：使用代码执行器执行代码
            result, is_final = self.execute_code(
                code,
                self.tools
            )

            # 第七步：判断是否完成任务
            if is_final:
                return result

            # 第八步：将执行结果添加到历史消息
            self.messages.append({
                "role": "user",
                "content": f"Observation: {result}"
            })

        return "达到最大执行步数"
```

现在你仔细看一下这段代码。

真正需要调用 DeepSeek 的地方，主要就是：

```python
response = self.model.generate(
    self.messages,
    self.tools
)
```

至于其他操作：

```python
for step in range(self.max_steps)
```

控制执行循环。

```python
self.messages.append(...)
```

保存历史消息。

```python
self.parse_code(response)
```

解析模型输出。

```python
self.execute_code(...)
```

管理代码执行。

```python
if is_final:
    return result
```

判断是否结束。

这些都是普通 Python 程序能够完成的事情，不需要大语言模型来执行。

smolagents 框架已经帮你实现了类似的控制逻辑。官方也将 CodeAgent 定义为一种通过执行代码来完成动作的多步智能体。[Agent 类](https://huggingface.co/docs/smolagents/reference/agents) · [多步循环](https://huggingface.co/docs/smolagents/conceptual_guides/react)

---

##### 6. CodeAgent 和 DeepSeek 到底是什么关系？

我们重新画一下之前的图。

之前的图是一个时序图，主要描述不同组件之间的交互顺序，它可能让你误以为 CodeAgent 和 Agent 是两个独立的东西。

现在我们换成一个结构图。

```mermaid
flowchart TD
    U["用户"] --> A

    subgraph AG["完整的 Agent 智能体"]
        A["CodeAgent 控制程序"]
        B["DeepSeek 大语言模型"]
        C["工具管理"]
        D["代码执行器"]
        E["历史消息与记忆"]
        F["系统提示词"]

        A <-->|"发送请求与接收结果"| B
        A --> C
        A --> D
        A <--> E
        F --> A

        C --> G["库存查询工具"]
        C --> H["时间查询工具"]
        C --> I["计算器工具"]

        D --> G
        D --> H
        D --> I
    end

    A --> R["最终答案"]

    style A fill:#FFE0A3,color:#222
    style B fill:#B9E5CA,color:#222
    style AG fill:#F4F7FB,color:#222
```

这里画的是逻辑组成关系。DeepSeek 模型实际上仍然运行在远程服务器上，由本地的模型对象调用。

从这个角度来看，你之前的公式可以进一步完善为：

$$
\boxed{\text{Agent}=\text{LLM}+\text{Tools}+\text{控制逻辑}+\text{Memory}+\text{Prompt}}
$$

这是帮助理解的工程拆分，并非所有 Agent 都必须具有独立的长期记忆模块。

| 组成部分 | 作用 |
|---|---|
| LLM | 理解问题、推理、决策、生成答案 |
| Tools | 提供执行实际任务的能力 |
| 控制逻辑 | 管理整个任务的执行过程 |
| Memory | 保存历史消息、执行结果和任务状态 |
| Prompt | 规定智能体的行为和执行规则 |

CodeAgent 这个类将这些组件组织起来。

###### 如果用人体来类比

| Agent 组件 | 人体类比 |
|---|---|
| DeepSeek | 大脑 |
| Tools | 手、脚、眼睛等器官 |
| CodeAgent 的控制逻辑 | 神经系统中的协调与反馈机制 |
| Memory | 记忆 |
| System Prompt | 行为准则 |
| Agent | 完整的人 |

大脑决定要拿起一个杯子，手负责实际拿起杯子，神经系统传递指令和反馈，告诉大脑杯子是否已经拿到了。

当然，这只是为了帮助你理解各个组件的分工。

---

##### 7. CodeAgent 会不会也进行思考和决策？

这里需要区分两种不同的决策。

###### 第一种：任务层面的决策

例如：

- 用户到底想要什么？
- 应该调用哪个工具？
- 工具的参数应该是什么？
- 如果查询失败，下一步怎么办？
- 是否已经获得足够的信息？
- 最终答案应该如何组织？

这些主要由 DeepSeek 完成。

###### 第二种：程序层面的控制

例如：

- 当前已经执行了多少步？
- 是否超过最大执行步数？
- 模型生成的代码是否符合要求？
- 工具是否已经注册？
- 代码执行是否发生异常？
- 是否调用了 `final_answer()`？
- 是否需要继续下一轮循环？

这些主要由 CodeAgent 的程序逻辑完成。

| 对比项 | DeepSeek | CodeAgent |
|---|---|---|
| 本质 | 神经网络模型 | Python 类及其运行逻辑 |
| 是否拥有训练参数 | 有 | 自身没有模型权重 |
| 理解自然语言 | 可以 | 依赖模型 |
| 制定任务方案 | 可以 | 组织模型完成规划 |
| 编写工具调用代码 | 可以 | 提取并管理代码执行 |
| 执行本地函数 | 普通 API 调用下不能直接执行 | 可以通过执行器执行 |
| 保存运行历史 | 普通独立请求需要外部提供上下文 | 可以管理 |
| 控制最大执行步数 | 无法自行强制保证 | 可以 |
| 向用户返回最终结果 | 生成答案内容 | 管理并返回结果 |

另外，DeepSeek 也不一定会在开始时就制定好所有步骤。ReAct 的一个重要特点是能够根据每次实际执行的结果，动态调整接下来的操作。

---

##### 8. 如果不用 CodeAgent，能不能自己实现 Agent？

当然可以。

实际上你之前学习的 Hello Agents 中的：

```python
class ReActAgent:
```

就是在自己实现类似的功能。

你之前的代码中可能出现过：

```python
self.llm_client = llm_client

self.tool_executor = tool_executor

self.max_steps = max_steps

self.history = []
```

以及：

```python
def run(self, question):
    ...
```

这些和 CodeAgent 的设计有很大的相似之处。

| 自己实现的 ReActAgent | smolagents |
|---|---|
| ReActAgent | CodeAgent |
| HelloAgentsLLM | OpenAIModel |
| ToolExecutor | 内置工具管理机制 |
| registerTool | `@tool` 和 `tools` |
| _parse_output | 内置输出解析 |
| _parse_action | 代码解析机制 |
| history | AgentMemory 等运行记录 |
| max_steps | max_steps |
| run() | run() |

**所以你现在学习 smolagents，其实是在学习如何使用别人已经开发好的 Agent 类。**

以后你使用 LangChain、LangGraph 等框架，也会遇到类似的组件划分。

---

## 5　从 Space 模板逐行读 app.py

> **补充导读**　课程模板与个人 Notebook 是两条实践路径。原模板包含额外项目文件；在本地只想运行自己写的工具时，可以跳到下一章的第十步。

<a id="space"></a>

### 为什么复制 Space？项目里有哪些文件？如何定义工具？

**回答 12**

#### 四、原文为什么让你复制一个 Space？

原文接下来让你打开这个地址：

[First Agent Template](https://huggingface.co/spaces/agents-course/First_agent_template)

然后点击：

```text
Duplicate this Space
```

很多人读到这里可能就开始疑惑了，前面还在讲 Agent，怎么突然就开始操作网页了？

##### 4.1 什么是 Hugging Face Spaces？

你可以将 Hugging Face Spaces 理解为一个能够托管并运行 AI 应用程序的云端平台。

它可以完成：

1. 保存项目代码。
2. 安装 Python 依赖包。
3. 运行 Python 程序。
4. 提供一个可以访问的网页。
5. 将项目分享给其他人使用。

它和你在本地使用 Jupyter Notebook 开发存在一定区别。

| 对比项 | Jupyter Notebook | Hugging Face Spaces |
|---|---|---|
| 代码存储 | 自己的电脑 | Hugging Face 云端 |
| 代码执行 | 本地 Python 环境 | 云端运行环境 |
| 安装依赖 | pip install | 通常通过 requirements.txt |
| 展示方式 | Notebook 单元格 | Web 页面 |
| 密钥保存 | 环境变量、.env | Secrets |
| 分享方式 | 分享文件 | 分享网页链接 |

##### 4.2 为什么需要 Duplicate？

Duplicate 的意思是复制。

课程作者已经为你提前搭建了一个基本项目，其中包含了 Agent、前端界面、提示词和依赖配置。

你只需要复制一份到自己的账号下进行修改。

类似于 GitHub 中 Fork 别人的项目。

这里中文版所说的创建本地副本容易产生误解，实际是在你自己的 Hugging Face 账号下创建一个 Space 副本，不会自动下载到你的电脑。

##### 4.3 为什么需要添加 HF_TOKEN？

因为原文使用的是 Hugging Face 的模型推理 API。

在 Space 的设置中添加：

```text
HF_TOKEN
```

相当于你在本地使用：

```python
os.getenv("HF_TOKEN")
```

原文这样做是为了避免直接将 API Key 写入公开的 Python 文件。

##### 4.4 你是否必须使用 Space？

**你目前学习 Agent 的运行原理，完全可以直接使用 Jupyter Notebook。**

你已经有了 DeepSeek API Key，可以继续使用 DeepSeek 作为底层模型。

Space 主要解决的是项目托管、运行和展示的问题，不影响你理解 Agent 的核心原理。

---

#### 五、整个项目的文件结构

原文提供了一个项目模板，我们可以将其中与本课相关的主要文件整理如下。

| 文件 | 作用 |
|---|---|
| `app.py` | 主程序，负责创建和启动 Agent |
| `prompts.yaml` | 保存系统提示词模板 |
| `Gradio_UI.py` | 构建网页交互界面 |
| `tools/final_answer.py` | 定义最终答案工具 |
| `requirements.txt` | 保存需要安装的依赖包 |

这些文件之间的关系如下。

```mermaid
flowchart TD
    A["app.py 主程序"] --> B["加载大语言模型"]
    A --> C["定义和加载工具"]
    A --> D["读取 prompts.yaml"]
    E["final_answer.py"] --> C
    B --> F["创建 CodeAgent"]
    C --> F
    D --> F
    F --> G["Gradio_UI.py"]
    G --> H["用户交互界面"]
```

这节课要求你重点修改的是 `app.py`，其他很多功能都已经由课程作者提前写好了。

---

#### 六、按照原文 app.py 的代码顺序逐段讲解

接下来是整篇文章最重要的部分。

我按照原文的代码顺序，将其拆分讲解。代码会进行适当简化和改写，方便理解。

##### 6.1 导入相关模块

```python
from smolagents import (
    CodeAgent,
    DuckDuckGoSearchTool,
    InferenceClientModel,
    load_tool,
    tool
)
```

| 模块 | 作用 |
|---|---|
| `CodeAgent` | 创建能够生成并执行代码的智能体 |
| `DuckDuckGoSearchTool` | 提供网络搜索功能的工具类 |
| `InferenceClientModel` | 封装 Hugging Face 模型调用 |
| `load_tool` | 从 Hugging Face Hub 加载现有工具 |
| `tool` | 将普通 Python 函数转换为 Agent 工具的装饰器 |

接着是一些常见的 Python 库。

```python
import datetime
import requests
import pytz
import yaml
```

| 模块 | 作用 |
|---|---|
| datetime | 获取和处理日期时间 |
| requests | 发送 HTTP 请求 |
| pytz | 处理不同时区 |
| yaml | 读取 YAML 配置文件 |

然后导入模板项目中已经写好的类。

```python
from tools.final_answer import FinalAnswerTool

from Gradio_UI import GradioUI
```

注意，这两个模块是课程模板项目中的文件。

如果你直接将整篇文章的代码复制到自己的 Jupyter 中，而没有下载这些文件，可能会出现：

```python
ModuleNotFoundError
```

所以后面我会给你一个适用于你当前环境的简化版本。

---

##### 6.2 定义第一个工具：my_custom_tool

原文提供了一个没有实际功能的工具，让学习者自己修改。

我们将其简化为：

```python
@tool
def my_custom_tool(arg1: str, arg2: int) -> str:
    """一个供学习者修改的示例工具。

    Args:
        arg1: 第一个输入参数
        arg2: 第二个输入参数
    """
    return "等待你实现具体功能"
```

这里有三个特别重要的知识点。

###### 1. @tool 是什么？

```python
@tool
```

这是 Python 中的装饰器（Decorator）。

它在语义上相当于：

```python
def my_custom_tool(arg1, arg2):
    return "等待你实现具体功能"

my_custom_tool = tool(my_custom_tool)
```

它将普通 Python 函数转换成 smolagents 能够识别和管理的工具对象。

普通 Python 函数只有程序员知道如何使用，而 Agent 还需要知道：

- 工具叫什么名字。
- 工具具有什么功能。
- 工具需要输入哪些参数。
- 参数分别是什么类型。
- 工具返回什么类型的数据。

`@tool` 可以帮助框架提取这些信息。

###### 2. 为什么要写参数类型？

```python
arg1: str
arg2: int
```

表示：

```python
arg1  # 字符串
arg2  # 整数
```

而这里：

```python
-> str
```

表示函数返回值类型为字符串。

例如：

```python
def calculator(a: int, b: int) -> int:
    return a * b
```

对于普通 Python 函数，类型注解主要起到说明和辅助检查的作用。

但是在 Agent 框架中，类型注解还可以用于自动构建工具的参数描述。

因此本教程要求提供明确的输入和输出类型。

###### 3. 为什么一定要写函数说明？

```python
"""一个供学习者修改的示例工具。

Args:
    arg1: 第一个输入参数
    arg2: 第二个输入参数
"""
```

这部分叫作 Docstring，即文档字符串。

在这里，它承担了一个重要任务。

**帮助大语言模型理解工具什么时候应该使用，以及应该如何传递参数。**

例如我们定义一个乘法工具。

```python
@tool
def calculator(a: int, b: int) -> int:
    """计算两个整数的乘积。

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a * b
```

框架可以根据函数信息构建类似下面的工具描述。

```python
{
    "name": "calculator",
    "description": "计算两个整数的乘积",
    "inputs": {
        "a": {
            "type": "integer",
            "description": "第一个整数"
        },
        "b": {
            "type": "integer",
            "description": "第二个整数"
        }
    },
    "output_type": "integer"
}
```

这是为了说明原理而简化的数据结构。

你有没有发现，这和之前你学习的系统提示词非常相似？

```text
Tool Name: calculator
Description: Multiply two integers.
Arguments: a: int, b: int
Outputs: int
```

以前你需要自己编写这些内容，现在框架可以通过函数定义自动提取。

---

<a id="tools"></a>

### 追问：@tool 从哪里来？装饰器做了什么？

**回答 14**

#### 2. @tool 里的 tool 是从哪里来的？

你观察到代码里面并没有定义 `tool` 这个类，我们先回到第十步的导入部分。

```python
from smolagents import CodeAgent, OpenAIModel, tool
from getpass import getpass

import datetime
import pytz
```

注意第一行最后面的：

```python
tool
```

它就是从 `smolagents` 库中导入的。

拆开写相当于：

```python
from smolagents import CodeAgent
from smolagents import OpenAIModel
from smolagents import tool
```

这三个对象分别是：

| 名称 | 类型 | 作用 |
|---|---|---|
| `CodeAgent` | 类 | 用于创建智能体 |
| `OpenAIModel` | 类 | 用于创建模型调用对象 |
| `tool` | 函数 | 将普通函数转换成 Agent 工具 |

其中 `tool` 是一个装饰器函数，你不需要自己定义它。[官方工具文档](https://huggingface.co/docs/smolagents/reference/tools)

你可以直接在 Jupyter 中验证：

```python
print(type(CodeAgent))
print(type(OpenAIModel))
print(type(tool))
```

通常会得到：

```python
<class 'type'>
<class 'type'>
<class 'function'>
```

##### 2.1 为什么函数前面加一个 @ 就能使用？

这里涉及 Python 的装饰器语法。

我们先不使用 smolagents，自己写一个简单的装饰器。

```python
def decorator(func):

    def wrapper(a, b):

        print("函数开始执行")

        result = func(a, b)

        print("函数执行结束")

        return result

    return wrapper
```

然后定义一个乘法函数。

```python
def calculator(a, b):
    return a * b
```

现在执行：

```python
calculator = decorator(calculator)
```

接着调用：

```python
print(calculator(3, 5))
```

输出：

```text
函数开始执行
函数执行结束
15
```

你会发现，原来的乘法函数增加了两条打印信息。

而下面这种写法：

```python
@decorator
def calculator(a, b):
    return a * b
```

等价于：

```python
def calculator(a, b):
    return a * b

calculator = decorator(calculator)
```

这就是装饰器语法。

---

##### 2.2 回到你的 @tool

你现在的代码：

```python
@tool
def calculator(a: int, b: int) -> int:
    """计算两个整数的乘积。

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a * b
```

等价于：

```python
def calculator(a: int, b: int) -> int:
    """计算两个整数的乘积。

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a * b


calculator = tool(calculator)
```

注意最后这行：

```python
calculator = tool(calculator)
```

执行过程如下。

1. Python 创建普通函数 `calculator`。
2. 将 `calculator` 函数作为参数传入 `tool()`。
3. `tool()` 提取函数名称。
4. 提取函数的文档字符串。
5. 提取函数的输入参数及类型。
6. 提取函数返回值类型。
7. 创建一个符合 smolagents 规范的工具对象。
8. 将这个工具对象重新赋值给 `calculator`。

因此，经过装饰之后，`calculator` 的类型已经发生了变化。

```mermaid
flowchart TD
    A["普通 Python 函数 calculator"] --> B["tool 函数"]
    B --> C["提取函数名称"]
    B --> D["提取文档字符串"]
    B --> E["提取输入参数类型"]
    B --> F["提取返回值类型"]
    C --> G["创建 Tool 工具对象"]
    D --> G
    E --> G
    F --> G
    G --> H["传入 CodeAgent 的 tools 列表"]
```

---

##### 2.3 你可以亲自验证装饰前后的区别

建议你在 Jupyter 中新建一个单元格，运行以下代码。

```python
from smolagents import tool

def calculator(a: int, b: int) -> int:
    """计算两个整数的乘积。

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a * b


print("装饰前：")
print(type(calculator))

calculator = tool(calculator)

print("装饰后：")
print(type(calculator))
```

接着运行：

```python
print(calculator.name)
```

预期输出：

```text
calculator
```

```python
print(calculator.description)
```

预期输出：

```text
计算两个整数的乘积。
```

```python
print(calculator.inputs)
```

预期输出类似：

```python
{
    'a': {
        'type': 'integer',
        'description': '第一个整数'
    },
    'b': {
        'type': 'integer',
        'description': '第二个整数'
    }
}
```

```python
print(calculator.output_type)
```

预期输出：

```text
integer
```

同时，它仍然能够像普通函数一样调用。

```python
print(calculator(3, 5))
```

输出：

```text
15
```

这就是 `@tool` 所做的事情。

##### 2.4 如果想查看 tool 的真实源码怎么办？

你可以在 Jupyter 中运行：

```python
import inspect

print(inspect.getsource(tool))
```

或者：

```python
tool??
```

还可以查看这个函数究竟定义在哪个文件中。

```python
print(inspect.getfile(tool))
```

按照你的 Python 安装环境，路径可能类似：

```text
D:\python\Lib\site-packages\smolagents\tools.py
```

你还可以直接打开该文件，搜索：

```python
def tool(
```

就能够看到框架开发者是如何实现这个装饰器的。

**以后你在学习任何第三方 Python 库时，如果不知道一个函数是从哪里来的、内部是怎么实现的，都可以尝试使用 `inspect` 模块查看源码。**

---

<a id="time"></a>

### 时区工具、最终答案和 Qwen 模型是怎样接入的？

**回答 12**

#### 6.3 定义第二个工具：查询世界各地的时间

原文提供的第二个工具是可以实际使用的。

```python
@tool
def get_current_time_in_timezone(timezone: str) -> str:
    """查询指定时区的当前时间。

    Args:
        timezone: 有效的时区名称，例如 Asia/Shanghai
    """

    try:
        tz = pytz.timezone(timezone)

        local_time = datetime.datetime.now(tz)

        local_time = local_time.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        return f"{timezone} 当前时间为 {local_time}"

    except Exception as e:
        return f"获取时间失败：{e}"
```

逐行分析。

##### 第一步：接收时区名称

```python
timezone: str
```

例如：

```python
"Asia/Shanghai"
"America/New_York"
"Europe/London"
"Asia/Tokyo"
```

##### 第二步：创建时区对象

```python
tz = pytz.timezone(timezone)
```

将字符串转换成 Python 可以使用的时区对象。

##### 第三步：获取指定时区的当前时间

```python
local_time = datetime.datetime.now(tz)
```

根据系统当前时间和指定时区，计算该地区的本地时间。

##### 第四步：格式化时间

```python
.strftime("%Y-%m-%d %H:%M:%S")
```

| 格式符 | 含义 |
|---|---|
| `%Y` | 年 |
| `%m` | 月 |
| `%d` | 日 |
| `%H` | 小时 |
| `%M` | 分钟 |
| `%S` | 秒 |

例如返回：

```text
2026-12-23 15:30:00
```

这里只是格式示例。

##### 第五步：异常处理

```python
except Exception as e:
```

如果模型传入了错误的时区名称，例如：

```python
get_current_time_in_timezone("abc")
```

函数可以将错误信息返回给 Agent，让它有机会修正参数并重新调用。

##### 这个工具究竟是谁调用的？

假设用户输入：

```text
现在日本东京几点了？
```

大语言模型会根据工具说明，将东京转换为相应的时区名称，然后生成类似代码：

```python
result = get_current_time_in_timezone("Asia/Tokyo")

print(result)
```

smolagents 负责执行代码并获取真实结果。

随后，模型根据结果向用户回答问题。

整个过程中：

| 操作 | 执行者 |
|---|---|
| 理解用户想查询时间 | 大语言模型 |
| 判断使用哪个工具 | 大语言模型 |
| 确定东京的时区参数 | 大语言模型 |
| 生成调用代码 | 大语言模型 |
| 执行代码 | smolagents 的代码执行器 |
| 获取时间 | Python 函数 |
| 将结果反馈给模型 | Agent 框架 |
| 组织最终回答 | 大语言模型 |

这就是大语言模型与外部工具的分工。

---

#### 6.4 创建 FinalAnswerTool

原文接下来写了：

```python
final_answer = FinalAnswerTool()
```

这个地方可能比较容易让人疑惑。

为什么最终答案也需要定义成一个工具？

我们先回顾之前学习的 ReAct。

```text
Thought
Action
Observation
Thought
Action
Observation
Final Answer
```

在自己实现 Agent 时，你可能会通过以下方式判断任务是否已经完成：

```python
if "Final Answer:" in output:
    break
```

而在 CodeAgent 中，一种常用的结束方式是让模型生成这样的代码：

```python
final_answer("法国的首都是巴黎。")
```

框架识别出这是最终答案调用后，就可以结束当前任务，并将结果返回给用户。

因此，`final_answer` 可以理解为：

**告诉 Agent 执行循环，当前任务已经完成，可以停止继续调用模型。**

这也是为什么原文在工具列表中强调不要删除这个工具。

---

#### 6.5 初始化大语言模型

原文使用的是：

```python
model = InferenceClientModel(
    max_tokens=2096,
    temperature=0.5,
    model_id="Qwen/Qwen2.5-Coder-32B-Instruct",
    custom_role_conversions=None
)
```

这里和你前面学习的模型调用直接关联起来了。

##### 1. InferenceClientModel 是什么？

你之前使用的是：

```python
from huggingface_hub import InferenceClient
```

这次使用的是：

```python
from smolagents import InferenceClientModel
```

两者的关系可以理解为：

```mermaid
flowchart TD
    A["CodeAgent"] --> B["InferenceClientModel"]
    B --> C["InferenceClient"]
    C --> D["Hugging Face 推理服务"]
    D --> E["底层大语言模型"]
    E --> F["生成结果返回 Agent"]
```

`InferenceClientModel` 在底层使用 Hugging Face 的 `InferenceClient`，并将模型调用封装成 smolagents 能够使用的形式。

原文也专门提到了这一点。[英文课程](https://huggingface.co/learn/agents-course/en/unit1/tutorial)

##### 2. model_id

```python
model_id="Qwen/Qwen2.5-Coder-32B-Instruct"
```

这是原文选择的通义千问模型。

| 名称组成 | 含义 |
|---|---|
| Qwen | 通义千问模型系列 |
| 2.5 | 模型版本 |
| Coder | 偏向代码生成能力 |
| 32B | 约320亿参数 |
| Instruct | 经过指令微调 |

为什么选择 Coder 模型？

因为 CodeAgent 需要频繁生成 Python 代码，所以模型的代码生成能力非常重要。

##### 3. max_tokens

```python
max_tokens=2096
```

限制单次模型调用最多生成的 Token 数量。

##### 4. temperature

```python
temperature=0.5
```

控制模型输出的随机性。

一般来说：

- 较低的 temperature，输出更加稳定。
- 较高的 temperature，输出更加多样。

对于代码生成任务，通常希望输出具有较好的稳定性。

##### 5. custom_role_conversions

```python
custom_role_conversions=None
```

用于自定义消息角色之间的转换关系。

不同模型可能支持不同的消息角色，例如：

```python
system
user
assistant
tool
```

这里设置为 `None`，表示不额外指定自定义角色转换规则。

---

<a id="temp"></a>

### 追问：temperature 范围和概率公式是什么？

**回答 14**

> **补充说明**　原回答同时讨论三个问题。装饰器部分已并入 6.2，日志部分接在 6.8。此处保留开场白。

我们按照你提问的顺序逐个分析，尤其是第二个问题，涉及 Python 中非常重要的一个知识点——**装饰器（Decorator）**。

#### 1. temperature 的取值范围是多少？是 0～1 吗？

你之前运行的代码中有这样一段。

```python
model = OpenAIModel(
    model_id="deepseek-flash",
    api_base="https://api.deepseek.com",
    api_key=getpass("请输入DeepSeek API Key："),
    max_tokens=2048,
    temperature=0.3
)
```

对于你当前使用的 DeepSeek 官方 API，`temperature` 的取值范围为 **[0, 2]**。不同模型服务商支持的范围可能有所区别。[DeepSeek 对话参数](https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/)

##### 1.1 temperature 的作用

Temperature 中文称为温度参数，用于控制大语言模型生成内容时的随机性。

| temperature | 输出特点 | 适用场景 |
|---|---|---|
| 0 | 尽可能确定 | 数学计算、信息提取 |
| 0.1～0.3 | 随机性较低 | 代码生成、数据分析、工具调用 |
| 0.4～0.6 | 具有一定灵活性 | 日常问答、Agent |
| 0.7～1.0 | 多样性较高 | 文案生成、普通对话 |
| 1.0～1.5 | 随机性较高 | 创意写作、头脑风暴 |
| 1.5～2.0 | 随机性很高 | 实验性生成，可能出现混乱 |

以上是经验性的使用建议，实际效果与模型有关。

##### 1.2 temperature 在数学上是如何实现的？

你之前学习过 Transformer，所以我们可以直接从数学公式理解。

大语言模型在生成下一个 Token 时，会得到一个 logits 向量。

假设用户输入：

```text
法国的首都是
```

模型给出了三个候选 Token 的 logits（假设数据）。

| Token | Logits |
|---|---:|
| 巴黎 | 3 |
| 伦敦 | 2 |
| 柏林 | 1 |

我们通常使用 Softmax 函数将 logits 转换成概率分布。

$$
P_i=\frac{e^{z_i}}{\sum_{j=1}^{n}e^{z_j}}
$$

加入 temperature 参数之后：

$$
\boxed{P_i=\frac{e^{z_i/T}}{\sum_{j=1}^{n}e^{z_j/T}}}
$$

其中：

- $z_i$ 表示第 $i$ 个候选 Token 的 logit。
- $T$ 表示 temperature。
- $P_i$ 表示对应 Token 被采样的概率。

假设其他采样机制不变，我们计算不同 temperature 下的概率。

| Token | T=0.2 | T=0.5 | T=1 | T=2 |
|---|---:|---:|---:|---:|
| 巴黎 | 99.33% | 86.68% | 66.52% | 50.65% |
| 伦敦 | 0.67% | 11.73% | 24.47% | 30.72% |
| 柏林 | 0.005% | 1.59% | 9.00% | 18.63% |

可以发现：

- 当 $T<1$ 时，概率分布更加集中。
- 当 $T=1$ 时，保持原始 Softmax 分布。
- 当 $T>1$ 时，概率分布更加平缓。
- 当 $T\rightarrow0^+$ 时，概率集中到最大 logit 对应的 Token。
- 当 $T\rightarrow+\infty$ 时，概率趋向均匀分布。

当 API 设置 `temperature=0` 时，通常会进行特殊处理，例如采用贪心解码，直接选择概率最大的 Token，因为数学公式中不能直接除以 0。

你也可以自己运行下面这段代码观察。

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([3.0, 2.0, 1.0])

for T in [0.2, 0.5, 1.0, 2.0]:

    probs = F.softmax(logits / T, dim=0)

    print(f"temperature={T}")
    print(probs)
```

##### 1.3 为什么之前给你设置为 0.3？

因为 CodeAgent 经常需要生成 Python 代码和调用工具，我们通常希望其输出具有较高的稳定性。

不过这里有一个需要补充的地方。

**根据 DeepSeek 当前官方文档，其思考模式默认开启，并且思考模式下 `temperature` 参数不会生效，即使传入也不会报错。** [思考模式](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)

因此，你目前设置的 `temperature=0.3` 在默认思考模式下可能并没有实际作用。之前给你代码时我遗漏了这一点。

---

<a id="yaml"></a>

### 如何加载其他工具和 prompts.yaml？

**回答 12**

#### 6.6 加载其他人已经开发好的工具

原文还有这样一段代码：

```python
image_generation_tool = load_tool(
    "agents-course/text-to-image",
    trust_remote_code=True
)
```

之前定义工具的方式是自己编写 Python 函数。

```python
@tool
def calculator(...):
    ...
```

而这里是从 Hugging Face Hub 加载其他人已经开发好的工具。

```python
load_tool()
```

可以理解为获取并初始化一个已有的工具。

其中：

```python
"agents-course/text-to-image"
```

指定工具在 Hugging Face 上的仓库名称。

```python
trust_remote_code=True
```

表示允许加载并执行远程仓库提供的代码。

实际开发中需要谨慎使用这个参数，只对经过检查且可信的代码开启。

原文开头演示的让 Agent 生成一张猫的图片，就是为了说明接入图像生成工具后，Agent 可以获得新的能力。

---

#### 6.7 加载系统提示词 prompts.yaml

原文接下来使用了：

```python
with open("prompts.yaml", "r") as stream:
    prompt_templates = yaml.safe_load(stream)
```

这里与之前学习的 `system_message` 有直接联系。

以前你可能是这样写的：

```python
system_message = """
你是一个AI助手。

你可以使用以下工具。

请根据用户需求选择工具。

任务完成后返回最终答案。
"""
```

如果系统提示词非常长，全部写在 Python 文件中就会比较难维护。

所以可以单独创建一个配置文件：

```text
prompts.yaml
```

例如下面这个简化示意：

```yaml
system_prompt: |
  你是一个能够使用工具的智能体。

  你可以根据用户需求编写Python代码。

  请使用提供的工具完成任务。

  任务完成后调用final_answer返回答案。
```

然后通过 Python 读取。

```python
with open("prompts.yaml", "r", encoding="utf-8") as stream:
    prompt_templates = yaml.safe_load(stream)
```

##### yaml.safe_load() 的作用

将 YAML 文件中的内容解析成 Python 数据结构。

例如：

```yaml
name: calculator
description: 计算乘法
max_steps: 6
```

解析后相当于：

```python
{
    "name": "calculator",
    "description": "计算乘法",
    "max_steps": 6
}
```

因此：

```python
prompt_templates
```

通常就是一个包含各种提示词模板的字典。

真实的 smolagents 提示词模板还需要符合框架规定的字段和占位符格式，不能直接用上面的简化 YAML 替换。

---

<a id="txt"></a>

### 追问：YAML 和 TXT 到底差在哪里？为什么不直接用 TXT？

**回答 13**

> **补充说明**　读到 config["model"]["temperature"] 时，请先解析嵌套版示例。前一个例子里的 model 是字符串，同名变量需要重新赋值。

#### 二、YAML 是什么文件？和 TXT 有什么区别？

##### 1. YAML 是什么？

YAML 全称为：

**YAML Ain't Markup Language**

它是一种便于人类阅读和编写的数据序列化格式，常用于保存配置、参数和结构化数据。

常见文件后缀：

```text
.yaml
.yml
```

例如：

```text
prompts.yaml
config.yaml
settings.yml
```

YAML 和 TXT 在底层其实都是文本文件，都可以使用记事本、VSCode、PyCharm 等编辑器打开。

它们最主要的区别在于：

**TXT 是通用的纯文本文件，而 YAML 对文本内容规定了一套能够表达数据结构的语法。**

---

##### 2. 用相同的内容对比 TXT 和 YAML

假设我们现在需要保存一个 Agent 的配置信息。

###### 使用 TXT 文件

文件名：

```text
config.txt
```

文件内容：

```text
模型名称为deepseek-flash
最大执行步数为6
温度参数为0.5
是否开启日志为是
可以使用计算器、搜索和时间查询工具
```

使用 Python 读取：

```python
with open("config.txt", "r", encoding="utf-8") as f:
    config = f.read()
```

查看类型：

```python
print(type(config))
```

输出：

```python
<class 'str'>
```

Python 读取到的是一整段字符串。

如果你想单独获取最大执行步数，就需要自己编写解析代码。

###### 使用 YAML 文件

文件名：

```text
config.yaml
```

文件内容：

```yaml
model: deepseek-flash
max_steps: 6
temperature: 0.5
verbose: true

tools:
  - calculator
  - search
  - get_current_time
```

使用 Python 读取：

```python
import yaml

with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)
```

读取之后相当于得到了一个 Python 字典。

```python
config = {
    "model": "deepseek-flash",
    "max_steps": 6,
    "temperature": 0.5,
    "verbose": True,
    "tools": [
        "calculator",
        "search",
        "get_current_time"
    ]
}
```

现在就可以直接操作其中的数据。

```python
print(config["model"])
```

输出：

```python
deepseek-flash
```

```python
print(config["max_steps"])
```

输出：

```python
6
```

```python
print(config["tools"][0])
```

输出：

```python
calculator
```

甚至可以直接进行计算。

```python
print(config["max_steps"] + 1)
```

输出：

```python
7
```

因为 YAML 解析器已经将 `6` 识别成了整数。

---

##### 3. YAML 的基本语法

YAML 中你目前需要掌握的语法并不多。

###### 3.1 键值对

```yaml
name: DeepSeek
age: 18
temperature: 0.5
```

对应 Python：

```python
{
    "name": "DeepSeek",
    "age": 18,
    "temperature": 0.5
}
```

注意，通常需要在冒号后面添加一个空格。

###### 3.2 列表

```yaml
tools:
  - calculator
  - search
  - get_time
```

对应 Python：

```python
{
    "tools": [
        "calculator",
        "search",
        "get_time"
    ]
}
```

###### 3.3 嵌套字典

```yaml
model:
  name: deepseek-flash
  temperature: 0.5
  max_tokens: 2048
```

对应 Python：

```python
{
    "model": {
        "name": "deepseek-flash",
        "temperature": 0.5,
        "max_tokens": 2048
    }
}
```

获取内部数据：

```python
config["model"]["temperature"]
```

输出：

```python
0.5
```

YAML 使用缩进表示数据的层级关系，这一点和 Python 比较相似。建议统一使用两个空格进行缩进，不要使用 Tab 进行层级缩进。

###### 3.4 布尔值和空值

```yaml
enabled: true
debug: false
name: null
```

对应 Python：

```python
{
    "enabled": True,
    "debug": False,
    "name": None
}
```

###### 3.5 多行字符串

这是你当前学习 Agent 时最值得关注的语法。

```yaml
system_prompt: |
  你是一个AI助手。
  你需要准确地回答用户的问题。
  如果需要，可以调用外部工具。
  请根据工具返回的真实结果进行回答。
```

对应 Python：

```python
{
    "system_prompt": (
        "你是一个AI助手。\n"
        "你需要准确地回答用户的问题。\n"
        "如果需要，可以调用外部工具。\n"
        "请根据工具返回的真实结果进行回答。\n"
    )
}
```

这里的：

```yaml
|
```

表示保留多行文本之间的换行。

它非常适合保存系统提示词。

---

##### 4. YAML 和 TXT 文件的本质区别究竟在哪里？

这里还有一个比较重要的细节。

假设我创建一个文件：

```text
config.txt
```

然后在里面写入：

```yaml
model: deepseek-flash
max_steps: 6
temperature: 0.5
```

请问能不能使用 YAML 解析器读取？

答案是可以。

```python
import yaml

with open("config.txt", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)
```

仍然可以得到：

```python
{
    "model": "deepseek-flash",
    "max_steps": 6,
    "temperature": 0.5
}
```

反过来，假设你有一个 YAML 文件：

```text
config.yaml
```

但是你使用：

```python
with open("config.yaml", "r", encoding="utf-8") as f:
    config = f.read()
```

那么：

```python
print(type(config))
```

仍然会输出：

```python
<class 'str'>
```

因此，真正决定读取结果的是两个因素：

1. 文件中的内容是否符合相应的数据格式。
2. 你使用什么方法解析文件中的内容。

| 文件 | 读取方式 | 返回类型 |
|---|---|---|
| 普通 TXT | `f.read()` | str |
| YAML 文件 | `f.read()` | str |
| 符合 YAML 格式的 TXT | `yaml.safe_load()` | 根据内容解析 |
| YAML 文件 | `yaml.safe_load()` | 根据内容解析 |

文件扩展名主要用于告诉用户和软件，这个文件预期遵循什么格式。

---

#### 三、为什么 Agent 的提示词要使用 YAML 保存？

这个问题和你当前学习的课程直接相关。

你可能会觉得，系统提示词本身就是一段字符串，直接用 TXT 保存不就行了吗？

确实可以。

如果只有一段提示词，使用 TXT 完全没有问题。

例如：

```text
system_prompt.txt
```

```text
你是一个AI助手。
你可以使用外部工具。
请准确回答用户的问题。
```

直接读取：

```python
with open("system_prompt.txt", encoding="utf-8") as f:
    system_prompt = f.read()
```

然后：

```python
messages = [
    {
        "role": "system",
        "content": system_prompt
    }
]
```

但是一个完整的 Agent 可能需要多种不同用途的提示词。

例如：

1. 系统提示词。
2. 初始任务规划提示词。
3. 更新任务规划提示词。
4. 工具调用规则。
5. 最终答案生成提示词。

如果全部保存在一个 TXT 文件中，就需要设计相应的分隔和解析规则。

而 YAML 可以很自然地组织这些内容。

例如下面这个简化的 `prompts.yaml`。

```yaml
system_prompt: |
  你是一个能够使用外部工具的智能体。
  请根据用户需求选择合适的工具。

planning:
  initial_plan: |
    请根据用户提出的问题制定执行计划。
    将复杂任务拆分成多个子任务。

  update_plan: |
    根据当前工具执行结果，
    判断是否需要调整原来的执行计划。

tool_prompt: |
  调用工具之前，请确认工具参数正确。
  不要虚构工具返回的结果。

final_answer:
  pre_messages: |
    请检查当前收集到的信息。

  post_messages: |
    请根据已有信息向用户提供完整答案。
```

读取：

```python
import yaml

with open("prompts.yaml", "r", encoding="utf-8") as f:
    prompts = yaml.safe_load(f)
```

现在可以根据不同的需求，直接获取对应的提示词。

###### 获取系统提示词

```python
prompts["system_prompt"]
```

###### 获取初始规划提示词

```python
prompts["planning"]["initial_plan"]
```

###### 获取更新规划提示词

```python
prompts["planning"]["update_plan"]
```

###### 获取最终回答提示词

```python
prompts["final_answer"]["post_messages"]
```

所以使用 YAML 文件的好处是可以在一个文件中，按照不同用途分层组织多段提示词。

这只是为了说明 YAML 结构的示例，实际 smolagents 使用的模板需要符合框架规定的字段及占位符。

---

#### 四、YAML、JSON、TXT、.env、TOML 有什么区别？

你之前学习 DeepSeek API 的时候接触过 `.env` 文件，使用 Codex 的时候也接触过 `.toml` 文件，现在又出现了 YAML。

其实可以放在一起理解。

| 文件格式 | 常见用途 | Python 读取方式 |
|---|---|---|
| `.txt` | 普通文本、单段提示词 | `f.read()` |
| `.yaml` | 配置、提示词、复杂层级数据 | `yaml.safe_load()` |
| `.json` | API 数据传输、结构化数据 | `json.load()` |
| `.env` | 环境变量、密钥配置 | `load_dotenv()` |
| `.toml` | 软件和项目配置 | `tomllib.load()` |
| `.md` | Markdown 笔记、说明文档 | `f.read()` |

例如保存同样的模型配置。

**YAML**

```yaml
model:
  name: deepseek-flash
  temperature: 0.5
  max_tokens: 2048
```

**JSON**

```json
{
    "model": {
        "name": "deepseek-flash",
        "temperature": 0.5,
        "max_tokens": 2048
    }
}
```

**TOML**

```toml
[model]
name = "deepseek-flash"
temperature = 0.5
max_tokens = 2048
```

**.env**

```env
MODEL_NAME=deepseek-flash
TEMPERATURE=0.5
MAX_TOKENS=2048
```

它们可以表达相似的信息，但使用的语法、解析方式和适用场景不同。

对于 Agent 开发，尤其是存在大量多行提示词的情况，YAML 的可读性比较好。

---

<a id="create"></a>

### CodeAgent 构造参数逐项是什么意思？

**回答 12**

#### 6.8 创建 CodeAgent

这是整篇文章最核心的一段代码。

```python
agent = CodeAgent(
    model=model,
    tools=[final_answer],
    max_steps=6,
    verbosity_level=1,
    grammar=None,
    planning_interval=None,
    name=None,
    description=None,
    prompt_templates=prompt_templates
)
```

到这里，前面准备好的所有组件才真正组合起来。

```mermaid
flowchart TD
    A["大语言模型 model"] --> E["CodeAgent"]
    B["工具列表 tools"] --> E
    C["系统提示词 prompt_templates"] --> E
    D["运行参数 max_steps 等"] --> E
    E --> F["接收用户任务"]
    F --> G["模型决策与工具执行循环"]
    G --> H["返回最终答案"]
```

下面逐个解释参数。

| 参数 | 含义 |
|---|---|
| `model` | Agent 使用的大语言模型 |
| `tools` | Agent 可以调用的工具列表 |
| `max_steps` | Agent 最大执行步数 |
| `verbosity_level` | 执行日志的详细程度 |
| `grammar` | 用于约束模型输出格式的参数，取决于版本及后端支持 |
| `planning_interval` | 每隔多少执行步重新进行规划 |
| `name` | Agent 的名称 |
| `description` | Agent 的功能描述 |
| `prompt_templates` | Agent 使用的提示词模板 |

其中目前你只需要重点理解以下四个参数。

##### 1. model

```python
model=model
```

决定 Agent 使用哪个大语言模型。

##### 2. tools

```python
tools=[final_answer]
```

决定 Agent 有哪些可以使用的工具。

##### 3. max_steps

```python
max_steps=6
```

防止智能体一直运行下去。

例如：

```text
第1步：尝试查询时间，时区参数错误
第2步：修改时区参数并重新查询
第3步：获得正确时间
第4步：返回最终答案
```

如果 Agent 一直尝试却无法完成任务，最大执行步数就可以限制它的运行。

注意，`max_steps` 和 `max_tokens` 是两个完全不同的概念。

| 参数 | 限制的内容 |
|---|---|
| max_tokens | 单次模型调用的输出长度 |
| max_steps | Agent 的执行步数 |

一个执行步骤中也可能包含多个工具调用，执行步数和工具调用次数不一定相同。

##### 4. prompt_templates

```python
prompt_templates=prompt_templates
```

决定 Agent 遵循什么行为规则、如何表达动作以及如何完成任务。

---

<a id="logs"></a>

### 追问：verbosity_level=2 控制什么？如何看源码？

**回答 14**

#### 3. CodeAgent 里面的 verbosity_level=2 是什么参数？

你之前运行的代码：

```python
agent = CodeAgent(
    model=model,
    tools=[
        calculator,
        get_current_time
    ],
    max_steps=6,
    verbosity_level=2
)
```

`verbosity` 翻译成中文是详细程度、冗长程度。

`verbosity_level` 表示**日志输出的详细等级**。

它控制 Agent 在运行过程中向你展示多少执行信息。

##### 3.1 不同等级的区别

smolagents 使用 `LogLevel` 来管理日志输出等级。

| 参数值 | 对应名称 | 作用 |
|---|---|---|
| -1 | OFF | 关闭框架日志 |
| 0 | ERROR | 主要显示错误信息 |
| 1 | INFO | 显示常规执行过程，默认等级 |
| 2 | DEBUG | 显示更加详细的调试信息 |

默认等级通常是 `1`。[Agent 文档](https://huggingface.co/docs/smolagents/reference/agents) · [日志说明](https://deepwiki.com/huggingface/smolagents/7.1-command-line-interface)

你可以查看自己安装版本中的实际定义。

```python
from smolagents.monitoring import LogLevel

for level in LogLevel:
    print(level.name, level.value)
```

##### 3.2 举个具体的例子

假设执行相同的任务。

```python
result = agent.run(
    "请使用calculator计算123乘以456"
)

print(result)
```

下面是不同等级下的简化输出示意，具体显示内容与安装版本有关。

###### verbosity_level=-1

```text
56088
```

关闭框架日志，只保留自己 `print()` 的输出。

###### verbosity_level=0

如果没有报错：

```text
56088
```

如果出现异常，可能显示相关的错误日志。

###### verbosity_level=1

可能展示：

```text
New run

Task: 请使用calculator计算123乘以456

Step 1

Executing code:
result = calculator(123, 456)
final_answer(result)

Final answer: 56088

Duration: 1.2s
```

可以看到 Agent 的主要执行过程。

###### verbosity_level=2

可能展示更多调试信息，例如：

```text
New run

Task: 请使用calculator计算123乘以456

Model input:
...

Model output:
...

Step 1

Executing code:
result = calculator(123, 456)
final_answer(result)

Execution result:
56088

Final answer:
56088

Token usage:
...

Duration:
...
```

这些信息可以帮助你观察模型输入输出、代码执行过程、工具调用及异常情况。

##### 3.3 verbosity_level 会影响模型回答吗？

这是一个很重要的区别。

| 影响内容 | verbosity_level 是否直接影响 |
|---|---|
| 模型生成内容 | 否 |
| 模型推理能力 | 否 |
| 模型回答准确率 | 否 |
| 模型 Token 额度 | 否 |
| 工具调用能力 | 否 |
| 最大运行步数 | 否 |
| 日志输出详细程度 | 是 |
| 本地打印和日志开销 | 是 |

它控制的是框架向你展示多少运行信息。

这也是为什么我之前给你设置为：

```python
verbosity_level=2
```

因为你目前处于学习阶段，需要观察 Agent 内部的执行过程，方便理解和排查问题。

以后真正开发应用程序的时候，可以根据需求调整为 `1`、`0` 或 `-1`。

---

#### 4. 最后，将你目前接触到的参数统一梳理一下

```python
model = OpenAIModel(
    model_id="deepseek-flash",
    api_base="https://api.deepseek.com",
    api_key=api_key,
    max_tokens=2048,
    temperature=0.3
)

agent = CodeAgent(
    model=model,
    tools=[calculator, get_current_time],
    max_steps=6,
    verbosity_level=2
)
```

这些参数实际上分属于两个不同的层面。

| 参数 | 所属层面 | 控制内容 |
|---|---|---|
| model_id | 模型层 | 使用哪个大语言模型 |
| api_base | 模型层 | 请求发送到哪个服务器 |
| api_key | 模型层 | 身份认证 |
| max_tokens | 模型层 | 单次模型输出的最大 Token 数量 |
| temperature | 模型层 | 模型采样的随机性，需模型模式支持 |
| model | Agent 层 | 使用哪个模型对象 |
| tools | Agent 层 | 允许使用哪些工具 |
| max_steps | Agent 层 | 最大执行步数 |
| verbosity_level | Agent 层 | 日志输出的详细程度 |

你还可以直接使用下面几行代码查看这些类和函数的定义。

```python
import inspect

# 查看装饰器的源码
print(inspect.getsource(tool))

# 查看CodeAgent初始化参数
print(inspect.signature(CodeAgent.__init__))

# 查看Agent的run方法源码
print(inspect.getsource(CodeAgent.run))

# 查看模型初始化参数
print(inspect.signature(OpenAIModel.__init__))
```

尤其建议你接下来看看 `CodeAgent.run()` 的源码，这会帮助你将前面学习的 ReAct 循环和现在使用的 smolagents 框架真正联系起来。

<a id="register"></a>

### 为什么写好了工具还不能用？如何启动课程界面？

**回答 12**

> **补充说明**　课程的 launch() 为原示例。本地建议明确设置 share=False，详细启动方式见第 7 章。

#### 七、原文中最容易让人忽略的一个问题

你有没有发现一个奇怪的地方？

前面明明已经定义了：

```python
my_custom_tool
```

```python
get_current_time_in_timezone
```

```python
image_generation_tool
```

还导入了：

```python
DuckDuckGoSearchTool
```

但是创建 Agent 的时候却只写了：

```python
tools=[final_answer]
```

这是为什么？

**因为这是课程作者故意留给学习者完成的练习。**

原文最后明确表示，希望学习者自己尝试将已有工具或自定义工具添加到 Agent 中。[英文课程](https://huggingface.co/learn/agents-course/en/unit1/tutorial)

这也说明一个非常重要的问题：

**定义了工具，不代表 Agent 就自动拥有了这个工具。**

你必须将工具传递给 Agent。

例如：

```python
agent = CodeAgent(
    model=model,
    tools=[
        final_answer,
        get_current_time_in_timezone,
        my_custom_tool,
        DuckDuckGoSearchTool(),
        image_generation_tool
    ],
    max_steps=6
)
```

这样 Agent 才能够使用这些工具。

它和你以前学习的工具注册逻辑非常相似。

以前：

```python
tool_executor.registerTool(
    "calculator",
    "计算两个整数的乘积",
    calculator
)
```

现在：

```python
tools=[calculator]
```

具体的工具管理过程由框架负责。

这其实就是这篇文章希望你亲自动手操作的重点。

---

#### 八、启动 Gradio 网页界面

原文最后一行：

```python
GradioUI(agent).launch()
```

这行代码可以拆成两步。

```python
ui = GradioUI(agent)

ui.launch()
```

第一步：

```python
ui = GradioUI(agent)
```

将刚才创建好的 Agent 传入界面类。

第二步：

```python
ui.launch()
```

启动网页应用程序。

此时用户就可以通过类似 ChatGPT 的聊天界面与智能体进行交互。

这部分只负责用户交互和结果展示。

如果你使用 Jupyter Notebook，就可以直接写：

```python
agent.run("现在纽约几点？")
```

不需要先搭建网页。

---

## 6　在 Jupyter 里完成 DeepSeek 实验

> **补充导读**　下面保留教程第十步的编号，按 10.1 到 10.7 依次执行。先直接调用 calculator(123, 456) 验证结果为 56088，再让 Agent 调用并检查日志，就能把函数问题和模型调用问题分开。

<a id="practice"></a>

### 第十步完整代码怎样运行？

**回答 12**

#### 十、结合你自己的环境，使用 DeepSeek 完成这篇教程

我建议你现阶段先用 Jupyter Notebook 跑通这个实验，这样可以把注意力集中在 Agent 本身。

不需要 Hugging Face 推理额度，也不需要创建 Space。

##### 10.1 安装依赖

```python
%pip install -U smolagents openai pytz
```

##### 10.2 导入模块

```python
from smolagents import CodeAgent, OpenAIModel, tool
from getpass import getpass

import datetime
import pytz
```

##### 10.3 初始化 DeepSeek 模型

```python
model = OpenAIModel(
    model_id="deepseek-flash",
    api_base="https://api.deepseek.com",
    api_key=getpass("请输入DeepSeek API Key："),
    max_tokens=2048,
    temperature=0.3
)
```

这里使用 `OpenAIModel` 来适配支持 OpenAI API 格式的模型服务，该类支持自定义 API 地址。[模型文档](https://huggingface.co/docs/smolagents/reference/models)

注意参数名称的区别。

| 原来的 OpenAI SDK | smolagents 中的 OpenAIModel |
|---|---|
| `OpenAI` | `OpenAIModel` |
| `base_url` | `api_base` |
| `api_key` | `api_key` |
| `model` | `model_id` |

##### 10.4 定义乘法工具

```python
@tool
def calculator(a: int, b: int) -> int:
    """计算两个整数的乘积。

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a * b
```

##### 10.5 定义时间查询工具

```python
@tool
def get_current_time(timezone: str) -> str:
    """获取指定时区的当前日期和时间。

    Args:
        timezone: 时区名称，例如Asia/Shanghai或America/New_York
    """
    try:
        tz = pytz.timezone(timezone)

        current_time = datetime.datetime.now(tz)

        return current_time.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    except pytz.UnknownTimeZoneError:
        return "时区名称错误，请重新选择有效时区"
```

##### 10.6 创建 Agent

```python
agent = CodeAgent(
    model=model,
    tools=[
        calculator,
        get_current_time
    ],
    max_steps=6,
    verbosity_level=2
)
```

这里使用框架默认的提示词和内置的最终答案机制，省去了课程模板中的额外文件。

`verbosity_level=2` 是为了让你在学习阶段看到更详细的执行日志。

##### 10.7 测试 Agent

先测试时间查询：

```python
result = agent.run(
    "请使用时间查询工具，告诉我现在纽约的时间。"
)

print(result)
```

再测试乘法工具：

```python
result = agent.run(
    "请调用calculator工具计算12345乘以6789。"
)

print(result)
```

最后测试多个工具组合：

```python
result = agent.run(
    """
    请帮我完成以下任务：
    1. 查询北京时间。
    2. 查询纽约时间。
    3. 使用calculator计算123乘以456。
    4. 将结果整理成表格。
    """
)

print(result)
```

这里我特意指定使用 `calculator` 工具，因为 CodeAgent 自身也可以直接生成乘法代码。如果不指定，它可能直接执行 `123 * 456`，从而看不到自定义工具被调用的过程。

这份代码根据当前接口文档改写，我没有使用你的 DeepSeek Key 实际执行验证。Agent 在一次任务中可能多次请求模型，因此也会相应消耗 API 额度。

---

<a id="run"></a>

### 为什么调用 agent.run 和请求一次模型不一样？

**回答 13**

#### 五、最后回到你准备运行的第十步

现在你再看下面这段代码，应该就比较容易理解了。

```python
model = OpenAIModel(
    model_id="deepseek-flash",
    api_base="https://api.deepseek.com",
    api_key=api_key
)
```

这一步创建了一个负责调用 DeepSeek 的模型对象。

```python
@tool
def calculator(a: int, b: int) -> int:
    """计算两个整数的乘积。

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a * b
```

这一步为 Agent 准备了一个实际能够执行任务的工具。

```python
agent = CodeAgent(
    model=model,
    tools=[calculator],
    max_steps=6
)
```

这一步将模型、工具、默认系统提示词以及框架内部的执行逻辑组合起来，形成一个完整的智能体对象。

```python
result = agent.run(
    "请调用calculator计算123乘以456"
)
```

这一步启动整个智能体的执行循环。

**你可以将调用大语言模型与调用智能体的区别记成下面两行代码。**

调用大语言模型：

```python
response = client.chat.completions.create(...)
```

调用完整的智能体：

```python
result = agent.run(...)
```

前者通常完成一次模型推理请求，后者内部可能完成多次模型推理请求、多次工具执行、结果反馈、异常处理和最终答案生成。

这就是为什么我们已经拥有了 DeepSeek 这个“大脑”，仍然需要 CodeAgent 来组织整个任务的执行。

<a id="summary"></a>

### 哪些知识要优先掌握？课程十二节如何串起来？

**回答 12**

#### 十一、这篇文章真正需要掌握哪些知识？

我按照学习的重要程度给你做一个划分。

| 知识点 | 重要程度 | 学习要求 |
|---|---|---|
| CodeAgent 的执行原理 | ★★★★★ | 必须理解 |
| Thought、Action、Observation 循环 | ★★★★★ | 必须理解 |
| `@tool` 装饰器 | ★★★★★ | 必须掌握 |
| 工具的类型注解和 Docstring | ★★★★★ | 必须掌握 |
| tools 参数注册工具 | ★★★★★ | 必须掌握 |
| 模型封装类 | ★★★★★ | 必须理解 |
| final_answer 结束机制 | ★★★★☆ | 重点理解 |
| max_steps | ★★★★☆ | 重点理解 |
| 系统提示词模板 | ★★★★☆ | 重点理解 |
| YAML 文件读取 | ★★★☆☆ | 了解即可 |
| load_tool | ★★★☆☆ | 了解即可 |
| Gradio 网页界面 | ★★☆☆☆ | 后续学习 |
| Hugging Face Spaces 部署 | ★★☆☆☆ | 后续学习 |

---

#### 十二、总结

如果让我将整篇文章重新整理成一份学习笔记，我会概括成以下八点。

1. 引入 smolagents 智能体框架，封装 Agent 开发过程中重复的底层操作。

2. 通过 `@tool` 装饰器，将普通 Python 函数转换成大语言模型能够识别和调用的工具。

3. 通过函数名称、类型注解和文档字符串，让框架自动获取工具的功能、输入参数和输出类型。

4. 初始化大语言模型，将其作为智能体理解任务、制定动作和生成代码的核心组件。

5. 加载系统提示词，规定智能体的行为规则及任务执行方式。

6. 使用 `CodeAgent` 将大语言模型、工具列表、系统提示词和运行参数组合起来。

7. 智能体通过生成 Python 代码、执行代码、获取执行结果的方式循环完成任务，并通过 `final_answer` 提交最终答案。

8. 通过 Gradio 和 Hugging Face Spaces 将智能体部署为可以与用户进行交互的网页应用。

**我认为你现阶段最应该理解的是，从手动实现 Agent 到使用 Agent 框架，究竟有哪些代码被封装起来了。**

你之前学过的 `ToolExecutor`、正则表达式解析、系统提示词、模型调用、ReAct 循环等知识，在这个框架中依然有其对应的功能。理解这些对应关系之后，你再去学习 LangChain、LangGraph、AutoGen 等其他 Agent 框架，就会容易很多。

---

## 7　把 Agent 接进 GradioUI

> **补充导读**　安装、建模、启动是三个步骤。遇到报错先确认内核环境。修改布局时通常只需重跑启动单元格，然后打开新端口。

<a id="ui"></a>

### 已有 agent，怎样添加网页界面？

**回答 15**

你现在已经成功创建了一个 `CodeAgent`，接下来只需要给它添加一个**可视化聊天界面（GradioUI）**，就可以像使用 ChatGPT 一样，在网页的输入框中与自己搭建的 Agent 进行交互。

而且你可以直接在目前的 Jupyter Notebook 中操作，不需要部署到 Hugging Face Spaces。

#### 一、GradioUI 是什么？

你之前运行 Agent 的方式是：

```python
result = agent.run("现在纽约几点？")

print(result)
```

每次想提出新的问题，都需要修改代码并重新运行单元格。

使用 GradioUI 之后，你可以直接在网页输入框中输入问题。

整个程序的结构就变成了：

```mermaid
flowchart TD
    A["用户"] <-->|输入问题和接收回答| B["GradioUI 网页界面"]
    B <-->|传递任务和返回结果| C["CodeAgent"]
    C <-->|分析任务和生成代码| D["DeepSeek API"]
    C <--> E["Python 代码执行器"]
    E --> F["calculator 计算器"]
    E --> G["get_current_time 时间工具"]

    style B fill:#FFE0A3,color:#222
    style C fill:#B9E5CA,color:#222
    style D fill:#C8DFFF,color:#222
```

GradioUI 主要负责：

1. 提供网页聊天界面。
2. 接收用户输入。
3. 将用户的问题传递给 Agent。
4. 展示 Agent 的执行过程。
5. 展示工具调用结果。
6. 展示最终回答。
7. 支持连续对话。

#### 二、如何在你现有的代码中使用？

##### 第一步：安装 Gradio 相关依赖

在 Jupyter Notebook 中新建一个单元格，运行：

```python
%pip install "smolagents[gradio]"
```

这里的 `[gradio]` 表示安装 smolagents 的 Gradio 可选依赖，这是官方文档推荐的安装方式。[官方文档](https://huggingface.co/docs/smolagents/reference/agents)

<a id="win"></a>

### 安装追问：下载超时、10054 和 WinError 32 分别是什么？

**回答 16**

> **补充说明**　在 Notebook 用 import sys 和 print(sys.executable) 确认解释器路径。--no-cache-dir 能禁用缓存，不能主动解除文件占用。

从你的截图来看，安装 Gradio 失败主要有两个原因，分别是**网络下载超时和临时文件被占用**。

#### 1. 网络下载超时

截图中反复出现：

```text
WARNING: Connection timed out while downloading.
```

以及：

```text
ConnectionResetError(10054, '远程主机强迫关闭了一个现有的连接。')
```

说明你在访问 Python 官方下载服务器 `files.pythonhosted.org` 时，网络连接不稳定。

Gradio 的安装包大小为 31.4 MB，但下载到 11 MB 左右就中断了，而且已经尝试了多次断点续传。

#### 2. 临时文件被占用

最终导致安装失败的是：

```text
ERROR: Could not install packages due to an OSError:
[WinError 32] 另一个程序正在使用此文件，进程无法访问。
```

被占用的是临时目录中的安装包：

```text
gradio-6.34.0-py3-none-any.whl
```

可能是下载中断后文件没有及时释放，也可能是其他 Python 进程或杀毒软件正在访问该文件。

#### 3. 解决办法（推荐）

先重启 Jupyter Notebook 的内核，然后使用清华大学的 PyPI 镜像重新安装。

在 Notebook 中运行：

```python
%pip install "smolagents[gradio]" -i https://pypi.tuna.tsinghua.edu.cn/simple --default-timeout=120 --no-cache-dir
```

这些参数的含义如下。

| 参数 | 作用 |
|---|---|
| `-i` | 指定 Python 包下载源 |
| 清华镜像地址 | 尝试改善下载速度 |
| `--default-timeout=120` | 将网络超时时间延长至120秒 |
| `--no-cache-dir` | 本次安装不使用 pip 缓存 |

如果仍然出现 `WinError 32`，可以关闭 Jupyter Notebook 及其启动终端，然后在 Windows CMD 中使用你之前的 Python 环境安装：

```cmd
D:\python\python.exe -m pip install "smolagents[gradio]" -i https://pypi.tuna.tsinghua.edu.cn/simple --default-timeout=120 --no-cache-dir
```

#### 4. 验证是否安装成功

安装完成后，重启 Jupyter 内核，运行：

```python
import gradio as gr
from smolagents import GradioUI

print(gr.__version__)
print("安装成功")
```

没有报错就可以继续运行之前的 Agent 代码。

另外，截图最后两行：

```text
A new release of pip is available
```

只是提示你有新版本的 pip 可以更新，与本次安装失败没有直接关系，暂时不用管它。

<a id="uicode"></a>

### 如何导入、启动、设置记忆并测试网页？

**回答 15**

##### 第二步：导入 GradioUI

```python
from smolagents import GradioUI
```

如果出现导入错误，可以重启 Jupyter 内核，然后重新运行之前创建模型和 Agent 的代码。

注意，原教程使用的是：

```python
from Gradio_UI import GradioUI
```

那是因为课程作者在项目中额外提供了一个 `Gradio_UI.py` 文件。

我们这里直接使用 smolagents 库自带的 `GradioUI`，更加方便。

##### 第三步：启动网页界面

如果你之前已经运行了：

```python
agent = CodeAgent(
    model=model,
    tools=[
        calculator,
        get_current_time
    ],
    max_steps=6,
    verbosity_level=2
)
```

那么直接在下面添加：

```python
ui = GradioUI(agent)

ui.launch(
    share=False,
    inbrowser=True
)
```

就可以了。

**你之前定义的模型和工具都不需要修改。**

运行成功后，通常会出现类似以下输出：

```text
Running on local URL: http://127.0.0.1:7860
```

浏览器会自动打开网页。如果没有自动打开，就点击实际输出的链接。

然后你就可以在网页中直接提问了。

---

#### 三、完整代码版本

为了方便你整理 Notebook，我把之前的代码和 GradioUI 整合起来。

##### 3.1 导入相关库

```python
from smolagents import CodeAgent, OpenAIModel, tool, GradioUI
from getpass import getpass

import datetime
import pytz
```

##### 3.2 初始化 DeepSeek

```python
model = OpenAIModel(
    model_id="deepseek-flash",
    api_base="https://api.deepseek.com",
    api_key=getpass("请输入DeepSeek API Key："),
    max_tokens=2048,
    temperature=0.3
)
```

##### 3.3 定义计算器工具

```python
@tool
def calculator(a: int, b: int) -> int:
    """计算两个整数的乘积。

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a * b
```

##### 3.4 定义时间查询工具

```python
@tool
def get_current_time(timezone: str) -> str:
    """获取指定时区的当前日期和时间。

    Args:
        timezone: 时区名称，例如Asia/Shanghai或America/New_York
    """

    try:
        tz = pytz.timezone(timezone)

        current_time = datetime.datetime.now(tz)

        return current_time.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    except pytz.UnknownTimeZoneError:
        return "时区名称错误，请重新选择有效时区"
```

##### 3.5 创建 Agent

```python
agent = CodeAgent(
    model=model,
    tools=[
        calculator,
        get_current_time
    ],
    max_steps=6,
    verbosity_level=2
)
```

##### 3.6 创建并启动 GradioUI

```python
ui = GradioUI(
    agent,
    reset_agent_memory=False
)

ui.launch(
    share=False,
    inbrowser=True,
    inline=False,
    server_name="127.0.0.1",
    server_port=7860
)
```

以后你启动这个 Notebook，按顺序运行上述代码即可。

---

#### 四、GradioUI 中的参数是什么意思？

##### 4.1 创建界面

```python
ui = GradioUI(
    agent,
    reset_agent_memory=False
)
```

和之前创建 CodeAgent 一样，这里也是实例化一个类。

| 参数 | 含义 |
|---|---|
| `agent` | 网页界面所连接的智能体对象 |
| `reset_agent_memory` | 是否在每次交互开始时重置 Agent 记忆 |
| `file_upload_folder` | 可选的上传文件保存目录 |

其中，`reset_agent_memory` 比较重要。

###### 设置为 True

```python
reset_agent_memory=True
```

每次交互开始时重置 Agent 的运行记忆。

###### 设置为 False

```python
reset_agent_memory=False
```

允许 Agent 在连续交互中保留之前的运行记忆。

例如：

```text
用户：我的名字叫张三。

Agent：你好，张三。

用户：我刚才说我叫什么？

Agent：你刚才说你叫张三。
```

这种记忆通常属于当前运行期间的记忆，关闭程序后并不会自动永久保存。

另外，随着历史消息逐渐增加，模型的输入 Token 消耗也可能增加。

##### 4.2 启动界面

```python
ui.launch(
    share=False,
    inbrowser=True,
    inline=False,
    server_name="127.0.0.1",
    server_port=7860
)
```

| 参数 | 含义 |
|---|---|
| `share=False` | 不创建公网分享链接 |
| `inbrowser=True` | 自动打开浏览器 |
| `server_name` | 指定服务器监听地址 |
| `server_port` | 指定服务器监听端口 |
| `inline=True` | 可以在 Notebook 中内嵌展示界面 |
| `debug=True` | 开启调试模式 |

###### share 参数

```python
share=False
```

只在本地使用。

```python
share=True
```

可以创建临时公网访问链接。

这里我建议你先使用 **`share=False`**。smolagents 官方文档中的 `GradioUI.launch()` 默认分享参数为 `True`，所以建议明确指定。[官方文档](https://huggingface.co/docs/smolagents/reference/agents)

毕竟你的 Agent 连接着自己的 DeepSeek API Key，其他人使用公开界面也可能消耗你的 API 余额，而且 CodeAgent 具备代码执行能力。

###### server_name 参数

```python
server_name="127.0.0.1"
```

表示本机回环地址，只允许本机访问。

###### server_port 参数

```python
server_port=7860
```

表示程序使用 7860 端口。

组合起来就是：

```text
http://127.0.0.1:7860
```

如果提示端口被占用，可以改成：

```python
server_port=7861
```

也可以直接省略该参数，让 Gradio 自动寻找可用端口。

---

#### 五、如果只想在 Jupyter Notebook 中显示聊天界面

不想另外打开一个浏览器标签页，也可以尝试：

```python
ui = GradioUI(agent)

ui.launch(
    share=False,
    inline=True,
    inbrowser=False
)
```

这样聊天界面可以直接嵌入 Jupyter Notebook 的单元格输出区域。

#### 六、启动后可以测试哪些问题？

建议你依次测试以下问题，观察 Agent 如何选择工具。

###### 测试一：普通对话

```text
你好，请介绍一下你自己。
```

观察是否直接回答。

###### 测试二：单个工具调用

```text
请使用calculator工具计算123456乘以789。
```

观察是否生成调用 `calculator` 的代码。

###### 测试三：时间查询

```text
请查询现在美国纽约的准确时间。
```

观察是否调用 `get_current_time`。

###### 测试四：多个工具组合

```text
请分别查询北京、纽约、东京、伦敦的当前时间，
然后计算12345乘以6789的结果，
最后将所有结果整理成Markdown表格。
```

###### 测试五：上下文记忆

第一次输入：

```text
我的名字叫小张，我是一名数据分析师。
```

第二次输入：

```text
我叫什么名字？我的职业是什么？
```

观察 Agent 是否保留了之前的交互信息。

---

**如果你前面的代码都已经成功运行了，那么现在实际上只需要新增下面两个单元格。**

```python
%pip install "smolagents[gradio]"
```

```python
from smolagents import GradioUI

ui = GradioUI(agent, reset_agent_memory=False)

ui.launch(share=False, inbrowser=True)
```

这就是将你目前的命令式 Agent 转换成一个具有网页聊天界面的 Agent 最简单的方法。

<a id="css"></a>

### 怎样让聊天区占满窗口、输入框靠近底部？

**回答 17**

> **补充说明**　这是第一次尝试。用户反馈 CSS 未改变界面，保留此方案便于与下一节比较。另一个 Blocks 示例以简化界面为目标。

可以调整。你截图中的界面是 `smolagents` 自带的 `GradioUI` 默认布局，从截图来看，聊天区域的高度大约只有 400px，导致下半部分出现了大量空白。

你想要的效果类似于 ChatGPT 的布局：

- 左侧保留历史对话和新建对话按钮。
- 右侧聊天记录占满剩余空间。
- 输入框始终位于页面底部。
- 对话内容过多时，仅聊天区域出现滚动条。
- 根据浏览器窗口大小自动调整高度。

这些可以通过自定义 CSS 来实现，Gradio 官方也支持自定义 CSS 样式。[自定义 CSS](https://gradio.app/guides/custom-CSS-and-JS)

#### 1. 修改你之前的启动代码

之前的模型、工具、CodeAgent 都不需要修改，只需要修改最后启动界面的部分。

将原来的：

```python
ui = GradioUI(agent, reset_agent_memory=False)

ui.launch(
    share=False,
    inbrowser=True
)
```

替换成下面的代码，先尝试这个方案。

```python
from smolagents import GradioUI

custom_css = """
/* 让页面充分利用浏览器宽度 */
.gradio-container {
    max-width: 100% !important;
    padding: 10px 20px !important;
}

/* 调整聊天区域的高度 */
.gradio-container .chatbot,
.gradio-container .bubble-wrap {
    height: calc(100dvh - 160px) !important;
    max-height: calc(100dvh - 160px) !important;
}

/* 让聊天内容可以滚动 */
.gradio-container .bubble-wrap {
    overflow-y: auto !important;
}

/* 隐藏底部Gradio信息栏 */
footer {
    display: none !important;
}
"""

ui = GradioUI(
    agent,
    reset_agent_memory=False
)

ui.launch(
    share=False,
    inbrowser=True,
    inline=False,
    css=custom_css,
    server_port=7861
)
```

这里使用 `7861` 端口，是为了防止你之前运行的 `7860` 端口仍然被占用。

这个方案适用于支持在 `launch()` 中传入 CSS 的 Gradio 版本。由于不同版本的网页组件类名可能发生变化，我还没有在你的本地环境验证实际显示效果。

#### 2. 这段 CSS 是什么意思？

最关键的是这一行：

```css
height: calc(100dvh - 160px);
```

其中：

| 参数 | 含义 |
|---|---|
| `height` | 元素的高度 |
| `100dvh` | 浏览器当前可视区域的全部高度 |
| `160px` | 给标题、输入框、间距等预留的高度 |
| `calc()` | CSS 中的动态计算函数 |
| `!important` | 提高这条样式的优先级 |

例如：

| 浏览器可视区域高度 | 聊天区域高度 |
|---|---:|
| 720px | 560px |
| 900px | 740px |
| 1080px | 920px |
| 1440px | 1280px |

这样聊天区域就可以随着窗口高度动态变化，将下方输入框推到页面底部附近。

如果你觉得输入框距离底部还有一段空白，可以把：

```css
calc(100dvh - 160px)
```

改成：

```css
calc(100dvh - 140px)
```

如果输入框超出了页面底部，就增大减去的数值。

#### 3. 能不能完全自定义整个界面？

当然可以。

你目前使用的是：

```python
from smolagents import GradioUI
```

这是 smolagents 已经封装好的聊天界面。

其实还可以直接使用：

```python
import gradio as gr
```

自己设计整个网页。

两种方式的区别如下。

| 功能 | GradioUI | 自定义 Gradio |
|---|---|---|
| 快速创建聊天界面 | 非常方便 | 需要自己编写 |
| 展示 Agent 执行步骤 | 内置支持 | 需要自己实现 |
| 历史对话管理 | 内置支持 | 可以自行设计 |
| 调整输入框位置 | 受默认布局限制 | 可以自由调整 |
| 调整聊天窗口大小 | 通过样式调整 | 可以直接控制 |
| 添加模型选择下拉框 | 需要额外修改 | 可以 |
| 添加 temperature 调节滑块 | 需要额外修改 | 可以 |
| 上传 Excel 文件 | 需要额外配置和处理 | 可以自行设计 |
| 自定义整体视觉风格 | 有一定限制 | 自由度更高 |

例如你可以使用以下方式自行搭建一个简洁的全屏聊天界面。

```python
import gradio as gr

def chat(message, history):

    response = agent.run(
        message,
        reset=not bool(history)
    )

    return str(response)


with gr.Blocks(
    fill_height=True,
    fill_width=True
) as demo:

    gr.Markdown("# 我的 DeepSeek Agent")

    chatbot = gr.Chatbot(
        value=[],
        scale=1,
        height=None
    )

    gr.ChatInterface(
        fn=chat,
        chatbot=chatbot,
        fill_height=True
    )


demo.launch(
    share=False,
    inbrowser=True,
    inline=False,
    server_port=7862
)
```

这个简化版主要展示最终回答，不会自动展示你截图中的 Step、Execution Logs 等中间执行信息。

---

#### 4. 我更建议你后续学习哪一种？

结合你目前学习 Agent 开发的进度，我建议你先使用第一种方法，保留工具调用过程，方便观察智能体是如何工作的。

等你熟悉之后，再学习自定义 Gradio 界面。

这样以后你完全可以自己设计一个类似 ChatGPT 的智能体应用，甚至将你之前想做的商标侵权初筛功能接入进去，包括：

- 左侧历史对话。
- 中间聊天窗口。
- 底部输入框。
- Excel 文件上传。
- DeepSeek 模型切换。
- 工具调用过程折叠展示。
- 商标查询进度展示。
- 处理完成后的 Excel 下载按钮。

这些都属于前端交互层的功能，底层仍然可以使用你现在学习的 CodeAgent。

<a id="fix"></a>

### 追问：CSS 没变化怎么办？直接设置高度的成功方案

**回答 18**

> **补充说明**　用户在运行后确认“好了”。代码中的 7863 是这次新服务的端口。以下结尾保留当时尚未验证的原话。

那说明上一次添加的 CSS 没有成功作用到实际的聊天组件。我们这次换一种方式，**直接修改 Gradio 聊天组件的高度参数。**

我查了一下 Gradio 官方文档，`gr.Chatbot()` 组件默认高度正好是 `400px`，和你截图中显示的高度一致。同时它支持使用 CSS 单位设置动态高度。[Chatbot 文档](https://gradio.app/docs/gradio/chatbot)

#### 1. 尝试直接修改组件高度

保留你之前创建的 `agent`，将最后启动界面的代码全部替换为以下内容。

```python
import gradio as gr
from smolagents import GradioUI
from unittest.mock import patch
from functools import wraps

# 保存原始的聊天组件初始化方法
original_init = gr.Chatbot.__init__

# 修改聊天组件的高度
@wraps(original_init)
def custom_init(self, *args, **kwargs):

    kwargs["height"] = "calc(100dvh - 160px)"

    original_init(self, *args, **kwargs)


# 临时替换聊天组件的初始化方法
with patch.object(gr.Chatbot, "__init__", custom_init):

    ui = GradioUI(
        agent,
        reset_agent_memory=False
    )

    ui.launch(
        share=False,
        inbrowser=True,
        inline=False,
        server_port=7863
    )
```

运行后注意查看新打开的网页：

**http://127.0.0.1:7863**

不要继续查看之前的 `7860` 或 `7861` 页面，那些页面仍然运行着之前的程序。

#### 2. 如果仍然没有变化

你在 Jupyter 中新建一个单元格，运行下面的代码：

```python
import inspect
import gradio
import smolagents

print("Gradio版本：", gradio.__version__)
print("smolagents版本：", smolagents.__version__)

print(inspect.getsource(GradioUI.launch))
```

如果没有看到创建聊天组件的代码，再运行：

```python
print(inspect.getsource(GradioUI))
```

把输出的源码发给我。

我需要看一下你安装的 `GradioUI` 类内部究竟是如何创建聊天窗口的，这样就可以针对你实际安装的版本进行修改。

**最终目标是保留你现在的所有功能，只调整布局。**

- 左侧历史对话保留。
- Step 执行过程保留。
- 工具调用日志保留。
- 聊天框高度自适应浏览器窗口。
- 输入框停留在页面底部。
- 消除下半部分的大面积空白。

上面的临时替换方案尚未在你的环境中实际验证，但不会永久修改你安装的第三方库源码。

> **补充复盘**　原始构造方法保存在 original_init 中。patch.object 临时替换这个方法，让新组件在创建时就接收动态高度。退出 with 后恢复原方法，已创建的组件仍保留初始化结果。这个技巧会影响同一进程内该时段创建的其他 Chatbot。它通过扩大聊天区把输入框推近底部，输入框多行展开时仍可能需要调整 160px。

---

## 8　笔记命名与 GitHub 提交

> **补充导读**　原来的七章交付说明、标题建议和提交文案一并收录。第一版的链接指向当时的文件，章节数与篇幅不适用于本版。

<a id="first"></a>

### 第一版笔记当时是怎样整理的？

**回答 19**

已经整理好了，共 **7 个章节，约 1.9 万字符**。

[DeepSeek-Agent学习笔记.md](sandbox:/C:/Users/Administrator/Documents/Codex/2026-12-22/new-chat-3/DeepSeek-Agent学习笔记.md)

笔记主要包含：

1. ReAct 原理与 CodeAgent 的运行机制
2. SDK、API、模型、推理服务商及路由关系
3. Hugging Face 调用报错与解决过程
4. `@tool` 装饰器、temperature 数学原理及日志参数
5. YAML 与 TXT、JSON 等文件格式的区别
6. smolagents 教程解析及 DeepSeek 完整实践代码
7. GradioUI 的安装、使用及界面高度调整

按照你的要求，保留了**以问题为标题、以解答为正文**的形式，将后续追问合并到了对应知识点中，删减了重复内容，同时保留了代码示例、数学公式、流程图以及最终验证成功的解决方案。

<a id="title"></a>

### 根据内容应该给 Markdown 文件取什么标题？

**回答 20**

#### 从大语言模型到智能体：Agent 核心原理与 smolagents 开发实战

副标题：基于 DeepSeek API 的模型调用、ReAct 机制、工具封装与 Gradio 可视化交互

建议文件名：`从大语言模型到智能体：Agent核心原理与smolagents开发实战.md`

<a id="git"></a>

### GitHub 的 Commit changes 上下两个框有什么区别？

**回答 21**

这是 GitHub 上传文件时的 **Commit changes（提交更改）** 界面。

| 输入框 | 英文名称 | 含义 | 是否必填 |
|---|---|---|---|
| 上方 | Commit message | 提交标题，简要概括本次修改 | 有默认值 |
| 下方 | Extended description | 提交说明，详细描述本次修改 | 选填 |

结合你刚才整理的 Markdown 笔记，可以这样填写。

**上方（提交标题）：**

```text
新增 Agent 核心原理与 smolagents 开发实战笔记
```

**下方（详细说明）：**

```text
1. 梳理大语言模型与智能体的关系
2. 解析 API、SDK 与推理服务商的调用机制
3. 总结 ReAct 原理及 CodeAgent 执行流程
4. 介绍工具封装、装饰器及 YAML 配置
5. 实现基于 DeepSeek API 的智能体开发
6. 完成 GradioUI 可视化界面搭建与优化
```

如果只是个人学习笔记仓库，**填写上面的标题就够了，下面可以留空。**

这两个框记录的是本次提交的历史信息，不会修改你的 Markdown 文件名或文件内容。

---

## 附录　对话中查阅和整理资料时的进度说明

以下保留各次正式回答前的短消息，便于区分当时准备核查的假设和随后得到的结论。

| 对应回答 | 当时的说明 |
|---|---|
| 02 | 我先核对 Hugging Face 官方文档和这个模型的服务商列表，看看你在 Jupyter 里需要改哪几行。 |
| 03 | 这次自动选择也没找到服务商。我会核对官方示例，找一个不用猜模型名称的测试方法。 |
| 04 | 我会核对 Token 所需的权限，并看看怎么区分账号权限问题和客户端找不到服务商的问题。 |
| 06 | 我会查一下 `huggingface_hub` 在什么情况下抛出这条错误，再给你一段能在当前 Notebook 里定位原因的代码。 |
| 08 | 这次服务器返回了 `402`。我会核对 Hugging Face 的计费说明，看看怎么在不重复调用模型的情况下查清原因。 |
| 09 | 我核对一下 DeepSeek 官方接口地址和模型名，保留你现有的 `getpass` 输入方式。 |
| 11 | 我会对照你前面两段代码和 Hugging Face 的调用逻辑，具体讲清楚谁来查服务商、什么时候查。 |
| 12 | 我会对照中英文原文，按代码执行顺序讲清楚每一步在做什么，再结合你已经跑通的 DeepSeek 代码说明怎么理解这篇教程。 |
| 13 | 我会对照 `CodeAgent` 的执行流程，用图里的纽约时间和乘法例子讲清楚谁写代码、谁运行代码，再用同一段提示词比较 YAML 和 TXT。 |
| 14 | 我会核对 DeepSeek 的 `temperature` 范围和生效条件，再查 `smolagents` 对 `@tool` 和日志等级的定义。 |
| 15 | 我先核对 `smolagents` 自带的 `GradioUI` 和课程模板里的版本，看看怎么直接接上你在 Jupyter 里创建好的 `agent`。 |
| 17 | 我先查一下 `GradioUI` 怎么设置聊天区高度，尽量保留你截图里的历史会话和工具执行日志，只改最后启动界面的代码。 |
| 18 | 上次的 CSS 没起作用。我会核对 `GradioUI` 创建聊天组件的方式，找一个能直接控制高度、保留执行日志的改法。 |
| 19 | 我会按问题归类，把追问并回对应章节，保留关键代码、报错和你验证成功的 Gradio 布局方案。重复解释会合并，之前需要修正的地方也会在笔记里标清楚。 |
| 19 | 前两章已经把“谁写代码、谁执行代码”和“谁来选服务商”分别讲清楚了。接下来我会把报错按发生顺序整理，并把能直接运行的 Notebook 代码和原理示例分开。 |
| 19 | 报错、装饰器和 YAML 的追问已经归到对应小节。最后两章会按 Jupyter 单元格顺序写，单独标出你实测有效的界面修改，避免下次复现时又从无效的 CSS 方案开始。 |

## 补充总结　怎样确认一次 Agent 调用真的成功了？

1. **先验证本地函数。** 用已知输入检查输出。123 × 456 应得到 56088，12345 × 6789 应得到 83810205，123456 × 789 应得到 97406784。若这里不对，先查函数本身。
2. **再验证工具有没有被调用。** 结果正确不等于使用了指定工具。展开 Step 里的代码，区分直接计算、调用 calculator 和直接提交 final_answer。只看到 python_interpreter 标签，还不足以确认具体调用了哪个函数。
3. **检查反馈如何影响下一步。** 时间查询可以更换时区，库存实验可以将 SKU002 的数量从 250 改为 260。观察执行结果是否改变，再检查最终答案有没有采用新结果。
4. **最后分开验证页面和记忆。** 把浏览器缩小再放大，观察聊天区域是否跟着变高；接着问一个需要上一轮信息的问题。网页仍显示旧消息、模型能使用上一轮上下文、重启后还能恢复历史，是三种不同的能力。

[返回问题目录](#问题目录)
