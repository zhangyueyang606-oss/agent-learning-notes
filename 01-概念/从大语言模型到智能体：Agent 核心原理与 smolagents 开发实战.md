# 从一次 API 调用到能使用工具的 Agent

**学习环境**　Windows · Jupyter Notebook · DeepSeek 官方 API · smolagents · Gradio

**读法**　想直接复现实验，先看第 6、7 节。想知道为什么一次提问会调用两次模型，从第 1 节开始。第 3 节保留了 Hugging Face 排错经过，方便以后按报错定位。

| 章节 | 当时最想弄明白的问题 |
|---|---|
| 1　ReAct 与 CodeAgent | DeepSeek 已经会写代码了，还需要谁？ |
| 2　模型、SDK 与服务商 | 为什么能用 OpenAI 的包、HF 的 Key、DeepSeek 的模型？ |
| 3　调用失败的排查顺序 | 400、ValueError、402 分别发生在哪里？ |
| 4　工具与运行参数 | @tool 从哪来？temperature 和日志等级分别控制什么？ |
| 5　提示词与文件格式 | 为什么把提示词放在 YAML 里？改成 TXT 还能读吗？ |
| 6　课程模板与本地实验 | 如何在 Jupyter 中从零组装一个 Agent？ |
| 7　GradioUI | 如何保留历史记录和执行日志，让输入框靠近底部？ |

## 1. DeepSeek 是大脑，CodeAgent 具体是什么？

### 1.1 最开始截图里的英文系统提示词在要求什么？

下面是原意的中文整理。保留英文标记，方便对应之前写过的正则表达式。

```python
system_message = """
你是一名 AI 助手，目标是高效、准确地帮助用户，回答应清晰且有用。

可用工具 calculator 用于计算两个整数的乘积。
输入参数 a 和 b 均为整数，返回值也是整数。

任务可以按 Thought（思考）、Action（行动）、Observation（观察）
反复推进。需要使用工具时，按约定格式输出 Action: {JSON_BLOB}。
任务完成后，以 Final Answer: 开头给出最终答案。
"""
```

这里的 JSON_BLOB 是占位符。例如程序可以约定用下面的 JSON 表达一个动作。

```json
{"name": "calculator", "arguments": {"a": 123, "b": 456}}
```

这段提示词约定了模型和程序如何交流。**把工具写进提示词，不能让远程模型自动获得本地函数的执行权限。** 开发者还需要提供真实函数，以及能识别并执行动作的程序。Observation 应来自程序的实际执行结果。

### 1.2 我理解的 Agent 等于模型加工具，对吗？

从功能上可以这样理解。从程序实现上还要回答一个问题，谁把模型的输出变成一次真正的函数调用，再把结果送回模型？

以库存查询为例，下面的库存只存在于本地 Python 中。

```python
def get_inventory(sku):
    stock = {"SKU001": 100, "SKU002": 250}
    return stock.get(sku)  # 查不到时返回 None，避免将未知库存写成 0

code = 'get_inventory("SKU002")'
print(type(code))                # <class 'str'>
print(code)                      # get_inventory("SKU002")
print(get_inventory("SKU002"))   # 250
```

前两次打印显示模型可能返回的代码文本。最后一行才真的查了库存。只要把字典里的 250 改成 260，执行结果就会随之改变，代码文本却一字不变。这是区分“生成代码”和“执行代码”最直接的实验。

### 1.3 图里的 CodeAgent 是另一个模型吗？

`CodeAgent` 是 smolagents 提供的 Python 类。`agent = CodeAgent(...)` 创建实例，`agent.run(...)` 开始一次任务。图中它单独占一列，是为了显示谁负责发请求、管理工具执行、记录反馈和结束循环。

| 当用户要求查询纽约时间并计算 123 × 456 | 谁负责 |
|---|---|
| 整理任务、系统提示词、工具说明和历史记录 | CodeAgent |
| 识别纽约时区，决定调用哪些工具，生成代码 | DeepSeek |
| 提取代码，交给配置的执行器 | CodeAgent |
| 查询时钟、完成乘法 | Python 执行器和已注册工具 |
| 记录结果，必要时发起下一次模型请求 | CodeAgent |
| 根据反馈继续操作或组织答案 | DeepSeek |
| 识别最终答案并返回给调用方 | CodeAgent |

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as CodeAgent
    participant M as DeepSeek
    participant T as Python工具
    U->>A: 查询纽约时间并计算乘积
    A->>M: 任务和可用工具说明
    M-->>A: 生成两次工具调用的代码
    A->>T: 查询纽约时间
    T-->>A: 当时的时钟读数
    A->>T: 计算 123 × 456
    T-->>A: 56088
    A->>M: 反馈执行结果
    M-->>A: 生成提交最终答案的代码
    A-->>U: 返回时间和乘积
```

图里展示的是一种可能的执行顺序。如果模型在同一段代码中直接用工具结果调用 `final_answer(...)`，就可能省掉第二次模型请求。遇到错误时，也可以根据反馈调整参数，无需一开始就确定全部步骤。

### 1.4 我以前写的 ReActAgent、ToolExecutor 去哪里了？

以前的动作可能是 `calculator[123,456]`。你先用正则提取函数名和参数，再查找函数、转换类型并调用。CodeAgent 则允许模型用 Python 表达动作，例如：

```python
pairs = [(12, 15), (23, 18), (32, 24)]
total = sum(calculator(a, b) for a, b in pairs)
final_answer(total)  # 1362
```

一段代码可以包含变量、循环和多次调用。框架仍要负责提取代码、限制执行环境和收集反馈。不要直接用不受限制的 exec 运行模型输出。

| 自己写过的部分 | 在本次实验中对应什么 |
|---|---|
| HelloAgentsLLM | OpenAIModel 封装对 DeepSeek 的请求 |
| registerTool、getTool | @tool 提取工具信息，tools 列表交给框架管理 |
| _parse_output、_parse_action | 框架提取动作并交给执行器 |
| history、Observation | 运行记录和工具返回结果 |
| 循环、break | run、max_steps 和最终答案机制 |

**一次模型调用与一次 Agent 任务的区别**　调用 `client.chat.completions.create(...)` 通常只得到一轮模型响应。调用 `agent.run(...)` 可能包含多轮响应和多次工具执行。

## 2. 为什么能用 OpenAI 的包、Hugging Face 的 Key、DeepSeek 的模型？

### 2.1 它们能随意组合吗？

先看当时的两条调用路径。表中的 HF 模型名沿用当时的示例，是否在线需查实时列表。

| 项目 | 经过 Hugging Face Router | 直连 DeepSeek（本次跑通） |
|---|---|---|
| Python 客户端 | OpenAI SDK | OpenAI SDK |
| base_url | https://router.huggingface.co/v1 | https://api.deepseek.com |
| api_key | HF Token | DeepSeek API Key |
| model | deepseek-ai/DeepSeek-V4.1-Flash | deepseek-flash |
| 账户与计费 | Hugging Face | DeepSeek |

SDK 是 Python 开发工具包。API 是请求与响应所遵循的约定。Endpoint 是实际访问的地址。模型标识要能被目标平台识别，密钥也要由接收请求的平台认可。**判断请求发给谁，先看 base_url。**

### 2.2 什么叫 OpenAI 兼容？不用 SDK 行吗？

可以。下面两段是同一次请求的两种写法，选一种运行即可。运行两次就会发出两次请求。

```python
from getpass import getpass
from openai import OpenAI

key = getpass("请输入 DeepSeek API Key：").strip()
messages = [{"role": "user", "content": "法国的首都是哪里？"}]
client = OpenAI(base_url="https://api.deepseek.com", api_key=key)
response = client.chat.completions.create(
    model="deepseek-flash", messages=messages, max_tokens=200
)
print(response.choices[0].message.content)
```

沿用上面的 key 和 messages，换成普通 HTTP 请求。

```python
import requests

r = requests.post(
    "https://api.deepseek.com/chat/completions",
    headers={"Authorization": f"Bearer {key}"},
    json={"model": "deepseek-flash", "messages": messages, "max_tokens": 200},
    timeout=60
)
r.raise_for_status()
print(r.json()["choices"][0]["message"]["content"])
```

SDK 帮你拼接路径、设置请求头、序列化 JSON，并把返回内容转成对象。兼容范围要按接口看。支持 `/chat/completions` 并不能保证支持 `/responses`。遇到 404 时先核对最终请求路径。

### 2.3 接口就是推理服务商吗？同一个模型为什么有多个服务商？

训练产生模型参数，推理使用这些参数处理新输入。模型开发者发布模型后，获得许可的其他机构也可以用自己的 GPU 部署。负责实际运行模型的一方叫推理服务商。不同部署的速度、价格、上下文长度和工具支持可能不同。

一个平台能提供多个接口，一个统一接口也能把任务分发给多个服务商。Router 负责转发，`provider="auto"` 表示允许系统自动选择服务商，auto 本身不是公司名称。

### 2.4 为什么前一种方式需要查映射，后一种不用？

映射是一张对应表。下面是模拟数据，用来理解查询过程。

```python
mapping = {"模型A": ["服务商甲", "服务商乙"], "模型B": ["服务商乙"]}
print(mapping.get("模型A", []))  # 两个候选服务商
print(mapping.get("模型C", []))  # []
```

当 SDK 需要构造含具体服务商名称的路径时，得先知道选谁。你第一次报错的地址就包含 `/hf-inference/models/...`。另一次使用统一对话接口时，客户端始终把请求发到 `/v1/chat/completions`，模型名放在请求体中，HF 服务器负责路由。

| 比较 | 需要客户端匹配的调用路径 | 统一对话接口 |
|---|---|---|
| 发出推理请求前 | SDK 可能先查询模型与服务商的对应关系 | 客户端已经知道统一地址 |
| 映射缺失时 | 可能在本地抛出 ValueError | 服务器可能返回路由错误 |
| 认证和计费 | 仍然需要 | 仍然需要 |

这里比较的是两种调用路径。SDK 版本和任务类型会影响具体实现，不能仅凭 `InferenceClient` 类名断定路由一定在本地完成。换客户端也不会增加账户额度。

## 3. 为什么换了模型、换了 Token，还是调不通？

### 3.1 四次调用分别走到了哪里？

| 顺序 | 看到的结果 | 能确定什么 | 下一步 |
|---|---|---|---|
| 1 | 400 · Model not supported by provider hf-inference | 请求指向 hf-inference，它不支持当时请求的模型 | 检查模型、任务和服务商是否匹配 |
| 2 | ValueError · No Inference Provider available | 客户端未找到可用服务商，换了模型后仍出现 | 查映射、安装版本、实际访问地址，先别反复换 Key |
| 3 | HF Router 返回 402 | 已收到 HTTP 响应，提示支付或额度问题 | 查看响应正文和账单；不能据此推断已运行模型 |
| 4 | DeepSeek 官方 API 成功 | 直连路径可用 | 后续实验复用这组地址、模型名和密钥 |

最初使用 `text_generation("The capital of France is", max_new_tokens=100)` 做文本续写，默认返回字符串。换成 `chat_completion(messages=..., max_tokens=100)` 后，可以传 system、user 等角色，并从 `choices[0].message.content` 取结果。更换任务类型有助于匹配对话服务，但无法保证模型在线。

### 3.2 HF Token 应该怎么选？怎么知道问题出在哪里？

在 [Token 设置](https://huggingface.co/settings/tokens) 中选 Fine-grained 和 Inference 预设，确认勾选 **Make calls to Inference Providers**。Token 名称仅便于自己辨认。验证身份成功、拥有推理权限、存在可用服务商、账户有额度是四件不同的事。

下面是可选诊断，直连 DeepSeek 时可以跳过。先确认实际地址可信，再向官方地址提交 HF Token。

```python
import huggingface_hub
from huggingface_hub import constants, HfApi
from getpass import getpass

print(huggingface_hub.__version__)
print(constants.ENDPOINT)
hf = HfApi(endpoint="https://huggingface.co",
           token=getpass("请输入 HF Token：").strip())
print(hf.whoami()["name"])
info = hf.model_info("meta-llama/Llama-3.3-70B-Instruct",
                     expand=["inferenceProviderMapping"])
print(info.inference_provider_mapping)
```

查看映射中的 provider、status 和 task。如果返回空值，只能说明这次查询没有拿到对应信息。若环境中设置过 HF_ENDPOINT 镜像，注意元数据是否完整。要切回官方地址，可重启内核并在首次导入 huggingface_hub 前设置环境变量。

想查看路由目录时，可以直接查询公开列表，不必反复发起生成请求。

```python
import requests

r = requests.get("https://router.huggingface.co/v1/models", timeout=30)
r.raise_for_status()
for item in r.json()["data"]:
    if any(s in item["id"].lower() for s in ("deepseek", "llama", "qwen")):
        live = [p["provider"] for p in item.get("providers", [])
                if p.get("status") == "live"]
        print(item["id"], live or "响应中没有在线服务商明细")
```

若上一条 Notebook 错误是 APIStatusError，可在同一内核里查看保留的响应，无需重新请求。

```python
import sys
err = getattr(sys, "last_exc", None) or getattr(sys, "last_value", None)
resp = getattr(err, "response", None)
if resp is not None:
    print(resp.status_code, resp.text[:500])
```

遇到 402 时查 [HF 账单](https://huggingface.co/settings/billing) 和 [推理用量](https://huggingface.co/settings/inference-providers)。不同平台分别计费，ChatGPT Plus 不能抵扣这里的 API 费用。价格和免费额度以账户当前页面为准。

### 3.3 为什么我的 Key 后面还有一个密码框？

`getpass("请输入密钥：")` 括号内的字符串会显示在屏幕上。运行后，才在输入框粘贴密钥并回车，无需另外设置密码。若把密钥写进括号，就会把它当提示语显示。若完整密钥已经公开，撤销旧密钥并更换，同时清理代码和输出。

不想每次粘贴，可以在项目的 .env 文件中保存一行 `DEEPSEEK_API_KEY=你的密钥`，将 .env 加入 .gitignore，避免共享。安装 python-dotenv 后可这样读取。

```python
import os
from dotenv import load_dotenv

load_dotenv(".env")
key = os.environ["DEEPSEEK_API_KEY"]
print("已读取密钥", bool(key))
```

## 4. @tool、temperature 和 verbosity_level 分别在做什么？

### 4.1 没看到定义 tool 类，@tool 到底从哪里来？

它来自 `from smolagents import tool`。小写 tool 是装饰器函数。下面的实验 刻意省去 @，把 Python 自动完成的那次赋值写了出来。

```python
from smolagents import tool

def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积。

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a * b

print(type(multiply))
multiply = tool(multiply)
print(type(multiply))
print(multiply.name, multiply.description)
print(multiply.inputs, multiply.output_type)
print(multiply(3, 5))  # 15
```

把 `@tool` 放在函数定义上方，就不用再写 `multiply = tool(multiply)`。两种写法选一种。函数名提供工具名，文档字符串解释用途，Args 描述每个参数，类型注解说明输入和返回类型。这正对应最初提示词里的工具名称、功能、参数和输出。

**定义、注册、调用是三个动作。** @tool 创建工具对象，`tools=[multiply]` 把它交给 Agent，实际执行 `multiply(3, 5)` 才产生结果。只写了函数却忘记放进 tools，是课程模板中特意留下的练习。

### 4.2 temperature 是 0 到 1 吗？为什么调了没变化？

这次使用的 DeepSeek 对话接口接受 0 到 2。按本次查阅的官方说明，默认思考模式下 temperature 不生效，参数可以被接受却不改变采样。讨论低温更稳定之前，要先确认当前模型模式支持它。

当温度 T 大于 0 时，常见做法是先将 logits 除以 T，再做 Softmax。

$$
P_i = \frac{e^{z_i/T}}{\sum_j e^{z_j/T}}
$$

假设三个候选词的 logits 依次为 3、2、1，并忽略其他采样机制。

| 候选词 | T = 0.2 | T = 0.5 | T = 1 | T = 2 |
|---|---:|---:|---:|---:|
| 巴黎 | 99.33% | 86.68% | 66.52% | 50.65% |
| 伦敦 | 0.67% | 11.73% | 24.47% | 30.72% |
| 柏林 | 约 0.005% | 1.59% | 9.00% | 18.63% |

温度越低，概率越集中。温度升高，低分候选也更容易被选中。T = 0 不能直接代入公式，接口通常单独处理。低温也不能保证答案一定正确。

```python
import torch

logits = torch.tensor([3.0, 2.0, 1.0])
for t in (0.2, 0.5, 1.0, 2.0):
    print(t, torch.softmax(logits / t, dim=0))
```

### 4.3 verbosity_level=2 是让模型回答得更详细吗？

它控制框架输出多少运行日志。调试时用 2，观察执行代码和工具反馈。网页是否展示某条日志还取决于 UI。日志可能包含用户输入或工具数据，分享截图时注意遮挡。

| 等级 | 标识 | 常见用途 |
|---|---|---|
| -1 | OFF | 关闭框架日志，自己的 print 仍会执行 |
| 0 | ERROR | 关注错误 |
| 1 | INFO | 查看常规运行步骤 |
| 2 | DEBUG | 查看更详细的调试信息 |

`max_tokens` 限制单次模型生成长度，`max_steps` 限制一次任务的执行步数。一个步骤可以调用多个工具。想知道安装版本究竟如何定义，可在 Notebook 里直接检查。

```python
import inspect
from smolagents import CodeAgent, tool
from smolagents.monitoring import LogLevel

print([(x.name, x.value) for x in LogLevel])
print(inspect.getfile(tool))
print(inspect.signature(CodeAgent.__init__))
print(inspect.getsource(tool))
# 需要深入研究时再执行 print(inspect.getsource(CodeAgent.run))
```

## 5. YAML 和 TXT 文件的本质区别究竟在哪里？

### 5.1 如果我创建一个 config.txt，里面写 YAML，还能读取吗？

可以。先在一个空的练习目录中新建 config.txt，写入下面的内容。

```yaml
model:
  name: deepseek-flash
  temperature: 0.3
max_steps: 6
verbose: true
tools:
  - calculator
  - get_current_time
```

只读一次，然后对同一份文本做两种处理。

```python
from pathlib import Path
import yaml

text = Path("config.txt").read_text(encoding="utf-8")
print(type(text))                  # str
config = yaml.safe_load(text)
print(type(config))                # dict
print(config["model"]["name"])     # deepseek-flash
print(config["tools"][0])          # calculator
print(config["max_steps"] + 1)     # 7
```

把文件改成 .yaml 并相应修改读取路径，read_text 仍然得到字符串。**扩展名提示预期格式，内容决定能表达什么，解析器决定怎样还原数据。** YAML 也能表示列表或单个值，safe_load 不保证每次都返回字典。

### 5.2 为什么 Agent 的系统提示词要单独放在 prompts.yaml？

只保存一段话，TXT 很方便。需要分别读取系统规则、初始规划和更新规划时，可以给不同段落命名。

```yaml
system_prompt: |
  你可以使用已提供的工具。
  库存数量必须以查询结果为准。
planning:
  initial_plan: |
    确认需要查询哪些 SKU。
  update_plan: |
    检查是否有未查到的 SKU。
```

冒号分隔键和值，缩进表示层级，短横线表示列表项，竖线保留多行文本中的换行。用空格缩进。读取后可用 `prompts["planning"]["update_plan"]` 单独取出更新规划的提示词。

```python
with open("prompts.yaml", encoding="utf-8") as f:
    prompts = yaml.safe_load(f)
print(prompts["system_prompt"])
```

上例仅演示 YAML 的组织方式。课程模板有规定的字段及占位符，不能用这几行直接覆盖。第 6 节的本地实验使用框架默认提示词，无需创建 YAML 文件。

| 文件 | 本次学习中适合保存的内容 | 读取方法 |
|---|---|---|
| TXT | 单段纯文本 | f.read() |
| YAML | 分层配置、多段提示词 | yaml.safe_load |
| JSON | API 请求和响应 | json.load 或 response.json() |
| .env | 本地环境变量 | load_dotenv 后用 os.getenv |
| TOML | 项目配置 | tomllib.load |
| Markdown | 带标题、表格、代码的学习笔记 | 文本编辑器或 Markdown 阅读器 |

## 6. Hugging Face 这篇课到底让我做什么？怎样改成 DeepSeek 版本？

### 6.1 为什么要复制 Space？本地必须照做吗？

[中文课程](https://huggingface.co/learn/agents-course/zh-CN/unit1/tutorial) · [英文课程](https://huggingface.co/learn/agents-course/en/unit1/tutorial) · [原始 Space 模板](https://huggingface.co/spaces/agents-course/First_agent_template)

本课最值得动手的练习，是给工具列表加一个真正有用的函数，然后让 Agent 自己选择并执行。课程用生成猫的图片展示接入工具后的效果。复制 Space 是在自己的 HF 账号下获得项目副本，用于云端运行与展示。本地 Jupyter 实验可以直接跳过这一步。

| 原文 app.py 的执行顺序 | 作用及本地替换方式 |
|---|---|
| 导入 smolagents、日期时间等模块 | 本地只导入实际需要的模块 |
| 定义 my_custom_tool 和时区工具 | 前者留给学习者改写，这里改成乘法工具 |
| 创建 FinalAnswerTool | 原模板保留 final_answer，本地简化版使用框架内置机制 |
| InferenceClientModel 加载 Qwen Coder | 课程选用擅长代码生成的模型，本地改用 OpenAIModel 对接 DeepSeek |
| 加载远程图片工具或准备搜索工具 | 导入不等于注册。按需加入 tools，加载远程代码前先检查可信性 |
| 读取 prompts.yaml | 原模板传入 prompt_templates，本地先用默认模板 |
| 创建 CodeAgent | 核心参数是 model、tools、max_steps |
| 启动 GradioUI | 模板导入项目自己的 Gradio_UI.py，本地从 smolagents 导入 |

原文里 `tools=[final_answer]` 没有包含已定义的时区工具。要在原模板中启用它，改为 `tools=[final_answer, get_current_time_in_timezone]`。如果启用搜索工具，还要实例化并添加 `DuckDuckGoSearchTool()`。直接复制整份 app.py 到空 Notebook，可能因为缺少 Gradio_UI.py 或 tools/final_answer.py 而导入失败。

### 6.2 第十步的代码如何在 Jupyter 里完整复现？

以下单元格可以从新内核开始按顺序运行，不依赖前几章的变量。模型请求使用自己的 DeepSeek 额度。模型名沿用本次已跑通的配置。

**单元格 1　安装依赖**

```python
%pip install "smolagents[gradio]" openai pytz
```

安装或更新后如有提示，重启内核，从单元格 2 开始运行。用 %pip 可以把依赖装进当前 Notebook 内核对应的环境。

**单元格 2　连接模型**

```python
from getpass import getpass
from datetime import datetime
import pytz
from smolagents import CodeAgent, OpenAIModel, GradioUI, tool

model = OpenAIModel(
    model_id="deepseek-flash",
    api_base="https://api.deepseek.com",
    api_key=getpass("请输入 DeepSeek API Key：").strip(),
    max_tokens=2048,
    temperature=0.3
)
```

OpenAI SDK 用 base_url，smolagents 的 OpenAIModel 用 api_base。前者在 create 时传 model，后者在初始化时传 model_id。temperature 保留当时的设置，思考模式的限制见 4.2。

**单元格 3　定义并单独测试工具**

```python
@tool
def calculator(a: int, b: int) -> int:
    """计算两个整数的乘积。

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    return a * b


@tool
def get_current_time(timezone: str) -> str:
    """查询指定时区的当前时间。

    Args:
        timezone: 时区名称，例如 Asia/Shanghai 或 America/New_York
    """
    try:
        tz = pytz.timezone(timezone)
        return datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S %Z")
    except pytz.UnknownTimeZoneError:
        return "时区名称无效，请改用有效的地区/城市名称。"


assert calculator(123, 456) == 56088
print(get_current_time("America/New_York"))
```

这一步直接调用本地工具，不请求模型。时区字符串先转换成时区对象，now 获取相应的本地时刻，strftime 负责显示。%m 是月份，%M 是分钟，%Z 是时区缩写。

**单元格 4　组装 Agent**

```python
agent = CodeAgent(
    model=model,
    tools=[calculator, get_current_time],
    max_steps=6,
    verbosity_level=2
)
```

**单元格 5　发起一次组合任务**

```python
result = agent.run(
    "请调用 get_current_time 查询北京和纽约的时间，"
    "再调用 calculator 计算 123456 乘以 789，最后整理成表格。"
)
print(result)
```

复查三件事。乘积应为 **97,406,784**。时间要以当次工具执行为准。日志里要找实际运行的 `calculator(...)`，因为模型也可能直接写乘法表达式。看到 python_interpreter 只说明执行器运行了代码，不能单凭这个标签证明自定义乘法工具被调用过。

### 6.3 安装时同时出现超时、10054 和 WinError 32，先看哪个？

当时约 31.4 MB 的包下载到约 11 MB 后多次重试。Read timed out 表示读取超时，10054 表示连接被重置。最终 WinError 32 表示临时 wheel 文件被占用，截图不能确定占用者。末尾 pip 升级通知与本次失败没有直接关系。

1. 先结束重复安装，重启内核。用下面的命令确认当前解释器，尤其注意 D 盘同时存在 Python 和 Conda 的情况。
2. 网络不稳定时延长超时，必要时使用可信镜像。禁用缓存有助于重新下载，不能解除 Windows 文件锁。
3. 若仍被占用，关闭相关 Notebook 和启动终端，用刚确认的解释器运行 `python -m pip`。不必手动清空整个临时目录。

```python
import sys
print(sys.executable)
```

```python
%pip install "smolagents[gradio]" -i https://pypi.tuna.tsinghua.edu.cn/simple --default-timeout=120 --no-cache-dir
```

安装后验证版本和导入。重启内核会清空变量，记得重新创建 model 和 agent。

```python
import gradio
import smolagents
from smolagents import GradioUI
print(gradio.__version__, smolagents.__version__)
```

## 7. 如何让 GradioUI 占满页面，并把输入框放到底部？

### 7.1 我已经有 agent，还需要改模型代码吗？

直接把 agent 交给界面即可。以下基础版和 7.2 的调整版选一个启动。

```python
ui = GradioUI(agent, reset_agent_memory=False)
ui.launch(share=False, inbrowser=True, inline=False,
          server_name="127.0.0.1", server_port=7860)
```

| 参数 | 在这个实验中的含义 |
|---|---|
| reset_agent_memory=False | 保留连续交互的运行记忆。重启后不保证恢复，长对话可能增加模型输入量 |
| share=False | 不创建公网分享链接，避免他人使用自己的模型额度和工具 |
| server_name="127.0.0.1" | 只监听本机 |
| inbrowser=True、inline=False | 打开独立网页。在 Notebook 内嵌可改为 False、True |
| server_port | 指定端口；冲突时换一个或省略，让 Gradio 自动选择 |

测试记忆可以先说“我的名字叫小张”，下一轮再问“我刚才说我叫什么”。网页显示历史记录、模型下一轮能看到的上下文、重启后持久化保存，是三个不同问题。

### 7.2 为什么聊天框只有上半屏？哪个修改实际成功了？

截图中聊天区约 400px 高，输入框紧跟在它下面。第一次用 CSS 修改 .chatbot 和 .bubble-wrap，页面没有变化。没有检查当时的网页结构，无法断定是类名不匹配还是外层高度限制。

**本次实测有效的方案**　启动阶段临时修改 gr.Chatbot 的初始化参数，直接给组件设置动态高度。保留原来的 GradioUI、历史会话、Step 和执行日志。已有 agent 时，直接运行这个单元格。

```python
import gradio as gr
from smolagents import GradioUI
from unittest.mock import patch
from functools import wraps

original_init = gr.Chatbot.__init__

@wraps(original_init)
def custom_init(self, *args, **kwargs):
    kwargs["height"] = "calc(100dvh - 160px)"
    original_init(self, *args, **kwargs)

with patch.object(gr.Chatbot, "__init__", custom_init):
    ui = GradioUI(agent, reset_agent_memory=False)
    ui.launch(
        share=False,
        inbrowser=True,
        inline=False,
        server_port=7863
    )
```

打开 [本次调整后的本地页面](http://127.0.0.1:7863)，前提是上面的服务正在运行。旧端口 7860、7861 对应之前的界面，刷新旧页面不会切换到新程序。

### 7.3 这几行为什么有效？以后如何微调？

1. original_init 保存原始构造方法。@wraps 保留函数元信息，便于框架识别。
2. kwargs 是关键字参数字典。写入 height 后，原构造方法会收到新的高度。
3. 100dvh 是浏览器动态可视区的总高度。减去 160px 给标题、输入框和边距留空间。例如可视区高 900px，聊天区就是 740px。
4. patch.object 只在 with 作用域内替换类方法，期间创建的其他 Chatbot 也会受影响。退出后恢复原方法，不修改安装目录。已创建的组件保留初始化高度。

| 页面现象 | 调整方向 |
|---|---|
| 输入框下面仍有空白 | 试着从 160px 改成 140px，让聊天区增高 |
| 输入框超出屏幕 | 试着改成 180px，给其他组件多留空间 |
| 只想让消息区滚动 | 先检查标题、页脚及多行输入框实际占用的高度 |
| 更新依赖后无效 | 核对安装版本、组件签名和 UI 创建时机 |

这种方法通过增高聊天区把输入框推到接近底部，仍然在正常页面布局中。多行输入框变高时可能需要微调。若以后需要严格固定底栏、侧栏和文件区，可以改用 gr.Blocks 自行排版，但要自己接回工具日志和历史管理。

### 7.4 怎样找出我安装的版本究竟运行了什么？

```python
import inspect
import gradio as gr
import smolagents

print(gr.__version__, smolagents.__version__)
print(inspect.signature(gr.Chatbot.__init__))
print(inspect.getsource(smolagents.GradioUI.launch))
# 若 launch 只负责启动，再查看整个类
# print(inspect.getsource(smolagents.GradioUI))
```

在 Jupyter 中还可以输入 `tool??` 查看源码。排查第三方库时，先确认当前内核加载的文件和版本，再看具体方法；这样能分清教程模板、安装包和自己写的代码。

---

## 复习时去哪里查原文？

- [Hugging Face 多步 Agent 的执行循环](https://huggingface.co/docs/smolagents/conceptual_guides/react) · [CodeAgent 与 GradioUI](https://huggingface.co/docs/smolagents/reference/agents) · [工具定义](https://huggingface.co/docs/smolagents/reference/tools)
- [smolagents 模型适配](https://huggingface.co/docs/smolagents/reference/models) · [HF 模型与服务商查询](https://huggingface.co/docs/inference-providers/hub-api) · [HF 推理计费](https://huggingface.co/docs/inference-providers/pricing)
- [DeepSeek 首次调用](https://api-docs.deepseek.com/zh-cn/) · [对话参数](https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/) · [思考模式](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)
- [Gradio Chatbot 高度参数](https://gradio.app/docs/gradio/chatbot) · [Blocks 自定义布局](https://gradio.app/docs/gradio/blocks)
