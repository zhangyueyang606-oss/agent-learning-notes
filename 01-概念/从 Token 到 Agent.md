# 从 Token 到 Agent：一次模型补全实验和一个 Python 工具 

输入 `The Capital of France is`，屏幕上出现了 `Paris.`。第一次在 Python 里打印结果时，最显眼的却是一大段 HTML、几个看起来像标签的符号，以及一个 54.11 的总分。

这次我想把三个过程分清楚。模型怎样读到这句话，解码程序怎样选出这条续写，以及当任务需要执行 Python 函数时，谁来真正运行代码。

## 目录

1. [文本与 Token](#tokens)
2. [消息边界与停止条件](#eos)
3. [用 Python 调用解码可视化应用](#space)
4. [读懂 Paris 的生成路径](#paris)
5. [束搜索的全局筛选](#beam)
6. [用 Jinja 和 Tokenizer 组织对话](#template)
7. [Hugging Face 访问令牌](#auth)
8. [从 LLM 到 Agent](#agent)
9. [把函数封装成 Tool](#tool)
10. [拆解装饰器和类型对象](#inspect)
11. [用 MCP 连接不同应用](#mcp)

<a id="tokens"></a>

## 1. 文本与 Token

### 1.1 从字符串到模型输入

Tokenizer（分词器）按照自己的词表和切分规则，把字符串转换成一串整数 ID。模型用这些 ID 查嵌入矩阵，得到每个位置的向量。经过网络计算，模型为下一个位置的候选 Token 给出一组分数。

我把这几个容易混用的概念记在一起。

| 层次 | 例子 | 含义 |
| --- | --- | --- |
| 原始文本 | `is Paris.` | 人读到的字符串 |
| Token 片段 | `is`、` Paris`、`.` | 一种可能的切分，前导空格也可能属于片段 |
| Token ID | 词表中的整数索引 | 用来定位词表项，数值大小不表示语义远近 |
| Embedding | 一组浮点数 | 该词表项对应的初始向量表示 |
| Logits | 每个候选各有一个分数 | 经过 softmax 可得到下一步的概率分布 |

常见的子词算法有 BPE 和 WordPiece。SentencePiece 是分词工具，支持 BPE、Unigram 等算法。高频组合可能整体进入词表，低频词可以由多个片段组成。例如把 `unbelievable` 示意性地拆成 `un`、`believ`、`able`，即使词表没有完整的单词，也有机会用已有片段表示它。

英文单词可能占一个或多个 Token。中文的“人工智能”也可能按整词、两个词或更小单位切分。某些分词器还会把生僻字拆成多个字节片段。模型数单词里的字母、逐位处理数字或判断押韵时，要从这些片段恢复字符或读音信息，任务难度会受到切分方式影响。

### 1.2 换算时先写清单位

按 [DeepSeek 的文本用量估算](https://api-docs.deepseek.com/quick_start/token_usage/)，一个汉字约占 0.6 Token，一个英文字符约占 0.3 Token。只在这个估算口径下计算：

| 已知量 | 运算 | 估算结果 |
| --- | --- | --- |
| 1,000 个汉字 | 1,000 × 0.6 | 600 Token |
| 1,000 Token 的中文文本 | 1,000 ÷ 0.6 | 约 1,667 个汉字 |
| 1,000 个英文字符 | 1,000 × 0.3 | 300 Token |

我最容易算反的是第二行。已知的是“每字消耗量”，反推字数就要做除法。英文中常见的“约四个字符一个 Token”也只是经验值。代码、标点、混合语言和不同词表都会改变比例。

### 1.3 用同一个分词器实测

在终端运行 `python -m pip install transformers`。首次加载下面的公开分词器需要联网，这一步只加载分词器相关文件，无需下载完整模型权重。

```python
from transformers import AutoTokenizer

model_id = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)

for text in ["Paris", " Paris", "unbelievable", "人工智能", "The Capital of France is"]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    print(repr(text), len(ids), ids)
    print(tokenizer.convert_ids_to_tokens(ids))
    print(repr(tokenizer.decode(ids)))
```

先对比前两行输入。用 `repr` 可以看清空格，用 `convert_ids_to_tokens` 可以看词表内部表示，用 `decode` 可以看整串 ID 还原出的文本。这里关闭自动添加特殊标记，方便单独比较正文。

### 1.4 上下文窗口和费用

把 128K 理解为约 12.8 万个 Token 的容量量级。一次请求还可能包含系统指令、历史消息、工具说明、工具返回值和模板标记。若按 128,000 的共享预算举例，已有输入 120,000，最多还剩 8,000，实际还受单独的输出上限约束。超长请求可能被拒绝，也可能由应用截断、摘要或选择部分历史。

当输入和输出分别按每百万 Token 定价时，普通费用可估为 `(输入量 × 输入单价 + 输出量 × 输出单价) / 1_000_000`。有缓存等分档时需要拆开计算。实际用量看 API 返回的 `usage`，本地只数用户输入通常会漏算其他内容。

<a id="eos"></a>

## 2. 消息边界与停止条件

句号本身也是正文。写完一句话还可以继续写第二句，所以生成程序需要明确的停止条件。

| 标记 | 用途 |
| --- | --- |
| BOS | 标记序列开始 |
| EOS | 标记序列结束，可被生成程序配置为停止 ID |
| PAD | 批处理时补齐不同长度，通常配合 attention mask |
| 角色标记 | 区分 system、user、assistant 等消息来源 |
| EOT | 标记一轮发言结束，下一轮仍可继续 |

不同模板里能见到以下写法。这里记录用途，移植代码时应查看具体检查点的配置。

- OpenAI 的部分编码使用 `<|endoftext|>` 表示文本边界。仅凭这个名称无法断定 GPT-4 聊天接口如何结束每条消息。
- Llama 3 对话模板中的 `<|eot_id|>` 标记轮次结束。
- DeepSeek-R1 的部分配置使用 `<｜end▁of▁sentence｜>`。全角竖线和特殊下划线很容易抄错。
- SmolLM2 Instruct 示例中，`<|im_start|>` 和 `<|im_end|>` 包围消息。
- Gemma 对话模板可见 `<end_of_turn>`。

一个标记能否让生成停止，取决于它被编码成什么 ID，以及推理程序如何设置停止条件。还可能因达到输出长度、匹配停止字符串或收到取消信号而结束。排查截断时可以先打印 `tokenizer.eos_token`、`tokenizer.eos_token_id` 和 `tokenizer.chat_template`，再对照生成配置及接口返回的结束原因。

<a id="space"></a>

## 3. 用 Python 调用解码可视化应用

### 3.1 读懂 Use via API

实验使用 [agents-course/decoding_visualizer](https://huggingface.co/spaces/agents-course/decoding_visualizer)。Space 托管应用，Gradio 提供界面和调用接口，电脑上的 Python 客户端负责发送输入、接收结果。这个例子在远端执行解码。

页面上的英文说明可以按操作顺序读。选择客户端语言，安装依赖，找到目标功能对应的端点，复制示例，把占位输入换成自己的数据。私有应用可能还需要访问令牌。若页面提供 API Recorder，也可以录制一次操作生成调用代码。

| 页面术语 | 这次对应的内容 |
| --- | --- |
| Space ID | `agents-course/decoding_visualizer`，定位应用 |
| API endpoint | `/get_beam_search_html`，定位功能 |
| Sentence to decode from | 网页上的起始文本框 |
| Accepts 1 parameter | 一个字符串参数 `input_text`，示例默认值为 `The Capital of France is` |
| Returns tuple of 2 elements | 两个字符串按顺序返回，对应页面中的 `value_3` 和 `value_4` 两个 Markdown 组件 |

### 3.2 Python、pip 和第三方包

Python 解释器运行程序，标准库随 Python 提供。pip 是包管理工具，默认可从 PyPI 等包索引获取第三方包。`gradio_client` 属于第三方包，已有 Python 仍需确认当前环境能导入它。

| 终端命令 | 操作 |
| --- | --- |
| `python -m pip --version` | 查看 pip 版本和所在路径 |
| `python -m pip install gradio_client` | 安装客户端 |
| `python -m pip show gradio_client` | 看版本、安装位置及依赖 |
| `python -m pip list` | 列出当前环境的包 |
| `python -m pip freeze` | 以依赖清单格式列出已安装版本 |
| `python -m pip check` | 检查依赖冲突 |
| `python -m pip uninstall gradio_client` | 卸载客户端，正常运行示例无需执行 |

`pip` 后面的子命令决定执行什么操作。用 `python -m pip` 能明确让当前解释器运行 pip。Windows 上也可以配对使用 `py -m pip install gradio_client` 和 `py test.py`。

### 3.3 保存并运行 test.py

```python
from gradio_client import Client

client = Client("agents-course/decoding_visualizer")
# 应用更新后，可先取消下一行的注释查看当前参数和返回值
# client.view_api()
result = client.predict(
    input_text="The Capital of France is",
    api_name="/get_beam_search_html",
)
html_tree, summary = result
print(summary)
print(html_tree[:300])
```

1. `Client(...)` 连接指定应用并读取接口信息。
2. `predict` 按端点名发起请求，等待远端返回。首次启动或排队可能需要时间。
3. `html_tree, summary = result` 按位置解包。它等价于分别取 `result[0]` 和 `result[1]`。
4. 先读摘要，再看 HTML 开头。直接 `print(result)` 会把整棵树的标记也打印出来，终端不会替浏览器排版。

在 Windows 的 PowerShell 或 CMD 中，进入脚本所在目录，依次运行：

```powershell
python -m pip install gradio_client
python -c "import sys, gradio_client; print(sys.executable, gradio_client.__version__)"
python test.py
```

如果 VS Code 的运行按钮使用 D 盘的 Python，PowerShell 可以显式指定同一个解释器。下面的路径按本机实际位置调整。开头的 `&` 让 PowerShell 执行引号内的程序。

```powershell
& 'D:\python\python.exe' -m pip install gradio_client
& 'D:\python\python.exe' '.\test.py'
```

- **VS Code** 用“Python: Select Interpreter”确认解释器，保存为 `.py`，再运行文件。
- **Jupyter Notebook** 在一个单元格执行 `%pip install gradio_client`，下一个单元格运行 Python 代码。重启后找不到包，先用 `import sys; print(sys.executable)` 对比内核环境。
- **IDLE** 通过 File → New File 新建脚本，保存后按 F5。
- **macOS** 可在终端选择对应的 `python3`，安装和运行都用同一个解释器。

### 3.4 Decode 和 API Recorder

**Decode** 触发一次解码。**API Recorder** 把界面操作转换成客户端调用示例。只开启录制还没有提交输入，通常需要回到应用里实际操作一次。

打开 Use via API → 启动 API Recorder → 回到输入框填入示例 → 点击 Decode → 查看生成的 Python 或 JavaScript 代码。核对应用名、端点、参数和返回值，就能理解手写代码和界面操作的对应关系。

如果点了按钮没反应，先用默认句子复现，向下查看结果区，再检查启动、排队或错误提示。刷新后仍无结果，可以用 `client.view_api()` 核对端点。若网页和脚本同时失败，保留具体报错，优先检查服务状态、网络与访问权限。仅凭输入较短无法判断失败原因。

<a id="paris"></a>

## 4. 读懂 Paris 的生成路径

### 4.1 从返回值中找出真正新增的内容

这次实验的第一项是用 HTML 表示的候选树，第二项是 Markdown 说明和最终序列。下面摘录当次结果的数值，省略样式和布局代码。高亮路径可以理解为从最终结果往回追溯时经过的节点。

| 已有前缀末尾 | 下一项 | 本步分数 | 累计分数 |
| --- | --- | ---: | ---: |
| is | **Paris** | 19.9081 | 19.9081 |
| is | the | 16.6388 | 16.6388 |
| is | ... | 16.1794 | 16.1794 |
| is | known | 15.8383 | 15.8383 |
| is Paris | **.** | 18.1025 | 38.0106 |
| is Paris | , | 16.5056 | 36.4136 |
| is Paris | `<\|im_end\|>` | 15.0417 | 34.9498 |
| is Paris | and | 14.2381 | 34.1461 |
| is Paris. | **结束标记** | 16.1019 | 54.1125 |

沿着保留的路径加一遍就能复核页面上的总分。

- 选出 `Paris` 后得到 19.9081。
- 继续生成句号，19.9081 + 18.1025 = 38.0106。
- 生成 `<|im_end|>`，38.0106 + 16.1019 = 54.1125，页面显示为 54.11。

完整文本是 **The Capital of France is Paris.** 输入已经包含 `The Capital of France is`，新增可读内容只有 ` Paris.`。结束标记属于控制信息。

### 4.2 同一个输出里为什么还有 system

摘要还包含 `<|im_start|>system`、`You are a helpful chatbot.` 和 `<|im_end|>`。它们暴露了应用拼接提示词时使用的结构。对照输入、输出和特殊标记，可以避免把系统设定也算进模型新生成的正文。

说明文字提到了 `<|endoftext|>`，这次树上实际出现的是 `<|im_end|>`。记录实验时保留这个差异。两个字符串可能对应不同 ID，不能直接互换。

**54.11 是这个页面展示的累计分。** 它大于 1，不能当成概率，也不能读成 54.11% 的置信度。表格能验证加法关系，无法单凭这些数值确定底层评分函数，或从四行候选反推实际束宽。

<a id="beam"></a>

## 5. 束搜索的全局筛选

### 5.1 一条束包含完整前缀

模型根据当前前缀给出下一个 Token 的分布，解码策略决定保留哪些候选。贪心解码每次选当前最高分，采样按分布随机选取，束搜索（Beam Search）同时跟踪若干条较优的路径。

设输入为 $A$，束宽 $K=4$。第一步留下 $Aa_1, Aa_2, Aa_3, Aa_4$。第二步容易误以为每个 $a_i$ 只能接同编号的 $b_i$。实际上，**每个前缀都有自己的一整份下一步分布，所有扩展放在一起竞争四个名额**。

### 5.2 手算一次分叉和淘汰

下面是单独构造的概率例子，与上一节页面分数分开计算。假设第二步只有三个可能的 Token，每行的三个条件概率之和为 1。表格内直接写出路径联合概率。

| 第一步前缀及概率 | 接 $b_1$ | 接 $b_2$ | 接 $b_3$ |
| --- | ---: | ---: | ---: |
| $Aa_1$，0.40 | **0.40 × 0.50 = 0.20** | **0.40 × 0.40 = 0.16** | 0.40 × 0.10 = 0.04 |
| $Aa_2$，0.30 | **0.30 × 0.60 = 0.18** | 0.30 × 0.20 = 0.06 | 0.30 × 0.20 = 0.06 |
| $Aa_3$，0.20 | 0.20 × 0.15 = 0.03 | 0.20 × 0.15 = 0.03 | **0.20 × 0.70 = 0.14** |
| $Aa_4$，0.10 | 0.10 × 0.50 = 0.05 | 0.10 × 0.30 = 0.03 | 0.10 × 0.20 = 0.02 |

把 12 个数从大到小排序，前四名依次是 $Aa_1b_1$、$Aa_2b_1$、$Aa_1b_2$、$Aa_3b_3$。第一条束占了两个名额，第四条束全部淘汰。两个不同前缀也都能接上同一个 $b_1$。

值得再看一眼 $Aa_3b_3$。它的局部概率 0.70 是全表最高的，但前缀概率只有 0.20，所以累计下来排第四。**局部最优和整条路径最优是两件事。**

### 5.3 标准评分与停止

给定提示 $x$，续写 $y_1,\ldots,y_t$ 的条件概率由逐步条件概率相乘得到。为了避免很多小数连乘导致数值下溢，常用对数概率相加。

```math
S_t = \sum_{i=1}^{t}\log P(y_i \mid x,y_{\lt i})
= S_{t-1}+\log P(y_t \mid x,y_{\lt t})
```

若模型给出的原始分数是 $z_j$，则 $\log p_j=z_j-\log\sum_k e^{z_k}$。同一个前缀下，归一化项相同。跨前缀比较时，这一项可能不同，所以直接累加原始 logits 和累加对数概率可能得到不同排序。

- 在关闭采样的常见设置里，`num_beams=1` 对应贪心生成。若启用采样，单束也可以随机采样。
- 词表大小为 $V$ 时，一轮最多考虑约 $K V$ 个扩展分数。实现通常会批量计算并筛选，保留更多束通常要占用更多计算和缓存。
- 遇到结束标记的序列可以进入已完成集合。活跃候选和最终返回条数是不同概念，束宽为 4 也可以只返回一条。
- 长度不同的序列比较时，累加非正的对数概率容易偏向短序列，可按任务使用长度惩罚或归一化。达到停止条件或长度上限后，再选最终结果。
- 一旦前缀被剪掉，后面再好的续写也无法挽回。加大束宽能扩大搜索范围，仍然无法保证全局最优或事实正确。

<a id="template"></a>

## 6. 用 Jinja 和 Tokenizer 组织对话

### 6.1 messages 和渲染结果

应用便于管理的是消息列表，模型接收的是按训练时约定排列的 Token 序列。聊天模板负责把两者衔接起来。先用一个只有用户消息的列表观察转换过程。

```python
messages = [{"role": "user", "content": "The Capital of France is"}]
```

下面的 Jinja 示例简化了 SmolLM 风格模板，展示默认系统消息、角色和生成起点。真实空格与换行以分词器自带模板为准。

```jinja
{% for message in messages %}
{% if loop.first and message['role'] != 'system' %}
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
{% endif %}
<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}
{% if add_generation_prompt %}
<|im_start|>assistant
{% endif %}
```

| 语法 | 读法 |
| --- | --- |
| `{% ... %}` | 执行循环、判断等控制逻辑 |
| `{{ ... }}` | 把表达式的值写进结果 |
| `{# ... #}` | 模板注释，不写入结果 |
| `loop.first` | 当前处于第一次循环 |
| `message['role']` | 取当前消息的角色 |
| `message['content']` | 取消息正文 |
| `endif`、`endfor` | 结束相应的判断或循环 |

第一次循环检查开头有没有 system。如果已经给出系统消息，就沿用原文。如果第一条是 user，这个示例会先补默认设定。最后的 assistant 开头留给模型续写。忽略模板控制行产生的空行，结构如下。

```text
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
The Capital of France is<|im_end|>
<|im_start|>assistant
```

这里和前面的补全实验有一个重要差别。直接续写时，模型接在 `is` 后面写。聊天模式已经结束了用户消息，模型从 assistant 位置开始回答，可能直接输出 `Paris.`，也可能给出完整解释。

### 6.2 用 apply_chat_template 检查实际输入

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-1.7B-Instruct")
messages = [{"role": "user", "content": "The Capital of France is"}]

rendered_prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
print(repr(rendered_prompt))

ids = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True, return_dict=False
)
print(len(ids))
print(ids == tokenizer.encode(rendered_prompt, add_special_tokens=False))
```

`AutoTokenizer.from_pretrained` 加载与模型匹配的分词器配置。`tokenize=False` 便于直接检查文本，`tokenize=True` 进一步编码。`add_generation_prompt=True` 请求模板加上生成起点，具体效果由模板决定。最后一行验证先渲染再编码时有没有重复添加特殊标记。

在模板可视化页面中，Conversation 对应消息列表，Formatted Conversation 对应渲染结果。可以依次加入 system、user、assistant、第二条 user，再观察头尾的变化。用同样的消息切换模型，最容易看出各家模板的差别。

### 6.3 手写一个函数也能完成简单模板

```python
def agent(message):
    return (
        "<|im_start|>user\n" + message + "<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
```

这个函数能处理固定格式的单轮输入，调用后得到一个字符串。它没有加载模型，也没有发起推理。多轮历史、默认 system、工具结果和不同模型都可以继续用 Python 实现。Jinja 的价值在于把格式规则放在模型配置里，调用方可以复用同一套接口。训练数据预处理和推理都可能用到模板，模板本身没有需要学习的权重。

<a id="auth"></a>

## 7. Hugging Face 访问令牌

分词器的 Token 是文本单位，Hugging Face Access Token 是账号凭证。前者可以打印出来研究，后者需要保密。

| 权限 | 合适的场景 |
| --- | --- |
| Read | 读取账号本来就能访问的仓库 |
| Write | 需要向有写权限的仓库提交内容 |
| Fine-grained | 只给特定资源和操作授权，方便限制影响范围 |

公开资源通常可以先不填令牌。访问受限模型时，可能还需要用同一账号在模型页面接受许可或申请访问，令牌不会自动增加账号权限。私有 Space 的鉴权参数以该应用生成的客户端代码为准。

本地可把凭证放进环境变量 `HF_TOKEN`。例如在上面的分词器示例中，可以给 `from_pretrained` 加上 `token=os.environ["HF_TOKEN"]`，并先导入 `os`。不要在公开仓库、截图、Notebook 输出或不可信的第三方演示页暴露令牌。若已提交到公开仓库，应先撤销并重新生成，再处理历史记录。

<a id="agent"></a>

## 8. 从 LLM 到 Agent

LLM 可以根据输入写出一段查询天气的 Python 代码。要知道某地此刻的气温，还需要程序访问数据源、核对城市和时间，再把结果交回来。这个差别解释了为什么模型能理解代码，仍然需要工具。

| 环节 | 负责的事情 |
| --- | --- |
| LLM | 根据目标和上下文，生成回答或提出工具调用 |
| 工具描述 | 告诉模型有哪些能力、什么时候用、要传什么参数 |
| 执行程序 | 找到已注册的函数，检查权限与参数，执行并捕获异常 |
| Agent 循环 | 保存状态，把观察结果交回模型，决定继续、结束或报告失败 |

以查询天气为例，模型收到 `get_weather(city, date)` 的说明后，可以提出查询指定城市当天的天气。执行程序访问天气服务，返回观测时间、单位和气温。模型根据结果组织回答。如果接口超时，程序应保留错误状态，避免把一次失败当作有效观测。

**能阅读、能访问、能执行是三个独立条件。** 将源码贴到上下文里，模型可以解释它。仅在本地定义函数，远端模型无法自动发现它。即使模型准确生成了函数名和参数，仍需要应用把这条请求转换成一次实际调用。

<a id="tool"></a>

## 9. 把函数封装成 Tool

### 9.1 先想清楚为什么要封装

只有一个乘法函数时，直接在系统提示词里写“calculator 接受整数 a 和 b，返回乘积”完全可行。真正增加维护成本的是改动。例如把参数 `b` 改成 `quantity` 后，如果提示词仍然写着 `b`，模型就可能发出旧参数，程序随后报错。

我把工具拆成两部分来记。**给模型看的部分**有名字、用途、参数和返回说明。**留在 Python 里的部分**有真正的函数对象和调用逻辑。Tool 把这两部分关联起来，装饰器再从函数定义里自动提取重复信息。

### 9.2 一个可以独立运行的最小示例

下面的代码仅使用 Python 标准库，适用于 Python 3.10 及以上。保存为 `tool_demo.py`，运行 `python tool_demo.py`。这里用固定字典模拟模型发出的调用，便于单独验证执行过程。

```python
import inspect
from dataclasses import dataclass
from typing import Callable


def type_name(annotation):
    if annotation is inspect.Signature.empty:
        return "Any"
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation)


@dataclass
class Tool:
    name: str
    description: str
    func: Callable
    arguments: list[tuple[str, str]]
    outputs: str

    def to_string(self):
        params = ", ".join(f"{n}: {t}" for n, t in self.arguments)
        return f"{self.name}({params}) -> {self.outputs} | {self.description}"

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)


def tool(func):
    signature = inspect.signature(func)
    arguments = [
        (name, type_name(param.annotation))
        for name, param in signature.parameters.items()
    ]
    return Tool(
        name=func.__name__,
        description=inspect.getdoc(func) or "",
        func=func,
        arguments=arguments,
        outputs=type_name(signature.return_annotation),
    )


@tool
def calculator(a: int, b: int) -> int:
    """计算两个整数的乘积。"""
    return a * b


registry = {calculator.name: calculator}
print(calculator.to_string())
print(calculator(6, 7))
print(calculator(a=6, b=7))

request = {"name": "calculator", "arguments": {"a": 6, "b": 7}}
selected = registry[request["name"]]
params = request["arguments"]
inspect.signature(selected.func).bind(**params)
if any(type(value) is not int for value in params.values()):
    raise TypeError("本例只接受整数")
observation = selected(**params)
print(observation)
```

运行输出如下。

```text
calculator(a: int, b: int) -> int | 计算两个整数的乘积。
42
42
42
```

第一次打印的内容适合加入工具说明。接下来三次分别使用位置参数、关键字参数、工具注册表，最终都执行同一个乘法函数。把 `observation` 和调用记录交回模型，才能继续下一轮推理。

这个示例有意只处理整数乘法。`bind` 能发现参数名错误、缺少必填项等问题，类型检查则由后面的代码完成。实际系统还要按每个工具的约束处理默认值、复杂参数、权限、超时和错误。只分发到已注册的工具，避免直接执行模型输出的任意代码。

<a id="inspect"></a>

## 10. 拆解装饰器和类型对象

### 10.1 装饰发生在定义阶段

把 `@tool` 去掉，在原始函数定义之后写 `calculator = tool(calculator)`，就能理解装饰器的工作顺序。两种写法选一种即可。

1. Python 创建原始函数对象，此时乘法函数体还没有执行。
2. 小写的 `tool` 接收这个对象，读取函数签名、文档和名称。
3. 大写的 `Tool` 是之前定义的类。`return Tool(...)` 创建并返回实例。函数执行到这里时，Python 可以在模块全局作用域找到这个类，因此无需在函数内部重新定义。也可以从其他模块导入。
4. 名字 `calculator` 现在指向 Tool 实例。原来的函数保存在 `calculator.func` 中。
5. 调用 `calculator.to_string()` 才得到说明字符串。调用 `calculator(6, 7)` 则进入实例的 `__call__`，把参数转给原函数。

最值得区分的是 `func`、`func(...)` 和 `Tool(...)`。第一个是已有函数对象，第二个执行函数，第三个在本例中创建包装对象。

### 10.2 Callable、callable 和可调用对象

`Callable[[int, int], int]` 是类型注解，表示预期传入一个接收两个整数并返回整数的可调用对象。小写的 `callable(obj)` 是运行时检查，判断对象是否支持调用语法。它不能保证任意参数都能成功调用。

```python
print(callable(len))       # True，内置函数
print(callable(int))       # True，类也能被调用
print(callable(42))        # False，普通整数实例
print(callable("hello"))   # False
```

在上面的工具示例里，原始函数和 Tool 实例都可以调用。后者之所以能写成 `calculator(...)`，是因为类实现了 `__call__`。

### 10.3 星号在接收和调用时方向相反

```python
def trace(*args, **kwargs):
    print(args)
    print(kwargs)

trace(6, 7, unit="件", verbose=True)
# (6, 7)
# {'unit': '件', 'verbose': True}

values = (6, 7)
options = {"unit": "件", "verbose": True}
trace(*values, **options)  # 与上一次等价
```

定义函数时，`*args` 把多余的位置参数收进元组，`**kwargs` 把关键字参数收进字典。调用时，单星号展开可迭代对象，双星号展开键为字符串的映射。`args` 和 `kwargs` 是命名惯例，真正决定行为的是星号。

这就解释了 `return self.func(*args, **kwargs)`。包装层先收集参数，转交时再展开，因此多个工具可以共用一段转发代码。原函数的签名仍然有效，重复传参或缺少参数仍会报错。

### 10.4 inspect 到底读取了什么

对未装饰的 `def calculator(a: int, b: int) -> int`，或已装饰后的 `calculator.func`，可以逐项检查：

```python
# 接在第 9 节完整示例后运行
sig = inspect.signature(calculator.func)
for name, param in sig.parameters.items():
    print(name, param.annotation, param.default is inspect.Parameter.empty)
print(sig.return_annotation)
print(calculator.arguments)
```

| 表达式 | 示例值 | 含义 |
| --- | --- | --- |
| `name` | `'a'` | 形参名 |
| `param` | `a: int` | 一个 Parameter 对象，含名称、种类、注解和默认值 |
| `param.annotation` | `<class 'int'>` | 这里读到内置整数类 |
| `param.annotation.__name__` | `'int'` | 类名字符串 |
| `sig.return_annotation` | `<class 'int'>` | 声明的返回类型 |
| `calculator.arguments` | `[('a', 'int'), ('b', 'int')]` | 整理后的参数说明 |

提取信息时没有传入 6 和 7，所以不可能得到乘积。返回注解描述预期类型，真正的返回值要等调用之后才出现。

### 10.5 int 同时是类型和对象

```python
print(type(42) is int)       # True
print(type(int) is type)     # True
print(int.__name__)          # int
print(type(int.__name__))    # <class 'str'>
print(int("42") + 1)         # 43
```

`42` 是整数实例，`int` 是创建这类实例的类，类本身也是 Python 对象。`int.__name__` 取出类的名称字符串。变量名可以换，例如 `T = int` 后，`T.__name__` 仍然是 `'int'`。

原来较难读懂的条件表达式，可以展开来看。

```python
def annotation_name(param):
    ann = param.annotation
    if ann is inspect.Parameter.empty:
        return "Any"
    if hasattr(ann, "__name__"):
        return ann.__name__
    return str(ann)
```

对应的核心一行是 `ann.__name__ if hasattr(ann, "__name__") else str(ann)`。先判断属性是否存在，存在时取名称，否则转为文本。缺失注解需要单独处理，`empty` 和显式写出的 `None` 含义不同。

再进一步，`list[int]` 这类复合注解即使能取到名称，也可能只剩 `list`，丢了元素类型。因此第 9 节的版本只对普通类直接取名，其他情况尽量保留字符串表示。生产环境若要自动生成严格的参数约束，还需处理联合类型、默认值和嵌套结构。

<a id="mcp"></a>

## 11. 用 MCP 连接不同应用

### 11.1 从一个工具类到共享协议

上面的 Python 程序内部约定每个工具有 `name`、`arguments` 和 `func`。换一个应用，它可能用完全不同的类，甚至用另一种编程语言。双方需要共享的是工具如何被发现、参数如何描述、请求怎样发出、结果如何返回。MCP（Model Context Protocol，模型上下文协议）给这些交互定义了公共格式。

可以类比编辑器使用的语言服务器协议 LSP。编辑器和语言服务按公共约定交换补全或跳转请求。MCP 也让应用与工具服务可以分别实现，再通过协议连接。

| 组件 | 责任 | 乘法例子 |
| --- | --- | --- |
| Host | 运行 AI 应用，组织模型交互、权限和用户确认 | 决定是否允许使用计算服务 |
| Client | 与一个 Server 建立协议连接并发送请求 | 获取工具列表，发送调用参数 |
| Server | 暴露能力并返回结果 | 提供 calculator，计算 6 × 7 |
| LLM | 根据应用提供的工具说明选择动作 | 提出使用 calculator 和参数 6、7 |

### 11.2 一个工具如何被发现和调用

双方初始化并协商版本与能力后，客户端可以通过 `tools/list` 获取工具清单。下面是工具定义的简化片段。JSON Schema 让参数名、类型和必填项都可被程序读取。

```json
{
  "name": "calculator",
  "description": "计算两个整数的乘积",
  "inputSchema": {
    "type": "object",
    "properties": {
      "a": {"type": "integer"},
      "b": {"type": "integer"}
    },
    "required": ["a", "b"],
    "additionalProperties": false
  }
}
```

模型提出调用，应用检查请求后，客户端可以发送这样的 JSON-RPC 消息。

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "calculator",
    "arguments": {"a": 6, "b": 7}
  }
}
```

服务端执行计算，可用文本内容块返回结果。

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "content": [{"type": "text", "text": "42"}]
  }
}
```

对照本地示例，`params` 仍包含工具名和参数。变化在于调用跨越了应用边界，客户端用请求 ID 对应结果，服务端保留实际的函数实现。MCP 还可提供 Resources（可读取的上下文资源）和 Prompts（可复用的提示模板），具体支持范围取决于双方能力。

### 11.3 谁制定和维护协议

Anthropic 于 2024 年 11 月公开推出 MCP，早期创建者包括 David Soria Parra 和 Justin Spahr-Summers。2025 年 12 月 9 日，Anthropic 宣布将 MCP 捐赠给 Linux 基金会旗下的 Agentic AI Foundation（AAIF）。

开放协议靠公开规范、版本协商、维护者和社区提案协调演进。接入现有服务可以减少重复适配，切换模型时仍要处理模型自己的工具调用格式、上下文预算和权限策略。统一消息格式也不会自动保证数据安全，应用仍需限制可访问的资源、核验服务来源，并对有实际影响的操作设置确认。

## 复习时用两条路径自检

**文本路径**：消息列表 → 模板渲染 → Token ID → 模型计算候选分数 → 解码器筛选 → 遇到停止条件 → 还原可读文本。

**工具路径**：函数定义 → 提取签名与说明 → 注册或通过 MCP 暴露 → 模型提出调用 → 应用检查并执行 → 返回观察结果 → 模型继续回答。

回到开头的两个例子。生成 `Paris.` 时，关键在于每一步如何给候选排序。得到 `42` 时，最有用的检查是找到真正执行乘法的那一行。模型可以自己预测出“42”，只有调用记录和返回结果才能说明这一次确实运行了工具。

## 参考与复现入口

- [DeepSeek · Token 用量估算](https://api-docs.deepseek.com/quick_start/token_usage/)
- [Hugging Face · 解码可视化实验](https://huggingface.co/spaces/agents-course/decoding_visualizer) · [SmolLM2 分词器配置](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/blob/main/tokenizer_config.json)
- [Transformers · 生成策略](https://huggingface.co/docs/transformers/en/generation_strategies) · [聊天模板](https://huggingface.co/docs/transformers/en/chat_templating)
- [Gradio · Python 客户端](https://www.gradio.app/guides/getting-started-with-the-python-client) · [Hugging Face · 用户访问令牌](https://huggingface.co/docs/hub/security-tokens)
- [Python · inspect](https://docs.python.org/zh-cn/3/library/inspect.html) · [pip 命令](https://pip.pypa.io/en/stable/cli/) · [Jinja 模板语法](https://jinja.palletsprojects.com/en/stable/templates/)
- [MCP 规范](https://modelcontextprotocol.io/specification/latest) · [Anthropic 发布公告](https://www.anthropic.com/news/model-context-protocol) · [AAIF 捐赠公告](https://www.anthropic.com/news/donating-the-model-context-protocol-and-establishing-of-the-agentic-ai-foundation)
