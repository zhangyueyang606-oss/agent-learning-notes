我已经看完了你发的中文版，也找到了对应的英文原版，同时对照了 LangGraph 的官方开发文档。

这一节其实非常重要，因为它涉及 Agent 开发中的一个核心问题：**如何控制一个 Agent 的执行流程，以及如何管理 Agent 在执行过程中产生的信息。**

结合你之前学习过的 Transformer、ReAct、CodeAgent、ToolExecutor 和 DeepSeek API，我会从底层设计思想开始讲，然后逐行分析这篇教程的代码，最后再结合你之前做的商标侵权初筛项目，帮助你理解 LangGraph 在实际项目中的用途。

---

# 一、官方学习资料

| 资料 | 链接 |
|---|---|
| Hugging Face 中文版 | [LangGraph 的核心构建模块](https://huggingface.co/learn/agents-course/zh-CN/unit2/langgraph/building_blocks) |
| Hugging Face 英文版 | [Building Blocks of LangGraph](https://huggingface.co/learn/agents-course/en/unit2/langgraph/building_blocks) |
| LangGraph 官方文档 | [LangGraph Overview](https://docs.langchain.com/oss/python/langgraph/overview) |
| LangGraph 核心原理 | [Graph API Overview](https://docs.langchain.com/oss/python/langgraph/graph-api) |
| LangGraph GitHub | [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) |

中英文版本的核心内容和示例代码基本一致，主要介绍了四个概念。

| 英文 | 中文 | 作用 |
|---|---|---|
| State | 状态 | 管理数据 |
| Nodes | 节点 | 执行任务 |
| Edges | 边 | 控制执行路径 |
| StateGraph | 状态图 | 组织整个工作流 |

不过，这篇教程主要教你怎么使用这些组件，对于为什么这样设计、内部如何运行，以及它和之前学习的 Agent 有什么关系，介绍得比较少。

下面我们逐步展开。

# 二、LangGraph 到底是什么？

## 2.1 官方定义

LangGraph 是一个用于构建、管理和运行长期运行的、有状态的 Agent 的底层编排框架。

它提供了持久化执行、流式输出、人工干预、记忆管理等能力。

这里有三个关键词需要理解。

| 关键词 | 含义 |
|---|---|
| Stateful（有状态） | 能够记录任务执行过程中产生的数据 |
| Orchestration（编排） | 管理各个任务之间的执行顺序和依赖关系 |
| Long-running（长期运行） | 支持复杂、耗时、可暂停和恢复的任务 |

用一句通俗的话来解释：

**LangGraph 可以让你通过绘制流程图的方式编写 Agent，并让程序按照这张流程图自动运行。**

这里的流程图是由代码定义的，也可以将其可视化。

例如，你希望构建一个能够联网搜索的 Agent。

```mermaid
flowchart TD
    A([START]) --> B[接收用户问题]
    B --> C[大模型分析问题]
    C --> D{是否需要搜索}
    D -->|需要| E[调用搜索工具]
    E --> F[获取搜索结果]
    F --> C
    D -->|不需要| G[生成最终答案]
    G --> H([END])
```

在 LangGraph 中，这张图可以直接对应一段可执行的 Python 程序。

其中：

- 大模型分析问题，是一个节点。
- 调用搜索工具，是一个节点。
- 获取搜索结果，是一个节点。
- 判断是否需要搜索，是一种条件路由。
- 各个步骤产生的信息，保存在 State 中。
- 箭头表示程序的执行路径。

这就是 LangGraph 最基本的设计思想。

## 2.2 为什么叫 LangGraph？

可以将这个名字拆成两部分理解。

- Lang 可以理解为 Language，即语言模型相关应用。
- Graph 指图论中的图。

你是计算数学背景，可以直接从图论的角度理解它。

一个有向图可以表示为：

$$
G=(V,E)
$$

其中：

- $V$ 表示节点集合。
- $E$ 表示有向边集合。

假设有三个节点：

$$
V=\{A,B,C\}
$$

以及三条边：

$$
E=\{(A,B),(B,C),(C,A)\}
$$

那么就可以得到一个循环结构。

```mermaid
flowchart LR
    A[节点 A] --> B[节点 B]
    B --> C[节点 C]
    C --> A
```

LangGraph 在这个基础上引入了状态 $S$。

每一个节点都可以理解为一个处理状态的函数：

$$
f_i:S\rightarrow \Delta S
$$

其中 $\Delta S$ 表示该节点产生的状态更新。

节点执行完成后，通过某种合并规则得到新的状态：

$$
S_{t+1}=R(S_t,f_i(S_t))
$$

这里的 $R$ 表示状态合并规则，即后面会介绍的 Reducer。

对于单节点顺序执行的情况，我们还可以使用一个路由函数决定下一步：

$$
v_{t+1}=g(S_{t+1})
$$

因此，你可以将 LangGraph 的执行过程理解成两个不断重复的操作。

1. 执行当前节点，更新状态。
2. 根据执行规则和状态，决定下一个节点。

直到任务结束。

这是一种非常接近状态机的设计思想。

# 三、为什么需要 LangGraph？

在学习具体代码之前，我们先回顾一下你之前学过的 Agent。

## 3.1 传统的 ReAct Agent

你之前学习的 ReAct Agent，大概有这样的代码结构。

```python
class ReActAgent:
    def run(self, question):
        history = []
        for step in range(10):
            response = self.llm.think(question, history)
            thought, action = self._parse_output(response)
            if action.startswith("Finish"):
                return action
            tool_name, tool_input = self._parse_action(action)
            tool = self.tool_executor.getTool(tool_name)
            observation = tool(tool_input)
            history.append(observation)
```

这里省略了部分细节，主要看执行逻辑。

```mermaid
flowchart TD
    A([开始]) --> B[LLM 思考]
    B --> C[解析 Action]
    C --> D{是否 Finish}
    D -->|是| E[返回答案]
    D -->|否| F[获取工具]
    F --> G[执行工具]
    G --> H[记录 Observation]
    H --> B
    E --> I([结束])
```

你当时实际上已经在做工作流编排了。

只不过所有的执行逻辑都写在 `run()` 函数里面。

例如：

- 使用 `for` 控制循环。
- 使用 `if` 控制分支。
- 使用 `history` 保存历史信息。
- 使用 `ToolExecutor` 管理工具。
- 使用 `return` 结束任务。

对于简单 Agent，这样写完全没有问题。

但是，假设现在增加一些需求。

- 工具调用失败后自动重试。
- 搜索结果不足时重新搜索。
- 同时调用多个工具。
- 重要操作需要人工审批。
- 程序中断后继续执行。
- 不同任务交给不同 Agent。
- 保存每一次执行的中间结果。
- 查看 Agent 具体执行到了哪一步。

这时候，原来的 `run()` 函数就会越来越复杂。

LangGraph 可以将这些逻辑拆分成相互独立的模块。

## 3.2 使用 LangGraph 以后

原来的代码与 LangGraph 有这样的对应关系。

| 传统 Agent 写法 | LangGraph 写法 |
|---|---|
| `history` | State 中的 messages |
| `self.llm.think()` | LLM 节点 |
| `tool_executor` | 工具节点中的工具管理器 |
| `if ... else ...` | 条件边 |
| `for`、`while` | 图中的循环路径 |
| 普通函数调用顺序 | 普通边 |
| `return` 结束任务 | END |
| 手动保存执行进度 | Checkpointer |
| 等待用户确认 | Interrupt |

**LangGraph 将原本集中在一个函数中的执行逻辑，拆分为状态、节点和边，并提供统一的运行机制。**

# 四、LangGraph、LangChain、LLM、Agent 是什么关系？

这一部分很容易混淆，尤其是你现在已经接触过多个 Agent 框架。

| 名称 | 本质 | 主要作用 |
|---|---|---|
| DeepSeek、GPT、Qwen | 大语言模型 | 推理、理解、生成内容 |
| OpenAI SDK | API 客户端 | 与模型服务通信 |
| Tool | 工具 | 执行具体操作 |
| MCP | 通信协议 | 连接外部工具和数据资源 |
| LangChain | LLM 应用开发框架 | 提供模型、工具、Agent 等抽象 |
| LangGraph | 工作流和 Agent 编排框架 | 管理状态、分支、循环和执行 |
| smolagents | Agent 开发框架 | 快速构建能够调用工具的 Agent |
| Agent | 智能体应用 | 根据目标进行决策和行动 |

例如你使用 DeepSeek 构建一个 Agent，可以采用下面的结构。

```mermaid
flowchart TD
    A[用户输入] --> B[LangGraph 工作流]
    B --> C[模型节点]
    B --> D[工具节点]
    B --> E[人工审核节点]
    C --> F[OpenAI SDK]
    F --> G[DeepSeek API]
    D --> H[搜索工具]
    D --> I[Python 函数]
    D --> J[MCP 工具]
    K[(State)] <--> B
```

LangGraph 并不要求你必须使用 LangChain 的模型接口。你可以直接在节点里面使用之前学过的 OpenAI SDK，也可以使用其他 Python 库。官方文档同样将 LangChain 作为可选集成。

例如：

```python
def llm_node(state):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=state["messages"]
    )
    return {
        "answer": response.choices[0].message.content
    }
```

这里直接使用你之前配置好的 DeepSeek 客户端即可。

LangGraph 负责决定什么时候执行 `llm_node()`，执行完以后如何保存结果，以及下一步执行什么。

DeepSeek 负责模型推理。

## 补充 1 · LangChain 和 OpenAI SDK 的定位一样吗？都是用来找模型可用服务商的？

**两者都不以寻找可用的模型服务商为主要职责。** 你之前遇到的 `No Inference Provider available` 涉及模型和推理服务商之间的映射。这个环节更接近 Hugging Face Router 的职责。

| 你要解决的问题 | 对应组件 |
|---|---|
| 哪个推理服务商支持这个模型？请求由谁处理？ | Hugging Face Inference Providers 和 Router |
| 已知服务地址，如何发送请求并读取回复？ | OpenAI SDK |
| 换一家模型厂商，如何尽量保留调用代码？ | LangChain 模型接口 |
| 什么时候问模型、什么时候调用工具？ | LangGraph 工作流 |

### 同一个 DeepSeek 请求的两种写法

```python
from openai import OpenAI

client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
response = client.chat.completions.create(
    model=model_name,
    messages=[{"role": "user", "content": "你好"}]
)
print(response.choices[0].message.content)
```

SDK 是 Software Development Kit（软件开发工具包）。这里它负责构造 HTTP 请求、身份验证、序列化、响应解析，以及部分超时和重试处理。`base_url` 已经指定了请求目的地。若改为路由平台的地址，匹配服务商的工作由该平台完成。

```python
from langchain_deepseek import ChatDeepSeek

model = ChatDeepSeek(model=model_name, api_key=api_key)
response = model.invoke("你好")
print(response.content)
```

LangChain 给不同模型提供 `invoke()`、`stream()`、`batch()` 等统一接口，具体能力取决于模型和集成包。它还提供消息、工具、提示词模板、检索和 Agent 等组件。某些集成（如 `ChatOpenAI`）内部也会使用 OpenAI SDK。

你之前写的 `HelloAgentsLLM` 将 `client.chat.completions.create(...)` 包进 `think()`，让上层代码不必反复提取 `choices[0].message.content`。这已经体现了模型接口封装的思路。区别在于 LangChain 通常返回携带内容、工具调用和元数据的消息对象。

参考 [OpenAI Python SDK](https://github.com/openai/openai-python) · [LangChain 模型接口](https://docs.langchain.com/oss/python/langchain/models)

# 五、正式分析 Hugging Face 教程

现在我们回到你提供的链接。

这一节使用了一个非常简单的例子。

输入一句话：

```python
"Hi, this is Lance."
```

经过节点处理，随机输出以下两个结果之一。

```python
"Hi, this is Lance. I am happy!"
```

或者：

```python
"Hi, this is Lance. I am sad!"
```

对应的执行流程如下。

```mermaid
flowchart TD
    A([START]) --> B["node_1 添加 I am"]
    B --> C{decide_mood}
    C -->|50%| D["node_2 添加 happy!"]
    C -->|50%| E["node_3 添加 sad!"]
    D --> F([END])
    E --> F
```

这个案例没有调用任何大模型，也没有使用任何外部工具。

作者刻意使用简单的字符串拼接来展示 LangGraph 的运行机制。

这也说明了：

**LangGraph 本身可以独立运行，即使没有 LLM，也能够构建工作流。**

下面按照原文的顺序逐个分析。

# 六、第一个核心组件：State（状态）

## 6.1 原文代码

```python
from typing_extensions import TypedDict

class State(TypedDict):
    graph_state: str
```

第一次看到这段代码，你可能会有几个疑问。

- 为什么需要定义一个类？
- `TypedDict` 是什么？
- 为什么没有 `__init__()`？
- `graph_state` 是什么？
- 为什么不直接使用普通字典？

我们逐个分析。

## 6.2 TypedDict 是什么？

`TypedDict` 是 Python 中用于描述字典结构的类型标注工具。

假设我们平时定义一个学生信息字典。

```python
student = {
    "name": "张三",
    "age": 25,
    "score": 95.5
}
```

我们知道：

- `name` 应该是字符串。
- `age` 应该是整数。
- `score` 应该是浮点数。

如果使用 `TypedDict`，就可以提前描述这个字典的结构。

```python
from typing_extensions import TypedDict

class Student(TypedDict):
    name: str
    age: int
    score: float
```

然后使用：

```python
student: Student = {
    "name": "张三",
    "age": 25,
    "score": 95.5
}
```

也可以写成：

```python
student = Student(name="张三", age=25, score=95.5)
```

此时：

```python
print(type(student))
```

输出：

```python
<class 'dict'>
```

所以，虽然这里使用了 `class` 关键字，但是创建出来的数据依然是一个普通字典。

需要注意的是，`TypedDict` 主要用于静态类型检查和描述数据结构，本身不会在运行时强制检查所有字段的类型。

## 6.3 回到原文代码

```python
class State(TypedDict):
    graph_state: str
```

这段代码定义了一个状态结构，里面只有一个字段。

| 字段名 | 类型 | 含义 |
|---|---|---|
| graph_state | str | 当前流程中保存的字符串 |

对应的实际数据可能是：

```python
state = {
    "graph_state": "Hi, this is Lance."
}
```

需要区分的是：

`State` 表示状态的结构定义。

`state` 表示程序运行过程中具体的状态数据。

`graph_state` 表示状态中的一个字段。

而且 `graph_state` 是作者自己取的名字，可以随意修改。

例如：

```python
class State(TypedDict):
    text: str
```

或者：

```python
class State(TypedDict):
    sentence: str
```

只要后续代码使用相同的字段名就可以。

## 6.4 State 到底有什么作用？

假设工作流中有三个节点，每个节点都需要使用上一个节点产生的数据。

那么状态的变化可以表示为：

```mermaid
flowchart TD
    A["初始 State · Hi, this is Lance."] --> B[node_1]
    B --> C["更新后的 State · Hi, this is Lance. I am"]
    C --> D{选择路径}
    D --> E[node_2]
    D --> F[node_3]
    E --> G["最终 State · Hi, this is Lance. I am happy!"]
    F --> H["最终 State · Hi, this is Lance. I am sad!"]
```

每个节点都可以读取状态中的数据，并返回自己的更新。

因此，你可以将 State 理解为：

**整个工作流中，各个节点之间共享和传递的信息集合。**

## 6.5 实际 Agent 中的 State

真实项目中的 State 通常会有多个字段。

例如一个搜索 Agent。

```python
class AgentState(TypedDict):
    question: str
    messages: list
    tool_name: str
    tool_input: str
    observation: str
    answer: str
    step_count: int
```

各个字段的作用如下。

| 字段 | 含义 |
|---|---|
| question | 用户提出的问题 |
| messages | 历史消息 |
| tool_name | 准备调用的工具 |
| tool_input | 工具的输入参数 |
| observation | 工具返回的结果 |
| answer | 最终答案 |
| step_count | 已经执行的步数 |

在任务执行过程中，State 可能变成：

```python
{
    "question": "北京今天的天气怎么样？",
    "messages": [],
    "tool_name": "weather",
    "tool_input": "北京",
    "observation": "晴，25摄氏度",
    "answer": "",
    "step_count": 1
}
```

这里使用的是模拟天气数据。

不同节点读取其中不同的信息。

- 模型节点读取 `question` 和 `messages`。
- 工具节点读取 `tool_name` 和 `tool_input`。
- 工具节点执行后更新 `observation`。
- 回答节点读取 `observation`，更新 `answer`。
- 路由函数读取 `step_count`，判断是否继续执行。

这就是为什么 Hugging Face 教程强调，需要提前考虑哪些数据需要在不同步骤之间传递。

**设计 State，本质上是在设计整个 Agent 的数据结构。**

# 七、第二个核心组件：Nodes（节点）

## 7.1 原文代码

```python
def node_1(state):
    print("---Node 1---")
    return {
        "graph_state": state["graph_state"] + " I am"
    }

def node_2(state):
    print("---Node 2---")
    return {
        "graph_state": state["graph_state"] + " happy!"
    }

def node_3(state):
    print("---Node 3---")
    return {
        "graph_state": state["graph_state"] + " sad!"
    }
```

原文定义了三个节点。

在这里，节点就是普通的 Python 函数。

每个节点主要做三件事。

1. 接收当前状态。
2. 执行某些操作。
3. 返回状态更新。

## 7.2 逐行分析 node_1

```python
def node_1(state):
```

定义一个函数，接收当前状态作为参数。

假设传入的状态为：

```python
state = {
    "graph_state": "Hi, this is Lance."
}
```

接下来：

```python
print("---Node 1---")
```

打印当前运行到了哪个节点，方便观察程序的执行过程。

这行代码不会修改 State。

然后：

```python
state["graph_state"]
```

取出状态中的字符串。

得到：

```python
"Hi, this is Lance."
```

接着进行字符串拼接。

```python
state["graph_state"] + " I am"
```

结果为：

```python
"Hi, this is Lance. I am"
```

最后：

```python
return {
    "graph_state": state["graph_state"] + " I am"
}
```

返回一个字典。

```python
{
    "graph_state": "Hi, this is Lance. I am"
}
```

LangGraph 接收到这个返回值后，更新当前 State。

## 7.3 node_2 和 node_3

当 `node_1` 执行完以后：

```python
state = {
    "graph_state": "Hi, this is Lance. I am"
}
```

如果进入 `node_2`：

```python
def node_2(state):
    return {
        "graph_state": state["graph_state"] + " happy!"
    }
```

输出：

```python
{
    "graph_state": "Hi, this is Lance. I am happy!"
}
```

如果进入 `node_3`：

```python
def node_3(state):
    return {
        "graph_state": state["graph_state"] + " sad!"
    }
```

输出：

```python
{
    "graph_state": "Hi, this is Lance. I am sad!"
}
```

## 7.4 一个非常重要的细节：节点只需要返回更新的字段

这个知识点在原教程中没有详细展开，但是在实际开发中非常重要。

假设定义：

```python
class State(TypedDict):
    name: str
    age: int
    score: float
```

当前状态为：

```python
state = {
    "name": "张三",
    "age": 25,
    "score": 90.0
}
```

现在有一个节点负责给学生加分。

```python
def add_score(state):
    return {
        "score": state["score"] + 5
    }
```

这个节点只返回了一个字段。

```python
{"score": 95.0}
```

那么其他字段会消失吗？

**不会。**

LangGraph 默认会保留未更新的字段，并使用新的值覆盖对应字段。

更新后的完整状态为：

```python
{
    "name": "张三",
    "age": 25,
    "score": 95.0
}
```

可以将默认的顺序更新行为近似理解成：

```python
update = add_score(state)
state.update(update)
```

实际的 LangGraph 内部还存在独立的字段合并机制，后面会讲到。

## 7.5 节点里面可以写什么？

原则上，节点里面可以执行各种 Python 操作。

### 第一种：普通 Python 运算

```python
def calculate_node(state):
    result = state["a"] + state["b"]
    return {"result": result}
```

### 第二种：调用大模型

```python
def llm_node(state):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": state["question"]}]
    )
    return {"answer": response.choices[0].message.content}
```

### 第三种：调用外部工具

```python
def search_node(state):
    result = search(state["keyword"])
    return {"search_result": result}
```

### 第四种：读取 Excel

```python
import pandas as pd

def read_excel_node(state):
    df = pd.read_excel(state["file_path"])
    return {"rows": df.to_dict(orient="records")}
```

### 第五种：数据分析

```python
def analysis_node(state):
    df = pd.DataFrame(state["rows"])
    result = df["销售额"].sum()
    return {"total_sales": float(result)}
```

因此，一个节点可以是：

- 一个函数。
- 一次模型调用。
- 一次工具调用。
- 一段数据处理程序。
- 一个完整的 Agent。
- 一个已经编译好的子图。

节点的功能和粒度由开发者决定。

# 八、第三个核心组件：Edges（边）

节点决定做什么，边决定做完以后去哪里。

这是理解 LangGraph 工作流控制的关键。

LangGraph 中最基础的边有两类。

| 类型 | 英文 | 含义 |
|---|---|---|
| 普通边 | Normal Edge | 固定执行路径 |
| 条件边 | Conditional Edge | 根据条件动态选择路径 |

## 8.1 普通边

例如：

```python
builder.add_edge("node_1", "node_2")
```

表示：

```mermaid
flowchart LR
    A[node_1] --> B[node_2]
```

执行完 `node_1` 后，接着执行 `node_2`。

如果继续添加：

```python
builder.add_edge("node_2", "node_3")
```

执行顺序就变成：

```mermaid
flowchart LR
    A[node_1] --> B[node_2] --> C[node_3]
```

近似对应普通 Python 中的顺序执行。

```python
state.update(node_1(state))
state.update(node_2(state))
state.update(node_3(state))
```

## 8.2 条件边

回到 Hugging Face 原文。

```python
import random
from typing import Literal

def decide_mood(state) -> Literal["node_2", "node_3"]:
    user_input = state["graph_state"]
    if random.random() < 0.5:
        return "node_2"
    return "node_3"
```

这一段代码非常值得仔细分析。

### 第一行

`import random`

导入 Python 的随机数模块。

### 第二行

`from typing import Literal`

导入 `Literal` 类型标注。

### 第三行

```python
def decide_mood(state) -> Literal["node_2", "node_3"]:
```

定义一个路由函数。

这里的 `->` 表示函数返回值的类型标注。

例如：

```python
def add(a: int, b: int) -> int:
    return a + b
```

表示这个函数预期返回整数。

那么 `Literal["node_2", "node_3"]` 表示这个函数预期返回下面两个字符串中的一个。

`"node_2"` 或者 `"node_3"`。

使用 `Literal` 有助于：

- 编辑器进行代码提示。
- 静态类型检查。
- LangGraph 识别和可视化可能的路由目标。

它本身不会阻止 Python 在运行时返回其他字符串。如果返回了不存在的节点名称，图运行时可能会出错。

### 第四行

```python
user_input = state["graph_state"]
```

取出当前状态中的字符串。

这里有一个值得注意的地方。

**原文中这个变量后面并没有被使用。**

中文版和英文版都是这样写的。

作者这样写是为了展示正常情况下可以读取状态来决定路径。

在这个简单案例中，最终使用的是随机数。

所以删除这一行也不会影响当前案例的运行结果。

### 第五行

```python
if random.random() < 0.5:
```

`random.random()` 返回一个位于以下区间的伪随机浮点数。

$$
x\in[0,1)
$$

例如：

```python
0.213
0.789
0.412
0.965
```

如果 $x<0.5$，执行 `return "node_2"`。否则 `return "node_3"`。

两个分支各自被选中的概率约为 50%。

### 补充 2 · 详细介绍 Literal

`Literal` 叫作**字面量类型**。`str` 描述所有字符串，`Literal["happy", "sad"]` 把预期取值缩小到一个有限集合。

$$
\{\text{happy},\text{sad}\}\subset\{x\mid x\text{ 是字符串}\}
$$

它可以用来标注变量、函数输入、函数返回值，也可以定义可复用的类型别名。

```python
from typing import Literal

mood: Literal["happy", "sad"] = "happy"
level: Literal[1, 2, 3] = 2
Status = Literal["pending", "running", "success", "failed"]

def set_mode(mode: Literal["train", "test", "predict"]) -> None:
    print(mode)

def check_score(score: float) -> Literal["pass", "fail"]:
    return "pass" if score >= 60 else "fail"

def get_status() -> Status:
    return "running"
```

常见候选值包括字符串、整数、布尔值、字节串、`None` 和枚举成员。浮点数、列表、字典、任意函数调用一般不符合标准静态类型规范。`str | int` 表示两类值，`Literal["A", 1]` 则只声明两个具体值。

```python
def get_mood() -> Literal["happy", "sad"]:
    return "angry"  # 类型检查器可以报错

print(get_mood())   # Python 运行时仍输出 angry
```

若要在运行时拒绝其他值，显式检查参数。

```python
def set_mood(mood: Literal["happy", "sad"]):
    if mood not in ("happy", "sad"):
        raise ValueError("mood 参数错误")
    return mood
```

LangGraph 怎么在执行前知道候选路径？Python 允许程序读取类型标注。接着上面的 `decide_mood` 运行：

```python
from typing import get_type_hints, get_args

hints = get_type_hints(decide_mood)
print(get_args(hints["return"]))  # ('node_2', 'node_3')
```

这里没有调用随机数函数。候选目标来自声明，实际路径由路由函数运行时的返回值决定。如果既没声明 `Literal` 也没给 `path_map`，可视化时可能会把图中任意节点都视为候选目标。

参考 [Python Literal](https://docs.python.org/3/library/typing.html#typing.Literal) · [条件边 API](https://reference.langchain.com/python/langgraph/graph/state/StateGraph/add_conditional_edges)

这里帮你彻底理清 `->` 后面到底能接什么。

####  `->` 后面接的依然是“类型”，而不是“具体的值”
在 Python 中，`->` 叫做**函数返回值类型注解（Return Type Annotation）**。它只是给程序员和静态检查工具（如 mypy、IDE）看的提示，**不会在运行时强制限制返回值**。

你图中的 `Literal["pass", "fail"]` 确实不是普通的 `str`，但它依然是一个**类型对象**：
*   `str` 表示：“返回值是任意字符串”。
*   `Literal["pass", "fail"]` 表示：“返回值是一个**只能是 `"pass"` 或 `"fail"` 这两个具体字面量之一**的字符串”。

所以 `"pass"` 和 `"fail"` 在这里不是“值”，而是被 `Literal` 包装成了**字面量类型（Literal Type）**。`Literal` 需要从 `typing` 模块导入：

```python
from typing import Literal

def check_score(score: float) -> Literal["pass", "fail"]:
    if score >= 60:
        return "pass"
    return "fail"
```

## 8.3 为什么返回的是字符串？

注意这里写的是 `return "node_2"`，而没有写 `return node_2(state)`。

这两个表达式含义完全不同。

| 写法 | 含义 |
|---|---|
| `node_2` | 函数对象 |
| `"node_2"` | 字符串，注册的节点名称 |
| `node_2(state)` | 立即调用函数 |
| `return "node_2"` | 告诉 LangGraph 下一步执行哪个节点 |

路由函数只负责选择下一步的执行路径。

具体的节点调用由 LangGraph 的运行机制完成。

## 8.4 普通节点和路由函数有什么区别？

| 对比项 | 普通节点 | 路由函数 |
|---|---|---|
| 输入 | State | State |
| 主要职责 | 执行业务逻辑 | 决定执行路径 |
| 常见返回值 | 字典 | 节点名称或路由标签 |
| 是否更新状态 | 通常更新 | 普通条件路由通常不更新 |
| 对应方法 | `add_node()` | `add_conditional_edges()` |

例如：

```python
def node_1(state):
    return {"score": 90}
```

负责更新数据。

```python
def route(state):
    if state["score"] >= 60:
        return "pass_node"
    return "fail_node"
```

负责决定下一步执行哪个节点。

```mermaid
flowchart TD
    A[计算成绩节点] --> B{成绩是否大于等于60}
    B -->|是| C[通过节点]
    B -->|否| D[未通过节点]
    C --> E([END])
    D --> E
```

### 补充 3 · 所以条件边就是路由函数吗？

**条件边是一种连接机制，路由函数是条件边用来决定执行路径的函数。** 单独定义 `check_score` 时，LangGraph 还不知道什么时候调用它。注册条件边才确定了起点、判断方式和目标。

```python
def check_score(state):
    return "pass" if state["score"] >= 60 else "fail"

builder.add_conditional_edges(
    "calculate_score",    # source，起始节点
    check_score,          # path，路由函数
    {"pass": "send_certificate", "fail": "retake_exam"}  # path_map
)
```

得分为 80 时，函数返回 `"pass"`，映射表将它转换成目标节点 `"send_certificate"`。若函数直接返回注册过的节点名称，就可以省略映射表。路由函数还可以返回多个目标，例如同时启动两个查询分支。

```python
def route(state):
    if state["search_all"]:
        return ["china", "wipo"]
    return ["china"]
```

## 8.5 更符合真实 Agent 的条件边

原文使用随机数只是为了便于演示。

在实际的 Agent 开发中，我们通常会根据模型的输出决定下一步。

例如：

```python
def should_continue(state):
    if state["step_count"] >= 10:
        return "finish"
    if state["tool_name"]:
        return "tools"
    return "finish"
```

这段代码的逻辑为：

1. 如果已经执行了十次，结束。
2. 如果大模型要求调用工具，进入工具节点。
3. 如果没有工具需要调用，结束。

这就对应了你之前学习的 ReAct Agent 中的判断逻辑。

# 九、第四个核心组件：StateGraph（状态图）

到目前为止，我们已经定义了：

- 状态结构 State。
- 三个任务节点。
- 一个路由函数。

但是它们现在还是相互独立的 Python 对象。

接下来需要使用 StateGraph 将它们组织起来。

## 9.1 原文完整代码

```python
from IPython.display import Image, display
from langgraph.graph import StateGraph, START, END

builder = StateGraph(State)

builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_node("node_3", node_3)

builder.add_edge(START, "node_1")
builder.add_conditional_edges("node_1", decide_mood)
builder.add_edge("node_2", END)
builder.add_edge("node_3", END)

graph = builder.compile()
```

下面逐行分析。

## 9.2 导入相关模块

```python
from IPython.display import Image, display
```

这两个函数主要用于在 Jupyter Notebook 中显示图片。

| 对象 | 作用 |
|---|---|
| Image | 将图片数据包装为可显示对象 |
| display | 在 Notebook 中展示对象 |

它们主要用于后面的流程图可视化。

即使不导入这两个对象，也可以正常运行工作流。

接下来：

```python
from langgraph.graph import StateGraph, START, END
```

导入三个 LangGraph 的核心对象。

| 对象 | 作用 |
|---|---|
| StateGraph | 定义工作流 |
| START | 特殊的开始标记 |
| END | 特殊的结束标记 |

## 9.3 创建状态图

```python
builder = StateGraph(State)
```

注意这里传入的是 `State`，没有写成 `State()`，也没有写成 `{"graph_state": "Hello"}`。

因为现在的目标是定义整个图使用什么样的数据结构。

```python
class State(TypedDict):
    graph_state: str
```

相当于提前告诉 LangGraph，这个工作流包含一个名为 `graph_state` 的字符串字段。

此时，程序还没有正式开始处理用户输入。

## 9.4 注册节点

```python
builder.add_node("node_1", node_1)
```

这个方法主要接收两个参数。

```python
builder.add_node(节点名称, 节点函数)
```

具体来说：

| 参数 | 类型 | 作用 |
|---|---|---|
| `"node_1"` | str | 在图中使用的节点名称 |
| `node_1` | function | 实际执行的 Python 函数 |

你可能会发现，这里和你之前学习的 `ToolExecutor` 非常相似。

你之前的工具注册逻辑大概是：

```python
tool_executor.registerTool(
    "Search",
    "用于搜索互联网信息",
    search
)
```

内部可能保存为：

```python
self.tools = {
    "Search": {
        "description": "用于搜索互联网信息",
        "func": search
    }
}
```

类似地，可以将 LangGraph 的节点注册机制简化理解为：

```python
nodes = {
    "node_1": node_1,
    "node_2": node_2,
    "node_3": node_3
}
```

当路由函数返回 `"node_2"`，LangGraph 就可以根据这个名称找到对应的函数并执行。

概念上类似于：

```python
next_node = nodes["node_2"]
result = next_node(state)
```

因此，节点名称和函数名称甚至可以不同。

例如：

```python
builder.add_node("happy", node_2)
```

此时路由函数就应该返回 `return "happy"`。

## 9.5 为什么 node_1 后面没有括号？

```python
builder.add_node("node_1", node_1)
```

这里传递的是函数对象。

如果写成：

```python
builder.add_node("node_1", node_1())
```

Python 会立即调用 `node_1()`。

由于这个函数需要 `state` 参数，通常会直接报错。

这和你之前学习工具注册的时候是一样的。

`func = node_1` 表示保存函数。

`result = node_1(state)` 表示执行函数。

LangGraph 需要先保存函数，等到运行时再传入对应的 State。

## 9.6 设置入口

```python
builder.add_edge(START, "node_1")
```

表示程序开始后，首先执行 `node_1`。

```mermaid
flowchart LR
    A([START]) --> B[node_1]
```

START 是 LangGraph 预定义好的特殊标记，不需要自己编写对应的 Python 函数。

## 9.7 添加条件边

```python
builder.add_conditional_edges(
    "node_1",
    decide_mood
)
```

这行代码的意思是：

当 `node_1` 执行完成后，将更新后的状态传递给 `decide_mood`，由它决定下一步执行哪个节点。

```mermaid
flowchart TD
    A[node_1] --> B{decide_mood}
    B -->|返回 node_2| C[node_2]
    B -->|返回 node_3| D[node_3]
```

其中 `"node_1"` 表示条件边的起点。

`decide_mood` 表示负责选择路径的函数。

注意，图中为了方便理解将 `decide_mood` 画成了菱形，但在这段代码中，它是条件边使用的路由函数，并没有通过 `add_node()` 注册成独立的业务节点。

条件边还有一种常见写法。

```python
builder.add_conditional_edges(
    "node_1",
    decide_mood,
    {
        "happy": "node_2",
        "sad": "node_3"
    }
)
```

这时候对应的路由函数可以写成：

```python
def decide_mood(state):
    if random.random() < 0.5:
        return "happy"
    return "sad"
```

第三个参数提供了一个映射关系。

| 路由函数返回值 | 实际执行节点 |
|---|---|
| happy | node_2 |
| sad | node_3 |

这种写法可以让业务判断和节点名称相互独立。

## 9.8 设置结束位置

```python
builder.add_edge("node_2", END)
builder.add_edge("node_3", END)
```

表示无论最终进入哪个分支，该分支完成之后都结束。

```mermaid
flowchart TD
    A[node_2] --> C([END])
    B[node_3] --> C
```

## 9.9 编译工作流

```python
graph = builder.compile()
```

这一步非常重要。

前面所有的代码主要用于定义工作流的结构。

`builder = StateGraph(State)` 创建图的构建对象。

`builder.add_node(...)` 注册节点。

`builder.add_edge(...)` 定义执行路径。

`builder.compile()` 将定义好的图转换成可运行的对象。

编译阶段会进行基本的图结构检查，并准备运行所需要的配置，也可以在这里配置状态持久化等功能。

注意：

**调用 `compile()` 并不会立即执行这些业务节点，也不会训练任何模型。**

可以这样理解两者的区别。

| builder | graph |
|---|---|
| 工作流构建对象 | 编译后的可执行工作流 |
| 添加节点 | 执行节点 |
| 添加边 | 根据边调度任务 |
| 定义状态结构 | 管理实际状态 |
| `compile()` | `invoke()`、`stream()` 等 |

整个开发过程如下。

```mermaid
flowchart TD
    A[定义 State] --> D[创建 StateGraph]
    B[定义节点函数] --> E[注册节点]
    C[定义路由函数] --> F[添加边]
    D --> E
    E --> F
    F --> G[compile 编译]
    G --> H[可执行工作流]
    H --> I[invoke 输入任务]
    I --> J[返回最终状态]
```

# 十、工作流的可视化

原文接下来使用了这段代码。

```python
display(
    Image(
        graph.get_graph().draw_mermaid_png()
    )
)
```

我们从内向外分析。

## 10.1 graph.get_graph()

`graph.get_graph()` 获取当前工作流对应的图结构表示。

里面包含节点以及节点之间的连接关系。

## 10.2 draw_mermaid_png()

`graph.get_graph().draw_mermaid_png()` 将图结构通过 Mermaid 渲染成 PNG 图片数据。

Mermaid 是一种通过文本描述流程图的工具。

你也可以直接使用：

```python
print(graph.get_graph().draw_mermaid())
```

查看对应的 Mermaid 文本。

## 10.3 Image()

```python
Image(
    graph.get_graph().draw_mermaid_png()
)
```

将 PNG 图片数据封装成 Jupyter 可以显示的图片对象。

## 10.4 display()

`display(...)` 将图片直接展示在 Notebook 的输出区域。

最终大致会得到这样的图。

```mermaid
flowchart TD
    A([__start__]) --> B[node_1]
    B -.-> C[node_2]
    B -.-> D[node_3]
    C --> E([__end__])
    D --> E
```

这里通常使用虚线表示条件路径。

如果你在自己的 Jupyter Notebook 中运行时，图片渲染遇到网络错误，可以先使用：

```python
print(graph.get_graph().draw_mermaid())
```

图片渲染失败不一定意味着工作流本身有问题。

# 十一、正式执行工作流

原文最后执行：

```python
graph.invoke({
    "graph_state": "Hi, this is Lance."
})
```

`invoke()` 的作用是使用给定的输入运行工作流，并返回最终结果。

这里才是真正开始执行任务。

我们手动模拟一次完整的运行过程。

## 第一步：传入初始状态

```python
state = {"graph_state": "Hi, this is Lance."}
```

## 第二步：进入 START

根据 `builder.add_edge(START, "node_1")`，进入 `node_1`。

## 第三步：执行 node_1

`node_1(state)` 返回：

```python
{"graph_state": "Hi, this is Lance. I am"}
```

LangGraph 更新状态。

## 第四步：执行路由函数

```python
decide_mood(state)
```

假设 `random.random()` 得到 `0.78`。

由于 `0.78 < 0.5` 为 `False`，因此返回 `"node_3"`。

## 第五步：执行 node_3

`node_3(state)` 返回：

```python
{"graph_state": "Hi, this is Lance. I am sad!"}
```

## 第六步：到达 END

根据 `builder.add_edge("node_3", END)`，结束执行。

最终输出：

```text
---Node 1---
---Node 3---

{'graph_state': 'Hi, this is Lance. I am sad!'}
```

整个过程汇总如下。

| 执行步骤 | 当前操作 | graph_state 的值 |
|---|---|---|
| 1 | 输入 | Hi, this is Lance. |
| 2 | START | Hi, this is Lance. |
| 3 | node_1 | Hi, this is Lance. I am |
| 4 | decide_mood | Hi, this is Lance. I am |
| 5 | node_3 | Hi, this is Lance. I am sad! |
| 6 | END | Hi, this is Lance. I am sad! |

你会发现路由函数只决定了流程，没有修改状态。

# 十二、完整可运行代码

你现在可以直接在 Jupyter Notebook 中运行下面的代码。

## 第一步：安装

```python
%pip install -U langgraph typing_extensions
```

## 第二步：运行完整示例

```python
# 1. 导入模块
import random
from typing import Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

# 2. 定义状态
class State(TypedDict):
    graph_state: str

# 3. 定义节点
def node_1(state: State):
    print("---Node 1---")
    return {
        "graph_state": state["graph_state"] + " I am"
    }

def node_2(state: State):
    print("---Node 2---")
    return {
        "graph_state": state["graph_state"] + " happy!"
    }

def node_3(state: State):
    print("---Node 3---")
    return {
        "graph_state": state["graph_state"] + " sad!"
    }

# 4. 定义路由函数
def decide_mood(state: State) -> Literal["node_2", "node_3"]:
    number = random.random()
    print("当前随机数：", number)
    if number < 0.5:
        return "node_2"
    return "node_3"

# 5. 创建状态图
builder = StateGraph(State)

# 6. 注册节点
builder.add_node("node_1", node_1)
builder.add_node("node_2", node_2)
builder.add_node("node_3", node_3)

# 7. 定义执行路径
builder.add_edge(START, "node_1")
builder.add_conditional_edges("node_1", decide_mood)
builder.add_edge("node_2", END)
builder.add_edge("node_3", END)

# 8. 编译工作流
graph = builder.compile()

# 9. 执行工作流
result = graph.invoke({"graph_state": "Hi, this is Lance."})

# 10. 输出最终结果
print(result)
```

可能的输出：

```text
---Node 1---
当前随机数： 0.321456
---Node 2---

{'graph_state': 'Hi, this is Lance. I am happy!'}
```

我建议你多运行几次，观察不同的分支。

也可以使用下面的代码观察每个节点完成后产生的更新。

```python
for update in graph.stream(
    {"graph_state": "Hi, this is Lance."},
    stream_mode="updates"
):
    print(update)
```

可能得到：

```text
---Node 1---
{'node_1': {'graph_state': 'Hi, this is Lance. I am'}}
当前随机数： 0.78
---Node 3---
{'node_3': {'graph_state': 'Hi, this is Lance. I am sad!'}}
```

如果你希望查看每一次更新后的完整 State，可以使用：

```python
for state in graph.stream(
    {"graph_state": "Hi, this is Lance."},
    stream_mode="values"
):
    print(state)
```

对于初学者，我更建议你多使用 `stream()`，这样能够直接观察状态的变化过程。

以上代码根据课程示例整理并增加了调试输出，本次没有在你的本地 Python 环境中实际运行。

# 十三、深入理解 LangGraph 的底层运行逻辑

这一部分超出了 Hugging Face 当前章节的范围，但我认为对你理解框架非常有帮助。

你可能会产生一个疑问：

> LangGraph 内部到底做了什么？它是如何自动找到下一个节点并执行的？

我们可以尝试不使用 LangGraph，自己实现一个简化版的运行机制。

## 13.1 保存节点

```python
nodes = {
    "node_1": node_1,
    "node_2": node_2,
    "node_3": node_3
}
```

## 13.2 保存普通边

```python
edges = {
    "START": "node_1",
    "node_2": "END",
    "node_3": "END"
}
```

## 13.3 保存条件边

```python
conditional_edges = {
    "node_1": decide_mood
}
```

## 13.4 自己实现 invoke

```python
def invoke(initial_state):
    state = initial_state.copy()
    current_node = edges["START"]

    while current_node != "END":
        # 根据节点名称找到函数
        node_func = nodes[current_node]

        # 执行当前节点
        update = node_func(state)

        # 更新状态
        state.update(update)

        # 判断当前节点是否有条件边
        if current_node in conditional_edges:
            router = conditional_edges[current_node]
            current_node = router(state)
        else:
            current_node = edges[current_node]

    return state
```

然后运行：

```python
result = invoke({"graph_state": "Hi, this is Lance."})
print(result)
```

对于原文这个简单案例，就可以实现相似的效果。

这段代码中有三个非常重要的变量。

| 变量 | 作用 |
|---|---|
| state | 保存当前数据 |
| current_node | 保存当前执行位置 |
| nodes | 保存节点名称与函数的映射 |

这就是一个简单的基于图的工作流执行器。

当然，真正的 LangGraph 比这个复杂得多。

它的运行机制采用受 Pregel 启发的消息传递模型，使用称为 Super-step 的执行轮次组织节点运行，还支持并行节点、状态合并、检查点和恢复等能力。

上面的简化代码只适合帮助你理解单路径顺序执行和条件分支。

### 补充 4 · state.update(update) 里的 .update() 是什么？

`state.update` 是 Python 字典自带的方法。括号中的 `update` 是变量，保存 `node_func(state)` 返回的字典。换成 `node_result = node_func(state)` 和 `state.update(node_result)`，含义完全相同。

```python
state = {"question": "1+1等于多少？", "answer": "", "step": 0}

def calculate_node(state):
    return {"answer": "2", "step": state["step"] + 1, "done": True}

update = calculate_node(state)
returned = state.update(update)
print(state)
# {'question': '1+1等于多少？', 'answer': '2', 'step': 1, 'done': True}
print(returned)  # None
```

| 键 | 更新前 | 节点返回 | 更新后 |
|---|---|---|---|
| question | 1+1等于多少？ | 未提供 | 原样保留 |
| answer | 空字符串 | "2" | "2" |
| step | 0 | 1 | 1 |
| done | 不存在 | True | 新增 True |

对于两个普通字典，可以近似理解为：

```python
for key, value in update.items():
    state[key] = value
```

**不要写 `state = state.update(update)`。** 方法已经原地修改字典，返回值为 `None`。再次赋值会让变量 `state` 指向 `None`。这和 Pandas 里 `df.sort_values(by="score", inplace=True)` 的使用习惯类似。

同一个键对应的列表会整体替换，嵌套字典也不会递归合并。第 15 章将用 Reducer 为不同字段指定不同规则。

参考 [Python dict.update](https://docs.python.org/3/library/stdtypes.html#dict.update)

# 十四、LangGraph 最重要的能力之一：循环

Hugging Face 当前这一节使用的是一个简单分支图。

实际上，LangGraph 在 Agent 开发中非常有价值的一项能力是支持循环。

## 14.1 普通工作流

```mermaid
flowchart LR
    A[输入] --> B[分析] --> C[执行] --> D[输出]
```

每个步骤依次执行一次。

## 14.2 智能体工作流

```mermaid
flowchart TD
    A([START]) --> B[LLM 分析]
    B --> C{任务是否完成}
    C -->|否| D[调用工具]
    D --> E[获取结果]
    E --> B
    C -->|是| F[输出答案]
    F --> G([END])
```

模型可能需要多次调用工具才能完成任务。

例如用户要求：

> 帮我查询三个城市的天气，并比较哪个城市温度最高。

模型可能会执行：

1. 调用北京天气工具。
2. 获取北京天气。
3. 调用上海天气工具。
4. 获取上海天气。
5. 调用广州天气工具。
6. 获取广州天气。
7. 比较三个城市的温度。
8. 输出答案。

具体调用多少次工具，可能需要根据运行结果动态决定。

## 14.3 用 LangGraph 实现一个简单循环

先不接入大模型，我们使用一个计数器来展示。

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    count: int

def add_one(state):
    count = state["count"] + 1
    print("当前数值：", count)
    return {"count": count}

def check_count(state):
    if state["count"] < 5:
        return "continue"
    return "finish"

builder = StateGraph(State)
builder.add_node("add_one", add_one)
builder.add_edge(START, "add_one")
builder.add_conditional_edges(
    "add_one",
    check_count,
    {"continue": "add_one", "finish": END}
)
graph = builder.compile()
result = graph.invoke({"count": 0})
print(result)
```

对应流程图：

```mermaid
flowchart TD
    A([START]) --> B[count 加 1]
    B --> C{count 小于 5}
    C -->|是| B
    C -->|否| D([END])
```

预期输出：

```text
当前数值： 1
当前数值： 2
当前数值： 3
当前数值： 4
当前数值： 5

{'count': 5}
```

你会发现我们根本没有手动编写：

```python
while count < 5:
```

循环关系已经通过图的边定义好了。

这也是 LangGraph 和传统线性流水线之间的重要区别。

# 十五、State 的进阶知识：Reducer

这个概念非常重要，尤其是后面使用大模型保存多轮对话时。

## 15.1 默认状态更新的问题

假设定义：

```python
class State(TypedDict):
    messages: list
```

初始状态：

```python
state = {"messages": ["你好"]}
```

第一个节点返回：

```python
return {"messages": ["你好，有什么可以帮助你的？"]}
```

按照默认的覆盖规则，新的状态将变成：

```python
{"messages": ["你好，有什么可以帮助你的？"]}
```

原来的 `"你好"` 就被覆盖了。

但是对于 Agent 而言，我们通常希望保存完整的对话历史。

期望结果是：

```python
{
    "messages": [
        "你好",
        "你好，有什么可以帮助你的？"
    ]
}
```

这时候就需要使用 Reducer。

## 15.2 使用 Annotated 定义合并方式

```python
from typing import Annotated
from typing_extensions import TypedDict
import operator

class State(TypedDict):
    messages: Annotated[list, operator.add]
```

重点看这一行：

```python
messages: Annotated[list, operator.add]
```

可以分为两个部分理解。

`list` 表示该字段的数据类型是列表。

`operator.add` 表示使用加法运算合并旧值和新值。

对于 Python 列表而言：

```python
["A"] + ["B"]
```

结果是：

```python
["A", "B"]
```

因此 LangGraph 在更新这个字段的时候，效果类似于：

```python
state["messages"] = (
    state["messages"] + update["messages"]
)
```

用数学形式表示：

$$
S_{t+1}=S_t+\Delta S_t
$$

官方文档将这种控制字段更新方式的函数称为 Reducer。每个状态字段都可以拥有自己的合并规则。

### 补充 5A · Annotated 是什么？

`Annotated[数据类型, 附加信息1, 附加信息2]` 在基本类型上附加元数据（metadata）。类型检查器通常按基本类型检查，框架可以读取附加信息并决定如何使用。

```python
from typing import Annotated

age: Annotated[int, "年龄必须大于0"] = -5
price: Annotated[float, "商品价格", "单位为人民币"] = 12.5
print(age)  # -5
```

字符串只是说明。要真正拒绝负数，必须有代码读取并执行对应规则。附加信息也可以是函数对象。`operator.add` 保存的是函数，`operator.add(a, b)` 则立即计算 `a + b`。

| 运算 | 函数写法 | 结果 |
|---|---|---|
| `3 + 5` | `operator.add(3, 5)` | `8` |
| `"a" + "b"` | `operator.add("a", "b")` | `"ab"` |
| `[1] + [2]` | `operator.add([1], [2])` | `[1, 2]` |

#### Python 如何读取附加的函数？

接着 15.2 的 `State` 运行。`include_extras=True` 保留附加信息，`get_args` 将基本类型和元数据取出来。

```python
from typing import get_type_hints, get_args

hints = get_type_hints(State, include_extras=True)
message_type = hints["messages"]
data_type, reducer = get_args(message_type)
print(data_type)   # <class 'list'>
print(reducer)     # <built-in function add>
print(reducer(["你好"], ["有什么可以帮助你的？"]))
# ['你好', '有什么可以帮助你的？']
```

`Annotated` 给类型附加合并规则，LangGraph 在更新状态时调用这个函数。也可以自己定义规则，例如只保留最近五项。

```python
def keep_last_five(old, new):
    return (old + new)[-5:]

class RecentState(TypedDict):
    results: Annotated[list, keep_last_five]

print(keep_last_five([1, 2, 3, 4, 5], [6, 7]))  # [3, 4, 5, 6, 7]
```

对带有工具调用的对话随意截断，可能拆散工具请求与工具结果。这个例子更适合独立的结果记录。

参考 [Python Annotated](https://docs.python.org/3/library/typing.html#typing.Annotated)

## 15.3 不同字段可以使用不同规则

```python
class State(TypedDict):
    question: str
    messages: Annotated[list, operator.add]
    results: Annotated[list, operator.add]
    step_count: int
    answer: str
```

| 字段 | 更新规则 |
|---|---|
| question | 覆盖 |
| messages | 列表拼接 |
| results | 列表拼接 |
| step_count | 覆盖 |
| answer | 覆盖 |

对于聊天消息，LangGraph 还提供了专门的 `add_messages`。

```python
from langgraph.graph.message import add_messages

class State(TypedDict):
    messages: Annotated[list, add_messages]
```

它能够处理消息格式，并根据消息 ID 等信息更新已有消息。

也可以直接使用：

```python
from langgraph.graph import MessagesState
```

后面你在学习真正的 LangGraph Agent 时，大概率会接触到这个类。

### 补充 5B · 详细介绍 add_messages

`add_messages` 是 LangGraph 专门为聊天消息设计的 Reducer。节点返回 `{"messages": [new_message]}` 时，概念上的更新过程如下。

```python
state["messages"] = add_messages(state["messages"], [new_message])
```

#### 先了解消息对象

| OpenAI 消息角色 | LangChain 消息对象 | 含义 |
|---|---|---|
| system | SystemMessage | 系统提示词 |
| user | HumanMessage | 用户消息 |
| assistant | AIMessage | 模型回复 |
| tool | ToolMessage | 工具返回结果 |

```python
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langgraph.graph.message import add_messages

messages = [
    SystemMessage(content="你是一名数学老师"),
    HumanMessage(content="什么是矩阵？", id="001"),
    AIMessage(content="矩阵是按照行和列排列的数表。")
]
print(messages[1].id, messages[1].type, messages[1].content)
# 001 human 什么是矩阵？
```

`id` 标识一条消息，`content` 保存内容，`type` 表示消息类型。`AIMessage.tool_calls` 记录模型发出的工具请求。`ToolMessage.tool_call_id` 关联对应的工具请求，和标识消息自身的 `id` 用途不同。

#### 场景一：追加新消息

```python
old_messages = [HumanMessage(content="你好", id="1")]
new_messages = [AIMessage(content="你好，有什么可以帮助你的？", id="2")]
result = add_messages(old_messages, new_messages)
for message in result:
    print(message.id, message.type, message.content)
# 1 human 你好
# 2 ai 你好，有什么可以帮助你的？
```

新 ID 在历史中找不到，消息追加到末尾。

#### 场景二：修正已有回复

```python
import operator

old_messages = [
    HumanMessage(content="1+1等于多少？", id="1"),
    AIMessage(content="1+1等于3", id="2")
]
correction = [AIMessage(content="1+1等于2", id="2")]

for merge in (operator.add, add_messages):
    result = merge(old_messages, correction)
    print([(m.id, m.content) for m in result])
```

| 规则 | 更新后依次保留的内容 |
|---|---|
| 默认覆盖 | 1+1等于2 |
| `operator.add` | 1+1等于多少？ → 1+1等于3 → 1+1等于2 |
| `add_messages` | 1+1等于多少？ → 1+1等于2 |

更正后的回复沿用 `id="2"`，因此在原位置替换了错误回答。若重新生成一个 ID，旧回答就会继续存在。

#### 场景三：内容相同，ID 不同

```python
result = add_messages(
    [HumanMessage(content="你好", id="1")],
    [HumanMessage(content="你好", id="2")]
)
print([(m.id, m.content) for m in result])
# [('1', '你好'), ('2', '你好')]
```

两条都保留。`add_messages` 不按文本内容去重。

#### 场景四：将字典转换为消息对象

```python
result = add_messages([], [
    {"role": "user", "content": "你好"},
    {"role": "assistant", "content": "你好，有什么可以帮助你的？"}
])
for m in result:
    print(type(m).__name__, m.id, m.content)
```

这里得到 `HumanMessage` 和 `AIMessage`，缺失的 ID 会自动补上。以后若要修改其中一条消息，使用转换后对象的 `id`。

#### 场景五：删除指定消息

```python
from langchain_core.messages import RemoveMessage

result = add_messages(old_messages, [RemoveMessage(id="2")])
print([(m.id, m.content) for m in result])
# [('1', '1+1等于多少？')]
```

#### 自己实现追加和替换

下面假设输入都是已分配 ID 的消息对象，历史消息 ID 唯一。真实实现还处理格式转换、缺失 ID 和删除等情况。

```python
def my_add_messages(old, new):
    result = old.copy()
    id_to_index = {message.id: index for index, message in enumerate(result)}
    for message in new:
        if message.id in id_to_index:
            index = id_to_index[message.id]
            result[index] = message
        else:
            id_to_index[message.id] = len(result)
            result.append(message)
    return result
```

若历史 ID 为 `"001"`、`"002"`，索引字典就是 `{"001": 0, "002": 1}`。遇到 `"002"` 时可直接替换 `result[1]`。设历史消息有 $n$ 条，新消息有 $m$ 条。在哈希查找平均为常数时间的条件下，建立索引和合并共需 $O(n+m)$ 时间。

#### 把第 13.4 节的简化执行器扩展为按字段更新

```python
from typing import Annotated, get_args, get_origin, get_type_hints
from typing_extensions import TypedDict
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph.message import add_messages
import operator

class State(TypedDict):
    name: str
    count: Annotated[int, operator.add]
    results: Annotated[list, operator.add]
    messages: Annotated[list, add_messages]

def update_state(state, update, schema):
    hints = get_type_hints(schema, include_extras=True)
    for key, value in update.items():
        field_type = hints[key]
        if get_origin(field_type) is Annotated:
            base_type, reducer = get_args(field_type)
            state[key] = reducer(state[key], value)
        else:
            state[key] = value
    return state

state = {
    "name": "张三", "count": 1, "results": ["结果A"],
    "messages": [HumanMessage(content="你好", id="1")]
}
update = {
    "name": "李四", "count": 2, "results": ["结果B"],
    "messages": [AIMessage(content="你好，有什么可以帮助你的？", id="2")]
}
result = update_state(state, update, State)
print(result)
```

这里假设字段都已初始化，每个 `Annotated` 只携带一个可调用的 Reducer。

| 字段 | 原始值 | 新值 | 最终结果 |
|---|---|---|---|
| name | 张三 | 李四 | 李四 |
| count | 1 | 2 | 3 |
| results | [结果A] | [结果B] | [结果A, 结果B] |
| messages | 用户消息 | 模型消息 | 用户消息和模型消息 |

对状态字段 $k$，可以统一写成：

$$
S_{t+1}^{(k)}=R_k\left(S_t^{(k)},\Delta S_t^{(k)}\right)
$$

默认覆盖使用 $R(x,y)=y$，数值相加或列表拼接使用 $R(x,y)=x+y$，聊天消息使用 $R(x,y)=\operatorname{add\_messages}(x,y)$。

#### MessagesState 又是什么？

`MessagesState` 已经提供了消息字段和相应的合并规则。它的核心定义相当于：

```python
from langchain_core.messages import AnyMessage

class MessagesState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
```

实际开发时可以直接导入，再继承并添加其他字段。

```python
from langgraph.graph import MessagesState

class AgentState(MessagesState):
    question: str
    step_count: int
    search_results: list
    final_answer: str
```

**`add_messages` 负责合并消息，Checkpointer 负责保存执行状态。** 仅配置前者，无法保证下一次独立调用 `graph.invoke()` 时自动恢复上次聊天。第 17.1 节介绍如何使用线程标识管理检查点。

参考 [add_messages 官方 API](https://reference.langchain.com/python/langgraph/graph/message/add_messages) · [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

# 十六、LangGraph 如何实现真正的 ReAct Agent？

现在我们把这些知识和你之前学习的 ReAct 联系起来。

一个典型的 ReAct Agent 可以使用下面的图结构。

```mermaid
flowchart TD
    A([START]) --> B[LLM 节点]
    B --> C{是否存在工具调用}
    C -->|是| D[Tool Node]
    D --> E[保存工具返回结果]
    E --> B
    C -->|否| F([END])
    G[(Messages State)] <--> B
    G <--> D
```

核心构图代码可以写成：

```python
from langgraph.graph import (
    StateGraph, START, END, MessagesState
)
from langgraph.prebuilt import ToolNode, tools_condition

def call_model(state: MessagesState):
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}

builder = StateGraph(MessagesState)
builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")
graph = builder.compile()
```

这里是核心结构示例，运行前还需要定义 `tools` 和已经绑定工具的 `model_with_tools`。

重点理解下面几行。

### 模型节点

```python
builder.add_node("agent", call_model)
```

负责调用大模型，让模型根据历史消息做出决策。

### 工具节点

```python
builder.add_node("tools", ToolNode(tools))
```

负责执行模型请求调用的工具。

这和你之前学习的 `ToolExecutor` 具有相似的职责。

### 条件边

```python
builder.add_conditional_edges("agent", tools_condition)
```

检查模型最新的回复中是否包含结构化工具调用请求。

- 有工具调用，进入 `tools` 节点。
- 没有工具调用，进入 `END`。

### 循环边

```python
builder.add_edge("tools", "agent")
```

工具执行完以后，将工具返回的结果交给模型，让模型继续分析。

这就是 ReAct 循环的核心。

## 和你之前手写的 ReAct Agent 对比

| 你之前学习的代码 | LangGraph 中的对应组件 |
|---|---|
| `HelloAgentsLLM` | 模型客户端或模型节点 |
| `ToolExecutor` | ToolNode 或自定义工具节点 |
| `registerTool()` | 工具定义及注册 |
| `_parse_output()` | 模型输出解析或结构化响应 |
| `_parse_action()` | Tool Calls 解析 |
| `Observation` | ToolMessage |
| `history` | MessagesState |
| `while` 循环 | 从 tools 返回 agent 的边 |
| 判断 Finish | tools_condition |

这里还有一个重要区别。

你之前手写的 ReAct 需要通过正则表达式解析类似这样的文本：

```text
Action: Search[北京天气]
```

而支持原生工具调用的模型可以直接返回结构化的工具调用信息。

这种情况下就不需要自己使用正则表达式提取 Action 了。

当然，LangGraph 也支持你继续使用原来的正则解析方式，只需要把解析逻辑放进节点中。

# 十七、LangGraph 的其他高级能力

掌握前面四个核心组件后，你还需要逐渐了解下面这些能力。

| 功能 | 英文 | 主要用途 |
|---|---|---|
| 状态合并 | Reducer | 控制数据如何更新 |
| 循环 | Cycles | 实现多轮工具调用 |
| 持久化 | Persistence | 保存执行状态 |
| 检查点 | Checkpointer | 记录每个阶段的进度 |
| 人工干预 | Human-in-the-loop | 等待人工审核和确认 |
| 流式输出 | Streaming | 实时查看执行过程 |
| 并行执行 | Parallel Execution | 同时运行多个独立任务 |
| 子图 | Subgraphs | 构建模块化工作流 |
| 多智能体 | Multi-Agent | 管理多个 Agent 协作 |

其中持久化、人工干预和流式输出是 LangGraph 官方重点介绍的核心能力。

## 17.1 持久化与检查点

例如：

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)
```

执行时指定任务线程：

```python
config = {
    "configurable": {
        "thread_id": "task_001"
    }
}
```

```python
graph.invoke(initial_state, config=config)
```

这样就可以按照线程管理工作流的执行状态。

需要注意：

`InMemorySaver` 使用内存保存数据，Python 进程关闭后，这部分数据通常也会消失。

如果希望关闭程序甚至重启电脑后还能恢复任务，需要配置 SQLite、PostgreSQL 等持久化存储。

## 17.2 人工干预

假设 Agent 的任务是处理邮件。

```mermaid
flowchart TD
    A[读取邮件] --> B[分析邮件]
    B --> C[生成回复草稿]
    C --> D{人工审核}
    D -->|通过| E[发送邮件]
    D -->|需要修改| F[修改回复]
    F --> C
    E --> G([END])
```

LangGraph 支持使用 `interrupt()` 暂停工作流，等待外部提供信息以后再恢复。

这使得 Agent 可以在重要操作之前等待用户审核。

## 17.3 并行执行

例如，你需要同时查询多个数据源。

```mermaid
flowchart TD
    A[读取任务] --> B[查询中国数据库]
    A --> C[查询 WIPO]
    A --> D[查询其他数据库]
    B --> E[汇总查询结果]
    C --> E
    D --> E
    E --> F[生成报告]
```

这些互相独立的查询可以在同一个执行轮次中并行调度。

并行节点如果需要同时更新同一个字段，就需要正确设计对应的 Reducer，避免状态更新冲突。

## 17.4 子图

假设你的一个项目越来越复杂，可以将其中一部分工作流单独封装成一个图，再将这个图作为另一个图的节点。

```mermaid
flowchart TD
    A[主工作流] --> B[数据预处理子图]
    B --> C[信息检索子图]
    C --> D[结果分析子图]
    D --> E[报告生成子图]
```

每个子图内部还可以拥有自己的状态、节点、条件分支和循环。

这对于大型 Agent 项目非常有用。

# 十八、结合你的商标侵权初筛项目理解 LangGraph

我认为你之前做的商标侵权初筛项目非常适合用 LangGraph 练习。

因为这个项目同时涉及：

- Excel 数据读取。
- 条件判断。
- 大模型语义理解。
- 外部网站查询。
- 多数据源检索。
- 重试与异常处理。
- 人工复核。
- Excel 结果写入。

按照你之前确定的业务规则，可以设计成下面的工作流。

```mermaid
flowchart TD
    A([START]) --> B[读取 Excel]
    B --> C[获取下一条商品]
    C --> D{是否还有商品}
    D -->|否| Z[保存 Excel]
    Z --> ZZ([END])
    D -->|是| E{是否已处理}
    E -->|是| C
    E -->|否| F{是否有商标名}
    F -->|否| C
    F -->|是| G{是否有尼斯类别}
    G -->|否| H[提取中文商品关键词]
    H --> I[标库网查询尼斯分类]
    I --> J[筛选第1至34类]
    J --> K{类别是否明确}
    K -->|否| L[标记人工复核]
    L --> C
    K -->|是| M[准备商标检索]
    G -->|是| M
    M --> N[中国商标查询]
    M --> O[WIPO 查询]
    N --> P[筛选已注册且类别匹配]
    O --> Q[筛选 Registered 且类别匹配]
    P --> R[分别汇总国内和 WIPO 结果]
    Q --> R
    R --> S[写入初筛结果]
    S --> C
```

## 18.1 第一步：设计 State

```python
from typing_extensions import TypedDict

class TrademarkState(TypedDict):
    file_path: str
    current_index: int
    sku: str
    trademark: str
    product_name: str
    nice_class: int | None
    china_results: list
    wipo_results: list
    screening_reason: str
    processed: bool
    retry_count: int
    error: str
```

各个字段的含义：

| 字段 | 作用 |
|---|---|
| file_path | Excel 文件路径 |
| current_index | 当前处理到第几行 |
| sku | 商品 SKU |
| trademark | 商标名称 |
| product_name | 中文商品名称 |
| nice_class | 尼斯分类 |
| china_results | 中国查询结果 |
| wipo_results | WIPO 查询结果 |
| screening_reason | 初筛原因 |
| processed | 是否已处理 |
| retry_count | 重试次数 |
| error | 错误信息 |

## 18.2 第二步：定义节点

```python
def read_excel(state):
    ...

def get_next_product(state):
    ...

def classify_product(state):
    ...

def search_china(state):
    ...

def search_wipo(state):
    ...

def merge_results(state):
    ...

def write_excel(state):
    ...
```

每个节点只处理自己负责的业务。

## 18.3 第三步：定义条件边

例如判断是否需要查询尼斯分类。

```python
def check_category(state):
    if state["nice_class"] is None:
        return "classify_product"
    return "prepare_search"
```

判断是否需要跳过当前商品。

```python
def check_product(state):
    if state["processed"]:
        return "skip"
    if not state["trademark"].strip():
        return "skip"
    return "continue"
```

判断查询失败后是否需要重试。

```python
def check_retry(state):
    if not state["error"]:
        return "success"
    if state["retry_count"] < 3:
        return "retry"
    return "manual_review"
```

## 18.4 第四步：构建工作流

举一个局部构图示例。

```python
builder = StateGraph(TrademarkState)

builder.add_node("classify_product", classify_product)
builder.add_node("prepare_search", prepare_search)
builder.add_node("search_china", search_china)
builder.add_node("search_wipo", search_wipo)
builder.add_node("merge_results", merge_results)

builder.add_edge("prepare_search", "search_china")
builder.add_edge("prepare_search", "search_wipo")
builder.add_edge(["search_china", "search_wipo"], "merge_results")
```

最后这一行尤其值得注意。

```python
builder.add_edge(
    ["search_china", "search_wipo"],
    "merge_results"
)
```

它表示等待中国查询节点和 WIPO 查询节点都完成以后，再执行结果汇总。

这种结构就实现了并行查询与汇合。

这里展示的是项目架构和部分代码，实际运行还需要实现网站查询、登录、数据解析、异常处理等函数。LangGraph 本身不会自动获得网站访问权限，也不会自动解决验证码或积分限制。

另外，按照你之前的业务条件筛选出的结果适合作为风险初筛记录，最终侵权认定仍需要进一步审核。

## 18.5 哪些节点需要使用大模型？

这一点非常重要。

| 节点 | 是否需要 LLM |
|---|---|
| 读取 Excel | 不需要 |
| 判断商标名称是否为空 | 不需要 |
| 判断是否已经处理 | 不需要 |
| 提取商品语义关键词 | 可以使用 |
| 判断多个尼斯分类的相关性 | 适合使用 |
| 查询中国商标数据库 | 通常使用工具 |
| 查询 WIPO | 通常使用工具 |
| 判断注册状态是否匹配 | 不需要 |
| 判断类别是否一致 | 不需要 |
| 汇总复杂查询结果 | 可以使用 |
| 写入 Excel | 不需要 |
| 判断是否继续下一行 | 不需要 |

你会发现，一个完整的 Agent 项目中，可能只有少数几个节点需要调用大模型。

大量确定性的业务逻辑都可以直接使用 Python 完成。

这能够减少 API 成本，同时提高结果的稳定性和可控性。

# 十九、LangGraph 和你之前制作的 Skill 有什么关系？

你之前已经做过一个商标侵权初筛 Skill，所以这个区别也值得了解。

| 对比维度 | Skill | LangGraph |
|---|---|---|
| 核心作用 | 定义专业能力和操作方法 | 定义和运行工作流 |
| 常见形式 | Markdown、脚本、参考资料 | Python 或 JavaScript 代码 |
| 流程控制 | 可以由 Agent 理解并执行，也可调用脚本 | 通过代码明确配置 |
| 条件判断 | 可以写在指令或脚本中 | 条件边、节点逻辑 |
| 状态管理 | 取决于宿主平台及实现 | 提供专门的 State 机制 |
| 任务恢复 | 取决于宿主平台及实现 | 可以配置 Checkpointer |
| 执行顺序 | 取决于指令和程序设计 | 可以通过图结构明确约束 |

例如，在 Skill 中，你可能写：

> 如果商品没有尼斯分类，则根据中文名称查询尼斯分类。  
> 如果商品没有商标名，则直接跳过。  
> 查询完成后，将国内和 WIPO 的结果分别写入 Excel。

在 LangGraph 中，这些规则可以转换为明确的节点和条件边。

两者也可以结合使用。

```mermaid
flowchart TD
    A[用户上传 Excel] --> B[Agent]
    B --> C[读取商标初筛 Skill]
    C --> D[调用 LangGraph 工作流]
    D --> E[调用模型]
    D --> F[调用查询工具]
    D --> G[运行 Python 数据处理]
    E --> H[汇总结果]
    F --> H
    G --> H
    H --> I[返回 Excel]
```

你可以将专业知识、业务规则和使用说明放在 Skill 中，将需要严格执行的复杂工作流放在 LangGraph 中。

# 二十、这一节最应该掌握的知识

如果你现在处于 LangGraph 的入门阶段，我建议你优先掌握下面这些方法。

| 代码 | 含义 | 重要程度 |
|---|---|---|
| `class State(TypedDict)` | 定义状态结构 | ★★★★★ |
| `StateGraph(State)` | 创建工作流 | ★★★★★ |
| `add_node()` | 注册节点 | ★★★★★ |
| `add_edge()` | 添加普通边 | ★★★★★ |
| `add_conditional_edges()` | 添加条件边 | ★★★★★ |
| `START` | 定义开始位置 | ★★★★★ |
| `END` | 定义结束位置 | ★★★★★ |
| `compile()` | 编译工作流 | ★★★★★ |
| `invoke()` | 执行工作流 | ★★★★★ |
| `stream()` | 观察执行过程 | ★★★★ |
| `Annotated` | 配置状态合并规则 | ★★★★ |
| `MessagesState` | 管理消息状态 | ★★★★ |
| `ToolNode` | 执行工具调用 | ★★★★ |
| `Checkpointer` | 保存任务执行状态 | ★★★★ |

## 建议你的学习顺序

结合你目前的学习进度，我建议按照以下顺序继续。

| 阶段 | 学习内容 | 练习项目 |
|---|---|---|
| 第一阶段 | State、Nodes、Edges | 原文 happy/sad 案例 |
| 第二阶段 | 条件分支、循环 | 自动计数器 |
| 第三阶段 | Reducer、MessagesState | 保存多轮对话 |
| 第四阶段 | 接入 DeepSeek API | 智能问答机器人 |
| 第五阶段 | ToolNode、工具调用 | 联网搜索 Agent |
| 第六阶段 | ReAct 循环 | 自主搜索与回答 |
| 第七阶段 | Checkpointer、Interrupt | 可暂停和恢复的 Agent |
| 第八阶段 | 并行执行、子图 | 商标侵权初筛项目 |
| 第九阶段 | Multi-Agent | 多智能体协作系统 |

# 二十一、总结

最后，我们可以将 LangGraph 的整个思想浓缩成下面这张表。

| 核心问题 | LangGraph 的解决方式 |
|---|---|
| 当前有哪些信息？ | State |
| 当前需要做什么？ | Node |
| 做完以后去哪里？ | Edge |
| 如何根据情况选择下一步？ | Conditional Edge |
| 如何更新已有信息？ | Reducer |
| 如何重复执行任务？ | Cycle |
| 如何保存任务进度？ | Checkpointer |
| 如何等待人工确认？ | Interrupt |
| 如何组织所有组件？ | StateGraph |
| 如何运行整个程序？ | compile + invoke |

用一个公式来概括普通的 Agent：

$$
\text{Agent}
=
\text{LLM}
+
\text{Tools}
+
\text{Memory}
+
\text{Control Logic}
$$

而 LangGraph 主要负责其中的状态管理和执行控制，并将模型、工具以及其他功能组织起来。

从你目前的学习经历来看，你已经学习了：

- Transformer 解决模型如何处理信息的问题。
- LLM API 解决程序如何调用模型的问题。
- ToolExecutor 解决模型如何使用外部工具的问题。
- ReAct 解决模型如何交替进行推理和行动的问题。
- **LangGraph 解决如何将上述能力组织成一个可控、可扩展、可持续运行的完整智能体系统的问题。**

这就是 Hugging Face 这一章节真正希望你建立起来的知识框架。

