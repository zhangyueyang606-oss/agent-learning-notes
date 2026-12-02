# Agent 从零到专家 · 学习与 GitHub 笔记指南

> 适合：学过一点 Python、对 Agent 基本没了解、目标是成为 Agent 专家的人。
> 用法：这份文件可以直接放进你的 GitHub 笔记仓库当 `README.md`，也可以按章节拆成多篇笔记。

## 目录

- [第一部分：五阶段学习路线](#第一部分五阶段学习路线)
- [第二部分：学习资源总清单](#第二部分学习资源总清单)
- [第三部分：Markdown 语法完全手册](#第三部分markdown-语法完全手册)
- [第四部分：GitHub 完全上手（Windows）](#第四部分github-完全上手windows)
- [第五部分：把这份指南放进你的仓库](#第五部分把这份指南放进你的仓库)

---

## 第一部分：五阶段学习路线

核心原则：**先理解不变的原理，再碰会变的框架**。框架 API 每年都在变，真正不过时的是"模型 → 工具 → 观察"的循环和设计模式。

### 阶段 1 概念入门（约 1 周）

- **目标**：能用自己的话解释"Agent 是什么"、什么时候该用 Agent、什么时候不该用。
- **学什么**：Agent = 模型 + 工具 + 循环；模型决定下一步做什么，工具去执行，结果再喂回模型，直到任务完成。
- **资源**：
  - Hugging Face AI Agents 课程 Unit 1（免费，中文）：https://huggingface.co/learn/agents-course/zh-CN/unit0/introduction
  - 微软 AI Agents for Beginners 前几课（中文，开源）：https://learn.microsoft.com/zh-cn/shows/ai-agents-for-beginners/
- **练习**：看完用一句话写下"Agent 和普通聊天机器人有什么区别"。
- **验收**：不看资料能画出那个循环。

### 阶段 2 手写循环（约 1 周，最关键）

- **目标**：不用任何框架，自己写出一个能调用工具的 agent。
- **学什么**：调模型 API → 解析它想调用的工具 → 执行工具 → 把结果拼回对话 → 再调模型，循环。
- **练习素材**：用两个简单工具（计算器 + 搜索，或查天气 + 查时间），手写 50 行左右的 Python 循环。
- **资源**：吴恩达 Agentic AI 课程理解四大模式（反思 / 工具 / 规划 / 多 agent）：https://www.deeplearning.ai（可免费旁听）
- **验收**：你的小程序能回答"北京现在几度"这类需要调工具的问题。
- **提醒**：这一步是"理解从哪来"的地方，千万别跳过直接上框架。

### 阶段 3 框架实战（约 2–3 周）

- **目标**：读懂一个框架的源码，独立写出一个 agents 工作流。
- **顺序建议**：
  1. `huggingface/smolagents` —— 约千行代码，代码即行动，最适合读源码入门
  2. `langchain-ai/langgraph` —— 图结构编排、有状态工作流，工业界主流
  3. 选一个深入：`crewAIInc/crewAI`（角色扮演式多 agent）或 `openai/openai-agents-python`（官方 SDK）
- **练习素材**：Hugging Face 课程第 2 单元的 notebook、微软课程每课的 runnable code、LangChain Academy 的 Intro to LangGraph（免费约 6 小时）：https://academy.langchain.com
- **验收**：用框架重写你阶段 2 手写的那个 agent，对比两种写法的差异。

### 阶段 4 进阶主题（持续推进）

按你的兴趣和工作需要挑着学：

| 主题 | 资源 / 仓库 | 说明 |
|------|-------------|------|
| 长期记忆 | `mem0ai/mem0`、`letta-ai/letta` | 让 agent 跨会话记住事情 |
| MCP | Hugging Face MCP 课（免费证书）、Anthropic Academy 的 Introduction to MCP、`modelcontextprotocol/servers` | 你已经在用 MCP 了，这块对你最容易上手 |
| 评估与可观测 | LangSmith、DeepLearning.AI 的 Evaluating Agentic Applications | 学会"科学地判断 agent 好不好"，而不是凭感觉 |
| 多 agent | `microsoft/autogen`、`crewAIInc/crewAI` | 多个 agent 分工协作 |
| 浏览器自动化 | `browser-use/browser-use` | 让 AI 操作网页 |
| 综合冲刺 | Google & Kaggle 5-Day AI Agents Intensive（免费 codelabs） | 短期集中训练 |
| 框架大全 | `GrigK/awesome-ai-agents-frameworks`（有中文 README） | 查漏补缺用 |

### 阶段 5 作品集（长期）

- 把你走在最前面的实际工作变成作品：比如把月度绩效核算 / 取数脚本做成一个带知识库的"取数 agent"，写清设计思路发到 GitHub。
- 这比任何证书都更能证明你是 Agent 专家——它有真实业务场景、有你的判断、有可运行代码。
- 持续给开源项目提 issue、改文档、发 PR，是从"使用者"变成"贡献者"的分水岭。

---

## 第二部分：学习资源总清单

### 免费课程平台

| 平台 | 链接 | 特点 |
|------|------|------|
| Hugging Face Learn | https://huggingface.co/learn/agents-course/zh-CN/unit0/introduction | 首推，免费且免费证书，中文，先讲原理再讲框架 |
| 微软 Learn | https://learn.microsoft.com/zh-cn/shows/ai-agents-for-beginners/ | 18 课，开源，50+ 语言，适合纯新手 |
| DeepLearning.AI | https://www.deeplearning.ai | 吴恩达讲设计模式，可旁听免费 |
| LangChain Academy | https://academy.langchain.com | LangChain / LangGraph 官方课 |
| Kaggle | https://www.kaggle.com/learn | Google 5-Day AI Agents 免费 codelabs |
| Anthropic Academy | 搜索 "Anthropic Academy" | Claude、MCP、Agent Skills，免费 |

### GitHub 仓库（在 github.com 搜仓库名即可）

| 仓库 | 用途 |
|------|------|
| `microsoft/ai-agents-for-beginners` | 微软课程的所有代码 |
| `huggingface/smolagents` | 千行代码的极简 agent 库，读源码首选 |
| `langchain-ai/langgraph` | 有状态、图结构的工作流框架 |
| `crewAIInc/crewAI` | 角色扮演式多 agent |
| `openai/openai-agents-python` | OpenAI 官方 SDK |
| `google/adk-python` | 谷歌代码优先工具链，含评估部署 |
| `pydantic/pydantic-ai` | 类型安全、结构化输出 |
| `GrigK/awesome-ai-agents-frameworks` | 框架大全，中文 README |
| `mem0ai/mem0` | 记忆层 |
| `browser-use/browser-use` | 浏览器自动化 |
| `modelcontextprotocol/servers` | MCP 服务器示例 |

> 提醒：网上很多 2024–2025 年的 agent 教程已经过时（工具名、API 都变了）。学的时候看发布日期，优先看官方文档和 2026 年的内容。框架 API 会变，但第一部分讲的原理和设计模式不会变。

---

## 第三部分：Markdown 语法完全手册

Markdown 是一种"用纯文本写格式"的语言，GitHub 的 README、笔记、issue 全用它。核心思想：你写的是普通文字，加几个简单符号，GitHub 自动渲染成排版好的网页。

### 3.1 标题

用井号开头，井号数量代表级别，井号后要空一格。

```markdown
# 一级标题（最大，页面主标题）
## 二级标题
### 三级标题
#### 四级标题
```

一个笔记文件里通常只有一个一级标题，其余用二级、三级。

### 3.2 段落与换行

- 直接写文字就是段落。
- 段落之间**空一行**，渲染后才分开。
- 想在一个段落里强制换行，在行尾加两个空格，或者空一行。

```markdown
这是第一段。

这是第二段，中间空了一行。

这是第三行，行尾加两个空格后换行  
这一行会紧接上一行。
```

### 3.3 强调（粗体、斜体）

```markdown
**这是粗体**

*这是斜体*

***这是粗体加斜体***
```

写法：用两个星号包住是粗体，一个星号是斜体，三个是两者都有。

### 3.4 列表

无序列表用减号或星号，有序列表用数字加点。

```markdown
- 苹果
- 香蕉
- 橙子

1. 第一步
2. 第二步
3. 第三步

- 父项
  - 子项（前面空两格）
  - 子项
```

任务列表（特别适合做学习打卡）：

```markdown
- [ ] 看完 Hugging Face Unit 1
- [x] 手写第一个 agent 循环
- [ ] 读完 smolagents 源码
```

渲染后 `[ ]` 是空勾选框，`[x]` 是打勾的框，可以直接点。

### 3.5 链接

```markdown
[链接显示的文字](https://example.com)
```

例如：`[Hugging Face 课程](https://huggingface.co/learn/agents-course/zh-CN/unit0/introduction)` 渲染后是可点击的文字。

### 3.6 图片

```markdown
![图片说明](图片地址)
```

和链接的区别是前面多一个感叹号。图片可以是网络地址，也可以是仓库里的相对路径，例如 `![架构图](images/arch.png)`。

### 3.7 代码

行内代码用反引号包住：

```markdown
安装命令是 `pip install smolagents`。
```

代码块用三个反引号包住，可以标明语言获得高亮：

````markdown
```python
def agent_loop(question):
    answer = model(question)
    return answer
```
````

> 注意：如果你想在笔记里展示"三个反引号"本身（比如写这份教程），外面要用四个反引号包裹，就像上面这段一样。

### 3.8 引用

用大于号开头，常用于强调重点或引用别人：

```markdown
> 这是引用内容。
> 可以连续写多行。
```

### 3.9 表格

用竖线分列，第二行用减号分隔表头和正文：

```markdown
| 阶段 | 时长 | 重点 |
|------|------|------|
| 概念入门 | 1 周 | 循环原理 |
| 手写循环 | 1 周 | 不用框架 |
| 框架实战 | 2-3 周 | smolagents |
```

冒号可以控制对齐：`:---` 左对齐、`:---:` 居中、`---:` 右对齐。

### 3.10 分割线

三个以上的减号或星号：

```markdown
---
```

### 3.11 转义与特殊字符

想显示井号、星号本身而不是当语法用，在前面加反斜杠：

```markdown
\# 这不是标题，是普通文字
\* 这不是斜体
```

### 3.12 一个完整的笔记示例

把上面这些组合起来就是这样：

```markdown
# 第 2 课：手写 agent 循环

> 核心：模型决定动作，工具执行动作，结果喂回模型。

## 我的实现步骤

1. 调模型 API，让它输出要调用的工具
2. 解析工具名和参数
3. 执行工具函数
4. 把结果拼回消息，回到第 1 步

## 踩过的坑

- [x] 忘了 `import json`
- [ ] 工具返回值没转成字符串，模型读不懂

参考：[吴恩达课程](https://www.deeplearning.ai)
```

---

## 第四部分：GitHub 完全上手（Windows）

GitHub 的本质：**带版本历史的网盘 + 个人展示墙**。它有三个用处：存笔记不怕丢、随时看到改动历史、把作品展示给全世界。

### 4.1 第 0 步：准备

1. 打开 https://github.com 注册账号。用户名建议用英文（例如 `banyue-notes`），以后会显示在个人主页链接里。
2. 验证邮箱。
3. **先不要装软件**——网页版就能完成前两步，别被命令行吓住。

### 4.2 第 1 步：网页上创建第一个仓库

1. 右上角点「+」→「New repository」。
2. Repository name 填 `agent-learning-notes`（以后改名麻烦，想好再填）。
3. Description 填"我的 Agent 学习笔记"。
4. 可见性选 **Private**（私密，先不公开）或 Public（公开，可当作品集）。
5. **勾选 "Add a README file"** —— 会自动生成一个首页文件。
6. 点 Create repository。

### 4.3 第 2 步：用网页写第一篇笔记（立刻见效）

1. 在仓库页面点「Add file」→「Create new file」。
2. 文件名填 `01-概念/Agent是什么.md`（斜杠会自动建成文件夹）。
3. 用上一部分的 Markdown 语法写内容。
4. 页面底部 Commit message 填"第一篇笔记"，点 **Commit new file**。

到这里你已经完成了一次完整的 Git 提交。以后每次修改文件都要填一句说明再提交，这是好习惯。

### 4.4 第 3 步：本地化（想离线写、批量传时再做）

本地化的意思是：把仓库的文件复制到你电脑上，用本地编辑器写，再同步回 GitHub。有两种方式，推荐先用图形界面。

**方式 A：GitHub Desktop（新手首选）**

1. 下载安装 GitHub Desktop：https://desktop.github.com，用你的账号登录。
2. 在 Desktop 里点 File → Clone repository，选中 `agent-learning-notes`，选一个本地文件夹（例如 `D:\github\agent-learning-notes`）。
3. 本地打开这个文件夹，用 VS Code 或记事本编辑笔记。
4. 回到 Desktop，你会看到左侧列出了改动的文件：
   - 在左下角填一句说明（Summary），例如"第 3 课笔记"
   - 点 **Commit to main**（提交到本地历史）
   - 点右上角 **Push origin**（推送到 GitHub）
5. 去网页刷新仓库，文件就更新了。

**方式 B：命令行（熟悉之后再用）**

1. 下载安装 Git：https://git-scm.com/download/win，一路默认下一步。
2. 在你想放笔记的文件夹里，右键"Open Git Bash here"。
3. 克隆仓库：
   ```bash
   git clone https://github.com/你的用户名/agent-learning-notes.git
   ```
4. 进入目录：
   ```bash
   cd agent-learning-notes
   ```
5. 每次写完笔记，执行四步循环：
   ```bash
   git add .                       # 暂存所有改动
   git commit -m "第3课笔记"        # 提交快照，引号里写说明
   git push                        # 推送到 GitHub
   ```
6. 在别的电脑改过之后，本地先拉取再写：
   ```bash
   git pull
   ```

**四步循环的含义**：本地写文件 → `git add`（暂存）→ `git commit`（存一个快照，带说明）→ `git push`（同步到云端）。每天循环，笔记永不丢，而且能看到每一次改了什么。

### 4.5 第 4 步：分支与 Pull Request（进阶，不急）

- **分支（branch）**：想大改笔记又怕弄乱主线时，建个分支试验，好了再合并。Desktop 里点 Current branch → New branch 即可。
- **Pull Request（PR）**：把分支的改动申请合并到主分支，可以逐条看改动、讨论后再合并。
- **Fork**：想给别人的开源项目贡献代码时，先"叉"一份到自己账号，改完发 PR。
- 官方互动教程（强烈推荐做完）：https://docs.github.com/zh/get-started/quickstart/hello-world —— 全程网页操作，半小时带你走完分支、提交、PR。

### 4.6 笔记仓库的建议结构

```text
agent-learning-notes/
├── README.md              # 首页：学习路线、进度打卡、资料链接
├── 01-概念/                # 每课一份笔记
├── 02-手写循环/
├── 03-框架实战/
├── 04-进阶主题/
├── 05-项目作品/            # 你的完整 agent 项目
└── resources.md            # 收集的好链接
```

每学完一课就提交一次，commit message 写清"第 X 课：学到了什么"。半年后这就是你的能力档案，面试、晋升都能直接拿出来。

### 4.7 新手常踩的坑

- **别写公司真实数据、账号密码**：哪怕仓库是 Private 也别赌，凭证一律放本地 `.env`，笔记里只写路径不写值。
- **改完要 commit + push**：只改本地文件不推送，网页上永远看不到。
- **文件名用编号开头**：`01-xxx.md` 这样排序清楚，别用一堆"新建文档(3)"。
- **不要直接改别人的仓库**：先 Fork，再 clone 自己的那份。
- **push 报错先看提示**：多数是没登录、网络问题、或别人改过同一文件（先 `git pull`）。

---

## 第五部分：把这份指南放进你的仓库

1. 按第四部分建好 `agent-learning-notes` 仓库。
2. 把这份文件重命名为 `README.md`，上传到仓库根目录（网页版 Add file → Upload files，或本地复制后 push）。
3. 在 README 里把"阶段进度"用任务列表标出来，每学完一项就勾一个，形成打卡。
4. 之后每篇笔记用第三部分的语法写，用第四部分的四步循环提交。

坚持三个月，你会同时拥有：清晰的知识体系、一个能展示的 GitHub 仓库、以及从使用者到贡献者的起点。

