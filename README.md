# HandAgent

> **站在开源 Harness 的肩膀上做项目，靠从零手搓极简底座练内功。**

`HandAgent` 是一个面向 Agent 工程能力的递进式实战项目：先脱离任何框架，用原生代码手搓最小闭环底座、摸透底层运行规律，再逐步迈向开源 Harness 魔改、评测体系（Eval）建设与垂直场景落地。

---

## 为什么做 HandAgent？

个人开发者在 Agent 时代最容易踩两个极端坑：

- **全套从零造轮子做落地项目**：80% 的精力会消耗在流式中断恢复、并发工具调度、沙箱隔离、会话持久化、多端协议适配等无差异工程底座上，难以卷过 DeepSeek Harness、OpenAI Codex harness 等开源大厂方案。
- **一开始只当“插件配置员”**：只写提示词、拼现成 Skill，看不见底层物理规律——不理解多轮对话后 KV Cache 命中率骤降、上下文压缩丢失关键细节、模型陷入工具报错死循环的本质原因，能力很快撞到天花板。

开源 Harness 已经造好了“发动机和底盘”，真正稀缺的能力是：**懂底层机械原理、能按复杂路况改装悬挂和刹车，并且能设计赛道测试把它开到极限。**

---

## 四层递进路线图

### 第一层：脱离框架，手搓极简“裸奔 Agent”底座（当前阶段）

不依赖任何 Agent 框架，只用最基础的模型 API，亲手跑通最小闭环，理解每一层抽象到底在防什么坑：

- [x] **L1 基础调用**（`L1_hello/`）：原生 HTTP 请求与 OpenAI SDK 调用
- [x] **L2 主循环（Agent Loop）**（`L2_loop/`）：`while` 工具调用闭环、Tool Schema 定义、基础 `bash` 工具执行与高危命令拦截
- [ ] **参数校验与报错自愈**：将可控异常结构化反馈给模型，让其自主修正重试
- [ ] **步数与 Token 预算熔断**：防止死循环与成本失控
- [ ] **手动上下文裁剪**：直面上下文膨胀、信息丢失与 KV Cache 命中问题

### 第二层：深入开源 Harness 源码，做“换零件”式二次开发

挑选扩展性优秀的开源底座（如“一切皆插件”的 DeepSeek Harness、OpenAI Codex harness），不止步于写业务 Skill，而是重写最核心的默认模块，锤炼 Harness 架构驾驭能力：

- [ ] **领域感知上下文压缩插件**：告别一刀切摘要，强制保留关键证据、约束条件与中间结论，仅折叠冗长的原始工具输出
- [ ] **确定性风控中间件**：在工具执行链路上拦截高危写操作，实现独立权限校验、参数二次核验、挂起等待人工审批及现场恢复

### 第三层：从“跑通 Demo”转向评测（Eval）与轨迹观测

业余玩家与专业 Agent 工程师的分水岭在于是否具备评测闭环：

- [ ] **构建刁钻测试集**：准备 30～50 个真实边界用例（脏数据、工具超时、信息缺失、恶意注入等）
- [ ] **全量轨迹观测（Trajectory）**：记录每次完整调用轨迹、失败归因、耗时与 Token 成本
- [ ] **回归评测机制**：每次修改 Skill 规则、切换模型或调整压缩策略，均用客观指标量化收益

### 第四层：打穿高壁垒垂直场景

避开通用写代码、搜资料、写周报等头部红海，聚焦环境复杂、容错率低、上下文高度专有的垂直问题（如私有数据对接、高噪长文本/日志分析、严格行业 SOP 与审计规范），沉淀差异化工程功力：

- **确定性代码** + **高信噪比 Tool 接口** + **模块化 Skill** + **防呆护栏**

---

## 目录结构

```text
HandAgent/
├── L1_hello/
│   ├── hello_request.py   # 原生 requests 调用 Chat Completions API
│   └── hello_openai.py    # 使用 OpenAI Python SDK 调用模型
├── L2_loop/
│   └── agentLoop.py       # 极简 Agent Loop（OpenAI 工具调用 + bash 执行）
├── .env                   # 本地环境变量配置（不提交至 Git）
└── README.md
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install openai requests python-dotenv
```

### 2. 配置环境变量

在项目根目录创建 `.env` 文件：

```env
AGNES_API_KEY=your_api_key_here
# 可选配置（不填则使用默认值）
# AGNES_BASE_URL=https://api.agnes-ai.cn/v1
# MODEL_ID=agnes-3.0-flash
```

### 3. 运行示例

```bash
# L1: 基础模型调用
python L1_hello/hello_request.py
python L1_hello/hello_openai.py

# L2: 交互式极简 Agent Loop
python L2_loop/agentLoop.py
```
