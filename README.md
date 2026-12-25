# 问渠 · rag-notes

把个人 Markdown 笔记变成「先翻资料、再作答」的开卷问答助手。**全本地运行，笔记不出本机。**

面向「问自己的笔记」设计：知识与日期解耦 —— 你在乎的是「我当时为什么这么定」，而不是「我上周二写了什么」。

## 特性

- **全本地**：Ollama 推理 + 本地嵌入 + Chroma 向量库，无任何云端调用
- **答案带出处**：每个结论标 `[n]`，末尾给出可点开的原文位置
- **诚实**：材料里没有就明说没有，不用模型自己的知识糊弄你
- **可成长**：新增笔记只索引新增的块（实测 1000+ 块时，新增一篇约 2 秒 vs 全量 1 分钟）
- **双层知识库**：知识层（一问即知）+ 原文层（切块溯源），两套数据都在本地

实测（作者个人测试语料：20 篇日记 + 术语词典 / 1070 块 / 25 题人工标注集，测试语料不随仓库分发）：**检索命中率 top-3 96%**（BM25 + 向量混合检索），MRR 0.847。仓库自带的 `resources/synth_corpus/` 是脱敏合成示例语料，只用于验证全链路。

## 架构

```
离线建库（双层）
  原文层  Markdown → 清洗切块 → embedding → Chroma[source_chunks]
  知识层  原文 → 逐字摘出要点 → 逐字保真校验 → embedding → Chroma[kb_entries]

在线问答
  问题 → 多路召回（原文层：向量 + BM25；知识层：向量）→ RRF 排名融合 → 拼 prompt → 生成 → 答案 + 原文出处
```

> 两层**在同一个排序空间里竞争**（融合重排）。分层拼接实测会把 top-3 命中率从 96% 打到 64% ——
> 详见 `NOTEBOOK/decisions/006`（该项目开发笔记，不在仓库内）。

## 快速开始（示例语料 · 最短路径）

依赖：Python 3.10+（实测 3.12）、本地 [Ollama](https://ollama.com)。首次需联网拉模型（约 3.3 GB）：

```bash
pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b   # 检索端（约 0.6 GB）
ollama pull qwen3.5:4b             # 生成端（约 2.7 GB）

python src/index.py                # 按默认配置用示例语料建库（→ data/chroma-example）
python src/cli.py "这些示例讲了什么？"   # 命令行问答，带原文出处
python src/web.py                  # 图形前台：浏览器打开 http://127.0.0.1:8765
```

默认配置指向 `resources/synth_corpus/` 的 3 篇脱敏合成通信语料（MIMO / 5G NR 帧结构 / OFDM），
只用于验证「建库 → 检索 → 带出处作答」全链路，不是作者的个人笔记。
报告里的量化实验数字来自作者自备的个人测试语料，不在本仓库内。

**详细说明见 [`docs/使用文档.md`](docs/使用文档.md)** —— 装环境、指向自己的笔记、怎么提问、常见问题。

## 配置：工具与语料解耦

语料目录、向量库、项目名、模型、服务地址与端口都在 `wenqu.config.json` 里；
不存在时用内置默认值，模板见 [`wenqu.config.example.json`](wenqu.config.example.json)；
命令行参数优先级高于配置文件（也可用环境变量 `WENQU_CONFIG` 指定另一份配置文件）。

| 键 | 默认 | 说明 |
|---|---|---|
| `corpus_dir` | `resources/synth_corpus` | 你的 Markdown 语料目录（或单个 `.md`） |
| `persist_dir` | `data/chroma-example` | 本地 Chroma 向量库目录 |
| `project` | `example` | `source_project` 项目代号（用于按项目过滤） |
| `model` | `qwen3.5:4b` | 生成模型（任意 Ollama 模型名） |
| `embed_model` | `qwen3-embedding:0.6b` | 嵌入模型（任意 Ollama 模型名） |
| `base_url` | `http://127.0.0.1:11434` | Ollama 服务地址 |
| `port` | `8765` | 图形前台端口 |

### 换成自己的笔记

```bash
cp wenqu.config.example.json wenqu.config.json
# 编辑 wenqu.config.json：
#   corpus_dir → 你的 Markdown 笔记目录
#   persist_dir → data/chroma
#   project → 你的项目名
python src/index.py                # 建库（加 --incremental 只索引新增/变更的块）
python src/cli.py "那个 bug 的根因是什么？"
python src/web.py
```

不改代码。换笔记只改配置，代码不绑定具体语料或模型。

### 换成自己的模型

模型名同样在 `wenqu.config.json` 里，先 `ollama pull <模型名>`，再改配置：

- 只换生成模型：改 `model`（任意 Ollama 模型名，如 `qwen3.5:2b`），不用重建向量库，重启 CLI 或前台即可；也可临时用 `python src/cli.py "问题" --model qwen3.5:2b`。
- 换嵌入模型：改 `embed_model`，并把 `persist_dir` 换成一个新目录后重新 `python src/index.py`。不同嵌入模型的向量空间不同，旧库不能直接混用。
- Ollama 不在本机默认端口：改 `base_url`（默认 `http://127.0.0.1:11434`）。

## 模型选型

| 位置 | 模型 | 体积 | 说明 |
|---|---|---|---|
| 检索 | `qwen3-embedding:0.6b` | 0.6 GB | 1024 维；query 侧需自拼 instruction 前缀 |
| 生成 | `qwen3.5:4b` | 2.7 GB | 默认；显存紧张退 `qwen3.5:2b`，但归纳质量明显下降 |

**模型许可与代码许可相互独立**：本项目代码 MIT；`qwen3.5` 为 Apache-2.0；
`qwen3-embedding` 为通义商用许可（非 Apache/MIT），商用前请自行确认条款。

## 隐私

笔记内容只在本机被切块、向量化、检索与生成；不接云端 API、不进任何 git 仓库与交付物。
唯一的「离开本机」动作是你自己复制答案。

## 仓库结构

```
src/        配置 / 切块 / 嵌入 / 索引 / 检索 / 问答编排 / CLI / 图形前台 / MCP
scripts/    入库冒烟、评测、私人痕迹检查、批量工具
tests/      125 项单元测试（离线可跑，不占显存）
resources/  脱敏合成示例语料（通信领域三篇，见 `resources/示例语料说明.md`）
docs/       使用文档 / 课程报告 / 项目设计文件
```

## 自检

```bash
python -m pytest -q                       # 单元测试
python scripts/smoke_example.py           # 端到端冒烟 + 畸形输入鲁棒性矩阵
python scripts/check_no_private_traces.py # 入库文件私人痕迹检查
```

## 许可证

MIT，见 [`LICENSE`](LICENSE)。模型许可见上方说明。

## 图形前台

本地单页问答界面（标准库实现、零新依赖）：墨绿侧栏显示状态与示例问题，右侧提问并查看带编号引用的回答与出处列表。

```bash
ollama serve          # 先起本地模型服务
python src/web.py     # 打开 http://127.0.0.1:8765
```

可选参数：`--port`、`--persist`（向量库目录）、`--model`、`--base-url`。
Ollama 或向量库未就绪时页面会直接显示原因，不会崩。
