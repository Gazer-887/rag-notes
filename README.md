# 问渠 · rag-notes

把个人 Markdown 笔记变成「先翻资料、再作答」的开卷问答助手。**全本地运行，笔记不出本机。**

面向「问自己的笔记」设计：知识与日期解耦 —— 你在乎的是「我当时为什么这么定」，而不是「我上周二写了什么」。

## 特性

- **全本地**：Ollama 推理 + 本地嵌入 + Chroma 向量库，无任何云端调用
- **答案带出处**：每个结论标 `[n]`，末尾给出可点开的原文位置
- **诚实**：材料里没有就明说没有，不用模型自己的知识糊弄你
- **可成长**：新增笔记只索引新增的块（实测 1000+ 块时，新增一篇约 2 秒 vs 全量 1 分钟）
- **双层知识库**：知识层（一问即知）+ 原文层（切块溯源），两套数据都在本地

实测（20 篇日记 + 术语词典 / 1070 块 / 25 题人工标注集）：**检索命中率 top-3 96%**（BM25 + 向量混合检索），MRR 0.847。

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

## 快速开始

```bash
pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b   # 检索端（约 0.6 GB）
ollama pull qwen3.5:4b             # 生成端（约 2.7 GB）

# 先用示例语料验证一遍（独立库路径，不会混进你自己的笔记）
python src/index.py resources/synth_corpus data/chroma-example --project example
python src/cli.py "这些示例讲了什么？" --persist data/chroma-example

# 换成你自己的笔记
python src/index.py ~/my-notes data/chroma --project 我的项目
python src/cli.py "那个 bug 的根因是什么？"
python src/cli.py -i                                    # 交互模式
```

**详细说明见 [`docs/使用文档.md`](docs/使用文档.md)** —— 装环境、指向自己的笔记、
怎么提问、常见问题。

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
src/        切块 / 嵌入 / 索引 / 检索 / 问答编排 / CLI
scripts/    入库冒烟、评测、私人痕迹检查、批量工具
tests/      125 项单元测试（离线可跑，不占显存）
resources/  合成示例语料（含通信领域三篇，不含任何私人内容）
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

平板二次元漫画风单页前台（黑白线稿、粗描边、漫画分格），标准库实现、零新依赖，
接同一套双层 RAG 后端：能提问、看带编号的回答和材料出处。

```bash
ollama serve          # 先起本地模型服务
python src/web.py     # 打开 http://127.0.0.1:8765
```

可选参数：`--port`、`--persist`（向量库目录）、`--model`、`--base-url`。
Ollama 或向量库未就绪时页面会直接显示原因，不会崩。
