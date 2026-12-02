# 基于 RAG 的多文档知识库问答系统

一个用 FastAPI + DeepSeek + BGE 构建的本地知识库问答系统：上传 TXT 文档，提问，系统检索相关段落，由大模型基于检索结果回答并给出出处。

**特点不在于功能多，而在于检索效果有可复现的评测数据支撑。**

---

## 目录

- [快速开始](#快速开始)
- [系统架构](#系统架构)
- [检索方案](#检索方案)
- [评测体系](#评测体系)
- [效果数据](#效果数据)
- [已知局限](#已知局限)
- [项目文件说明](#项目文件说明)

---

## 快速开始

### 环境要求

| 项目 | 版本 |
|---|---|
| Python | 3.12+ |
| 操作系统 | Windows / macOS / Linux 均可（开发在 Windows 11 上完成） |
| 硬件 | 纯 CPU 可运行；首次运行需下载约 1.2 GB 模型 |
| 网络 | 首次运行需要联网下载模型；调用 DeepSeek 需要联网 |

### 1. 安装依赖

```bash
pip install fastapi uvicorn python-multipart openai fastembed numpy
```

### 2. 配置 API Key

**不要把 Key 写进代码或命令行**，用环境变量：

```powershell
# PowerShell
$env:DEEPSEEK_API_KEY = "sk-xxxx"
```

```bash
# bash / zsh
export DEEPSEEK_API_KEY="sk-xxxx"
```

Key 在 https://platform.deepseek.com 获取。

### 3. 构建向量索引

```bash
python build_vector_index_para.py
```

首次运行会下载 `BAAI/bge-small-zh-v1.5`（约 100 MB），输出 `vector_index_para.npz` 和 `vector_metadata_para.json`。

> 知识库内容变更后必须重新执行这一步，否则检索到的还是旧索引。

### 4. 启动服务

项目提供两套界面，任选其一：

**方式 A：FastAPI + 原生网页（8000 端口）**

```bash
python -m uvicorn app:app --reload
```

打开 http://127.0.0.1:8000 使用网页界面，或访问 http://127.0.0.1:8000/docs 查看接口文档（可直接在线调试接口）。

**方式 B：Streamlit 聊天界面（8501 端口）**

```bash
streamlit run streamlit_app.py --server.port 8501
```

打开 http://127.0.0.1:8501。该界面基于 Streamlit，直接调用 `rag.answer_with_rag`，不经过 HTTP 层；提供多轮对话（`session_state`）、缓存命中率监控、参考来源折叠展示、示例问题按钮。

> 两种方式都需要在启动前设置 `DEEPSEEK_API_KEY` 环境变量（见第 2 步）。Streamlit 版不依赖 FastAPI 服务，可独立启动。

### 5. 使用

**两套界面都支持上传**，上传后会**自动重建向量索引**，无需再手动执行命令：

1. 在界面上传 TXT 文档（保存到 `uploads/`，单个不超过 5MB）
   - FastAPI 网页（8000）：页面上方有上传框，调用 `/upload` 接口
   - Streamlit（8501）：侧边栏「📤 上传知识库文档」，上传后自动重建
2. 等待索引重建完成（首次加载模型约需 10 秒）
3. 输入问题，获得回答与来源片段

> 为什么必须重建索引：关键词检索实时切分当前文档，能看到新文件；向量检索读的是构建时的静态快照 `vector_index_para.npz`，看不到新文件。不重建会导致两路结果不一致。`knowledge_updater.rebuild_index()` 会重建索引并清理运行中的内存缓存（`para_embedding_search.reload_index()` + `retrieval_cache.clear()`），保证新文档立即可检索。
>
> 如需手动重建，仍可执行 `python build_vector_index_para.py`。

---

## 系统架构

```
用户提问
   |
   v
[检索层]  段落切分(带章节前缀) --> 关键词 Top-15 + 向量 Top-15 --> 去重合并 --> 候选池
                                                                  |
                                                                  v
                                              cross-encoder 精排 (bge-reranker-base)
                                                                  |
                                                                  v
                                                              Top-5 证据
                                                                  |
                                                                  v
[生成层]  证据拼入 prompt --> DeepSeek-chat --> 回答 + 来源
```

| 组件 | 选型 | 说明 |
|---|---|---|
| Web 框架 | FastAPI + Uvicorn | `/upload` `/rag` `/chat` 三个接口 |
| 生成模型 | DeepSeek-chat | 通过 OpenAI SDK 调用 |
| 向量模型 | BAAI/bge-small-zh-v1.5 | 512 维，CPU 可跑 |
| 精排模型 | BAAI/bge-reranker-base | cross-encoder |
| 向量存储 | numpy 数组 + npz | 数据量小（153 段），不需要专用向量库 |
| 检索缓存 | 内存 LRU | 键含知识库内容指纹，自动失效 |

---

## 检索方案

### 切分

按**段落**切分（空行分段），而不是按固定字数硬切：

- 标题行单独成块；代码块合并；表格整块保留不拆
- 每段附带**所属章节**前缀，例如 `【阶段一：补齐 Python 基础】变量、字符串……`，解决“知识点罗列段看不出属于哪个阶段”的问题
- 超过 400 字才按句继续切

### 召回

关键词与向量**并行召回**，各取 Top-15，按 `(文件名, 片段编号)` 去重合并成候选池：

- 关键词：问题切词后与段落做词匹配（完整词 ×3 + 双字 ×1，阈值 3 分）
- 向量：`bge-small-zh-v1.5` 编码后算余弦相似度

两种方法擅长的题目不同：关键词擅长原词原句（Python、FastAPI），向量擅长语义相近但用词不同。

> 说明：早期实验过 RRF（倒数排名融合，`1/(60+rank)`）与交替合并（`hybrid_retrieval.py` 中保留），
> 线上最终采用"两路各 Top-15 去重合并 → cross-encoder 精排"，因为实测候选覆盖更全、延迟可控。

### 精排

把候选池中每段与问题**一起**送入 cross-encoder 打分，重新排序取 Top-5。

---

## 评测体系

### 为什么需要单独的评测

最早版本的评测结果是 Hit@2 = 0.8，但**这个分数是假的**：

- 向量索引的片段编号从 0 开始，检索代码却用了 `i + 1`
- 两套编号整体错位一位，评测分数是“错位恰好对齐”的产物
- 修正后真实分数跌到 **0.1**

### 评测单位：证据（evidence）

评测不直接用“第几个 chunk”作为答案单位，而是引入**证据单元**：

| 属性 | 说明 |
|---|---|
| 定义 | 一段完整的内容，长度以“能否独立回答问题”为准 |
| ID | `WG-000284` = 文档短名 + 原文起始位置，**与切分方式无关** |
| 数量 | 153 个 |
| 标注 | 每题标注哪些证据 `2=能直接回答` / `1=部分相关` / `0=不相关` |
| 分组 | 一个问题可以有多个要点（意图），Recall 按意图计算 |

### 指标口径

| 指标 | 定义 |
|---|---|
| Hit@K | Top-K 中至少有一个 level=2 证据 |
| Precision@K | Top-K 中 level=2 证据数 / K |
| Recall@K | 被覆盖的意图数 / 意图总数 |
| MRR@K | 第一个 level=2 证据的名次倒数 |

评测**不调用任何大模型**，完全可重复。

---

## 效果数据

> 测试集：**30 道题**（早期版本为 10 道，后扩展），2 份文档，153 个证据单元。样本量小，见已知局限。

### 检索方案演进（早期 10 题测试集）

| # | 改动 | Hit@3 | MRR@3 |
|---|---|---|---|
| 0 | 200 字硬切 + 关键词 | 0.300 | 0.250 |
| 1 | 改为段落切分 | 0.600 | 0.500 |
| 2 | 移除误加的文档标题前缀 | 0.700 | 0.500 |
| 3 | 关键词 + 向量混合召回 | 0.800 | 0.750 |
| 4 | 段落加章节前缀 | 0.800 | 0.750 |
| 5 | cross-encoder 精排（候选 Top-15） | **0.900** | **0.800** |

> **重要**：后来把测试集从 10 题扩展到 30 题，Hit@3 回落到 **0.800**。
> 0.9 是 10 题上的数字，0.8 是 30 题上的数字，两者口径不同，引用时务必注明测试集规模。

### 候选池深度实验

| 候选池 | Hit@3 | 平均检索耗时（本机 CPU） |
|---|---|---|
| Top-10 | 0.800 | 4.0 s |
| **Top-15（采用）** | **0.900** | **5.7 s** |
| Top-20 | 0.900 | 7.4 s |

### 缓存效果

| 场景 | 检索耗时 |
|---|---|
| 首次提问（未命中） | 约 5–13 s |
| 重复提问（命中缓存） | **约 3 ms** |

缓存只存检索结果，**DeepSeek 回答每次都重新生成**。

### 拒答测试

5 道知识库中无答案的问题（营业额、团队人数、服务器城市等）：**拒答率 100%**，无编造。
3 道有答案的对照问题：**正常作答率 100%**。

---

## 已知局限

这是本项目最重要的部分，也是最需要如实说明的部分。

| 局限 | 说明 |
|---|---|
| **测试集目前 30 道题** | 早期只有 10 道，一道题翻转即变化 0.1；扩到 30 道后 Hit@3 由 0.9 回落到 0.8，统计意义仍有限 |
| 每种意图只有一个问法 | 没有测“同义改写”下的鲁棒性 |
| Q02 只答一半 | 题目含“阶段”和“时间”两个要点，Top-3 只能覆盖一个 |
| **标题段抢占** | 正文前的引导句（“你需要掌握：”）精排得分高于后面的完整清单 |
| 延迟偏高 | 本机 CPU 约 5–13 s/次检索，波动受后台负载影响 |
| 只支持 TXT | 不支持 PDF / Word |
| 无权限控制 | 所有文档对所有人可见 |
| 无持久化缓存 | 重启后缓存清空 |

---

## 项目文件说明

### 核心代码

| 文件 | 作用 |
|---|---|
| `app.py` | FastAPI 应用：`/`、`/chat`、`/rag`、`/upload` |
| `rag.py` | RAG 主流程：`retrieve_chunks`（旧）、`answer_with_rag`（线上入口） |
| `rag_chunking.py` | 段落切分 + 标题/章节识别 |
| `para_embedding_search.py` | 段落向量检索 |
| `para_keyword_search.py` | 段落关键词检索 |
| `hybrid_retrieval.py` | 关键词 + 向量 RRF 融合 |
| `rerank.py` | cross-encoder 精排 |
| `two_stage_retrieval.py` | 两阶段检索：粗筛 + 精排 |
| `retrieval_cache.py` | 检索结果缓存 |
| `cached_retrieval.py` | 带缓存的检索入口 |

### 构建与评测

| 文件 | 作用 |
|---|---|
| `build_vector_index_para.py` | 构建段落向量索引 |
| `build_vector_index.py` | 构建 200 字硬切索引（对照用） |
| `retrieval_eval.py` | 统一评测框架（标注校验 + 指标计算） |
| `evaluate_evidence_2x2.py` | 证据口径 2×2 对照（切分 × 检索） |
| `test_cache.py` | 缓存验收测试（6 项） |
| `test_refusal.py` | 拒答测试（需 API Key） |

### 数据

| 文件 | 说明 |
|---|---|
| `evidence_units.json` | 153 个证据单元 |
| `_evlabels.json` | 证据级人工标注 |
| `test_questions.json` | 测试问题 |
| `hardcut_to_evidence.json` | 硬切片段到证据的映射（22/94 可映射） |
| `vector_index_para.npz` | 段落向量索引 |

### 文档

| 文件 | 说明 |
|---|---|
| `evidence_evaluation_report.md` | 证据口径评测报告 |
| `evaluation_report.md` | 检索评测报告 |
| `keyword_evaluation.md` | 关键词召回评测 |
| `paragraph_vs_hardcut_report.md` | 段落切分与硬切对比 |
| `embedding_evaluation_unified.md` | 向量检索统一评测 |
| `verification_report.md` | 结果校验报告 |