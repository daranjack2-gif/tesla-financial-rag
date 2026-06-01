# Tesla Financial RAG

基于 RAG（检索增强生成）的 Tesla SEC 财报智能问答系统。用户用中文提问，系统自动拆解为英文子问题，通过向量语义 + BM25 关键词混合检索在对应年份/文档的 chunk 中召回相关内容，由 DeepSeek-v4-pro 生成带原文引用和深度分析的结构化中文回答。

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 处理 SEC HTML 文件，生成 chunks
python src/pipeline.py

# 3. 启动 ChromaDB 并构建向量索引
python src/run_server.py
python src/index_pipeline.py

# 4. 启动 Web UI
streamlit run src/streamlit_app.py
```

环境变量：`DEEPSEEK_API_KEY`、`DEEPSEEK_API_BASE`。

---

## 界面展示

<div align="center">
  <img src="assets/屏幕截图%202026-06-01%20160227.png" width="700" alt="Streamlit 问答界面">
  <img src="assets/屏幕截图%202026-06-01%20160527.png" width="700" alt="问答结果">
  <img src="assets/屏幕截图%202026-06-01%20160549.png" width="700" alt="检索详情">
  <img src="assets/屏幕截图%202026-06-01%20160602.png" width="700" alt="子问题分解">
  <img src="assets/屏幕截图%202026-06-01%20160612.png" width="700" alt="引用来源">
  <img src="assets/屏幕截图%202026-06-01%20160623.png" width="700" alt="深度分析">
  <img src="assets/屏幕截图%202026-06-01%20160649.png" width="700" alt="检索片段">
  <img src="assets/屏幕截图%202026-06-01%20160703.png" width="700" alt="Debug 信息">
</div>

---

## 数据概览

共处理 **22 份 SEC 文件**，生成 **1490 个语义 chunk**，覆盖 2020–2026 年，均为 HTML 经 sec2md 解析。

| 年份 | 10-K | Q1 | Q2 | Q3 | 小计 |
|------|------|----|----|----|------|
| 2020 | 51 | — | — | — | 51 |
| 2021 | 155 | 59 | 61 | 60 | 335 |
| 2022 | 63 | 59 | 60 | 63 | 245 |
| 2023 | 131 | 41 | 43 | 47 | 262 |
| 2024 | 135 | 45 | 48 | 50 | 278 |
| 2025 | 131 | 44 | 45 | 50 | 270 |
| 2026 | — | 49 | — | — | 49 |

注意事项：

- 无 Q4 数据（10-K 年报替代了 Q4，符合 SEC 规定）
- 2020 年仅 10-K、2026 年仅 Q1，这两个年份的覆盖不完整
- 2022 年 10-K（63 chunks）数据源可能来自旧 .md 解析路径，建议重新用 `python src/pipeline.py --file data/tsla-2022-10K.html` 处理

---

## 系统设计抉择

### 数据处理：HTML → sec2md → 语义分段 → 结构化 chunk

**为什么选 sec2md**：手写 BS4 解析器无法正确处理 colspan/rowspan（多列表格只剩 1 列）、XBRL `<ix:continuation>` 续接（长段落断裂）、绝对定位元素重复提取。sec2md 的 Parser 解决了这三个问题。使用 `get_pages(include_elements=False)` 获取 markdown 后用自定义分类器（而非 sec2md 内置 element_builder）构建元素，避免法律附录被合并为巨型 element。

**SectionDetector**：通过正则匹配 PART/ITEM 头部构建四层树（root → PART → ITEM → subsection）。10-K 按 ITEM 1–4/5–9/10–14/15–16 自动推断 PART，10-Q 按 ITEM 6 截断 exhibit。子标题检测使用 8 信号启发式判断（长度、句末标点、句子开头词、动词模式、条目编号等）。

**SemanticChunker**：以 subsection 节点为分块单元，MAX_CHUNK_TOKENS=4096，表格保持原子不拆分，超大非表格元素按句号边界切分，<50 token 的 chunk 合并到前一个。

三级垃圾过滤：HTML 碎片（`_is_html_junk`）→ 二进制编码（`_is_garbled_text`）→ Exhibit 截断（`_is_exhibits_item`）。

### 检索：按 (年份, 类型) 分片 + Hybrid RRF 融合

**独立工具**：每对 `(year, doc_type)` 生成一个 QueryEngineTool（如 `tesla_2024_10k`），确保子问题可精确路由到特定年份的文档。全局索引无法做到这一点。

**混合检索**：每个工具内部使用 `QueryFusionRetriever`，将 ChromaDB 向量检索（BGE-small-en-v1.5，语义匹配）和 BM25 关键词检索（精确匹配数字/术语）通过 RRF（k=60）融合。财务查询需要两者兼顾——搜索 "Ride-hailing" 时向量能找回 "robotaxi"，BM25 确保字面匹配不丢失。

**跨语言**：中文问题 → 英文子问题 → 英文检索 → 中文答案（而非先翻译文档）。翻译 20+ 份 SEC 文件会丢失财务细节和数字精确性。

**Embedding**：BAAI/bge-small-en-v1.5，本地 CPU 部署，MTEB 评分 63.0，与 OpenAI text-embedding-3-small（62.3）相当，零成本零延迟。

### 生成：DeepSeek-v4-pro + SubQuestionQueryEngine

**LLM 选择**：DeepSeek-v4-pro，128K 上下文，中文能力强，OpenAI 兼容 API，成本约 ¥0.5/M tokens。

**问题分解**：复杂跨年份/跨文档问题由 SubQuestionQueryEngine 自动拆解为多个英文子问题，每个子问题只检索一个来源。分解后答案的年份归属清晰，避免了单轮跨文档检索混合内容导致的归因错误。

**三段式输出**：来源（chunk 元数据）→ 英文原文（精确引用，不改写）→ 深度分析（中文）。每条分析可追溯原文，防止幻觉。

**Debug 回调**：`DebugCallback` 捕获 SUB_QUESTION 和 RETRIEVE 事件，Streamlit UI 可展示检索片段、相似度分数、子问题分解表格。

详细设计文档见 [系统设计抉择.md](系统设计抉择.md)。

---

## 测试集与结果摘要

10 道复合分析题，覆盖跨期对比、数值计算、跨文档追踪、归因分析、事实查证等场景。

| 题号 | 测试主题 | 结果 | 主要问题 |
|------|---------|------|---------|
| 1 | 跨期 CapEx 预测对比（2023Q2 vs 2024Q2） | **失败** | sec2md 空格保留不完整导致文本黏连（`10.00billionin2024`），模型生成幻觉数字"117.00" |
| 2 | 研发 + 管理费用加总计算（2024Q2） | 部分成功 | 计算和数值 100% 正确，但 HTML→MD 时表格被压缩展平，引文可读性下降 |
| 3 | 毛利率提取 + 交付量下降归因（2024Q1） | 部分成功 | 18.5% 毛利率和归因提取精准，但表格压平导致时间列头（2024/2023）丢失 |
| 4 | 三年存货追踪（2023Q1→2024Q1→2025Q3） | 部分成功 | 三期存货总额正确，但前端 `text[:1000]` 截断导致明细数据在引用中不可见 |
| 5 | 监管积分收入及暴增归因（2024Q2） | **成功** | 数据精准，对传统车企缩减 BEV 计划等商业逻辑拆解深刻 |
| 6 | Robotaxi 战略跨年演进（2022-2024 10-K） | **失败** | 元数据归属错误（ITEM 1 错标为 ITEM 1A），外部发布会记忆缝合进 10-K 分析 |
| 7 | 汽车 vs 能源收入绝对增长计算（2022-2024） | **失败** | 跨表口径不一致（主表 vs Note 17），158% 增幅与 288 毛利融合成"158288 百万" |
| 8 | ASP 下行压力三个不利因素归因（2023 10-K） | 部分成功 | 三大因素提取正确，但分析阶段越界引入成本端数据，30% vs 31% 混淆 |
| 9 | GAAP 净利润剧烈下滑的非经营原因（2024） | **成功** | 多路检索完备，准确抓取"释放美国递延所得税资产估值备抵"核心诱因，68.38 亿美元量化拆解 |
| 10 | Cybercab 官方发售价格查证（2024 10-K） | **成功** | 检索定位精准，成功通过"无此信息"的防幻觉边界，结论结合合规披露逻辑严密 |

**汇总**：3 成功 / 4 部分成功 / 3 失败

---

## 失败案例深度剖析

5 个典型失败/部分成功案例（题 1、6、7、4、8）的详细分析见 [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)，每例包含失败表现、溯源排查、根本原因和具体改进方案。
