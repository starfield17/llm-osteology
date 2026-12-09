# LLM Osteology · 大语言模型骨相学

> **剥开词汇与修辞的皮肉，把前沿大模型的句法习惯、概率直觉与跨语言骨架照进同一张 X 光片。**

*Read the [English version](README.md) · 双语专著 PDF：[English PDF](paper/llm_osteology_en.pdf) · [简体中文 PDF](paper/llm_osteology_zh.pdf) · 姊妹供应链与治理专著：[`llm-political-economy`](https://github.com/starfield17/llm-political-economy)。*

![Study 2 中文第 42 层风格几何图谱](figures/study2_zh_atlas.png)

## 一场从比赛支线长出来的解剖实验

这个项目一开始根本没打算写成正经研究。它原本只是我们在打一场 18 模型盲测识别赛（`name-that-llm`）时顺手开出来的支线：训练表面文本分类器的时候，我们老是疑惑——为什么把题目关键词全擦掉以后，`glm-5.3` 和 `claude` 家族还是像双胞胎一样互相认错？

于是我们一层一层往下剥：先删实词只留字符与标点习惯（Stage 0b），再删词形只留纯依存句法（Stage 1A），最后请出冻结的 4B 开源小模型当作“旁观者”，只看它读每个 token 时的惊奇度与结构位置预期残差（Stage 1B）。结果三座大陆不但没有化开，反而越照越清晰：Gemini 死死缩成一座高墙孤岛（Stage 3B-1b 保留率 `97.5%`），GLM 不断流向 Claude，而 GPT、Kimi 和 Qwen 挤在第三块陆地上。

直到我们想拿一组本地调 API 生成的 `qwen3.8-max` 当“阳性对照”验证一下这套分类器时，一脚踩进了方法论大坑：明明是官方列表里有的同款模型，按重构题目采样扔进 Study 1 流水线后，它离官方本尊竟然飞出了 `1.433` 的余弦距离，在 18 个模型里排第 12，路由命中率只有 `1.3%–2.7%`。不是模型换了人，而是**隐藏的文风包装、语域提示和长度约束**把整张坐标系掀翻了。

这次翻车逼着我们把整个工程拆成**两间彻底隔离的实验室**：

- **Room A（Study 1）**：完整封存 18 模型、2,699 段竞赛盲测文本与双 4B 裁判的特征证据；
- **Room B（Study 2）**：重起炉灶，**16 个前沿模型 × 150 道对称中英双语题（覆盖说明、文学、议论、叙事 4 类体裁）= 4,800 篇可控短文**，请出刻意将 Gemini 排除在作者名单之外的中立单裁判 **`google/gemma-4-E4B`**，一口气抽出 7 组隐藏层视图与可逆单 token 机会残差。

而在收数据的路上，真实世界托管 API 里的各种“野怪”又把项目推成了半部端到端取证录：`gpt-5.6-terra` 同一模型 ID 下居然隐蔽劈出两套差了四千多提示词 token 的网关通道；`glm-5.3` 有 30 篇中文撞上 2,048 思考总上限只吐出 1–4 个汉字；`grok-4.7` 在中文表层特征里掉到 `5.0%` 却在第 42 层被捞回 `49.6%`；14 个模型中英几何高度合一，偏偏 `deepseek-v4.1-flash` 和 `qwen4-max` 在跨语言轨道上撕开了口子。

---

## 六篇联载专题文章（`docs/zh/`）

为了不让长篇流水账挤爆入口页，我们把完整故事、审计证据与留给后来者的开放路线拆成了六篇互相咬合的专题（每篇都配有镜像英文版）：

1. **[01 · 意外的起点：从 `name-that-llm` 支线扒出的三座大陆（含「Gemini 孤岛」专节）](docs/zh/01_origin_and_three_islands.md)**
   这只研究猫头最初是怎么从比赛支线跑偏出来的？为什么词都被扒光了还是 `94.5%` 落在同一座岛内？以及最让我们着迷的**「Gemini 孤岛」现象**——它高墙深院到连一个跨岛最近邻都没有，也正是它亲手把 Gemini 送出了 Study 2 的选手席，只留下表亲 `Gemma-4-E4B` 坐上中立裁判台。
2. **[02 · 桥梁：为什么必须拆成两套判定体系，以及它们怎么接起来](docs/zh/02_the_bridge.md)**
   详述 `qwen3.8-max` 阳性对照翻车记、Room A 与 Room B 在特征工程与裁判协议上的根本分歧、50 题双语小试的过渡作用，以及靠 **6 个共享锚点**跑完精确 720 次置换的 Mantel 检验后，那个诚实而锋利的零结果（`r = +0.154, p = 0.701`）。
3. **[03 · 层深分化与跨语言骨架](docs/zh/03_bilingual_skeleton.md)**
   Study 2 的核心解剖发现：为什么中层 `L21` 最分得出具体是谁（英文 `57.67%` / 中文 `51.67%` 16 分类平衡准确率），而顶层 `L42` 反而悄悄抹平语种差异、把中英文几何对齐到 **`r = +0.8452`**？看 `ZH → EN` 跨语言零样本识别如何冲上 `41.63%`（随机基线的 6.7 倍），又如何在四种体裁间保住 `+0.891 / +0.924` 的同构骨架。
4. **[04 · 真实 API 破案现场：双通道网关、表层崩塌与双语漂移](docs/zh/04_wild_api_forensics.md)**
   端上四起一线的模型侦探案：`gpt-5.6-terra` 4,400+ token 的双通道天然对照实验、`grok-4.7-build` 固定上游提示下的深层招魂、`glm-5.3` 思考预算截断对表层分类器的欺骗，以及唯二在中英文里长相分裂的 `deepseek-v4.1-flash` 与 `qwen4-max`（并聊聊“语言条件化护栏”在其中的可能位置与边界）。
5. **[05 · 2026 时间线、数据与算力供应链，以及骨相学的双向边界](docs/zh/05_chronology_and_limits.md)**
   把 2026 年模型发布日历、一手威胁情报披露与 `L42` 邻近度对照铺开，正面补齐单靠文风的**双向不可辨识**（既防假阳性，也点破领域隔离与风格洗白带来的假阴性），并概括宏观**宽基供应链 Beta** 机制（完整 61 条一手账册、算力走私同构与治理分析已独立成册于姊妹仓库 [`llm-political-economy`](https://github.com/starfield17/llm-political-economy)）。
6. **[06 · 留在书页空白处的批注：从骨相学走向谱系与机制（给后来者的路线图）](docs/zh/06_margin_notes_toward_phylogenetics.md)**
   坦诚拆解为什么生物谱系学不能直接照搬到 LLM（水平基因转移、表观封装漂移与不可辨识性墙），并留下**五条真正可证伪的突破路线**（开源已知真值 `Base × Teacher` 2×2 因果定标、`Lab vs. Era` 跨三年拉力赛、代际漂移向量 $\Delta$ 与残差单纯形、中性微习惯门禁、Study 3B 护栏干预）以及 **45 个零 API 成本公域多模型语料补给地图**。

---

## 核心数字速览

| 实验命题 | 核心验证结果 | 详文入口 |
| :--- | :--- | :--- |
| Study 1 四层探针天花板（18 模型，2,699 篇） | **`0.4857` OOF 平衡准确率**（`1.4236` 对数损失；`94.48%` 落于真岛内） | [第一篇](docs/zh/01_origin_and_three_islands.md) |
| Study 1 阳性对照翻车（`qwen3.8-max-0902`） | 距官方本尊 `1.4330` 余弦距离（18 模型排第 12；路由仅 `1.3%–2.7%`） | [第二篇](docs/zh/02_the_bridge.md) |
| Study 2 个体辨识峰值（16 模型，Gemma `L21`） | **英文 `57.67%` / 中文 `51.67%`** 16 分类 BA（随机 `6.25%`） | [第三篇](docs/zh/03_bilingual_skeleton.md) |
| Study 2 双语几何守恒（`L42` `EN ↔ ZH`） | **Mantel `r = +0.8452`**（`p = 0.0001`；MDS Stress `0.075 / 0.087`） | [第三篇](docs/zh/03_bilingual_skeleton.md) |
| 跨语言零样本识别（留出题目对，`L21`） | **`ZH → EN` `41.63%`**、**`EN → ZH` `36.75%`**（无监督目标域 Z-score） | [第三篇](docs/zh/03_bilingual_skeleton.md) |
| 跨体裁几何不变性（`L42` 议论 ↔ 说明） | **英文 `r = +0.891` / 中文 `r = +0.924`**（48/48 检验 Holm 显著） | [第三篇](docs/zh/03_bilingual_skeleton.md) |
| 双语分裂样本（`qwen4-max`） | 保真 `68.5%`，但**邻域相关仅 `r = +0.094`**（英靠 GLM/Haiku，中守 Qwen） | [第四篇](docs/zh/04_wild_api_forensics.md) |
| Room A ↔ Room B 六锚点桥梁（720 次精确置换） | **`r = +0.154, p = 0.701`**（在跨协议处诚实归零，划出有效边界） | [第二篇](docs/zh/02_the_bridge.md) |

---

## 技术附录与一键复现

- **原始冻结文档**：[Study 1 线索与存档](docs/STUDY1_KAGGLE_CLUES.md) · [Study 2 统计全表](docs/STUDY2_REPORT.md) · [采样审计与 Schema v2 勘误](docs/ASTRA_STUDY2_AUDIT.md) · [Study 3 待办与后续路线图](TODO.md) · [Study 3 公域多模型语料目录](docs/STUDY3_PUBLIC_CORPORA.md) · 姊妹供应链仓库：[`llm-political-economy`](https://github.com/starfield17/llm-political-economy)
- **核心代码**：[探针与几何库 (`src/osteology`)](src/osteology) · [采样与绘图脚本 (`scripts/`)](scripts) · [单元测试 (`tests/`)](tests)

```bash
python -m pip install -e '.[test]'
python -m pytest -q

# 直接用已提交的轻量化 JSON 缓存无损重画全部 7 张发表级配图（无需原始文本与 GPU 张量包）
python scripts/plot_study1_suite.py
python scripts/plot_study2_suite.py
```

*注：全部 7 张图均通过 `data/study1_aggregate.json` 与 `data/study2_plot_cache.json` 实现字节级确定性重绘。如需从零复现 API 采样与 Colab L4 上的 Gemma-4-E4B 抽取，请参考 [`scripts/sample_api.py`](scripts/sample_api.py)、[`scripts/run_colab_extract.py`](scripts/run_colab_extract.py) 与 [`scripts/run_study2_analysis.py`](scripts/run_study2_analysis.py)。*

---

### 署名与致谢

本项目由 [@starfield17](https://github.com/starfield17) 与 **Gemini 4 Neon**、**Gemini 4 Hydrogen** 共同构思、推进研究并执笔完成（研究方向、审计把关与双语行文），工程实现与统计审计辅助来自 Codex CLI（`gpt-6.2-sol` / `gpt-6.2-astra`）。

