# 06 · 留在书页空白处的批注：从骨相学走向谱系与机制（给后来者的路线图）

> *LLM Osteology 专题第六篇（尾声与开放蓝图） · [English version](../en/06_margin_notes_toward_phylogenetics.md) · 上一篇：[05 · 2026 时间线对照与骨相学边界](05_chronology_and_limits.md) · 返回：[项目总览](../../README.zh-CN.md)*

---

## 一、合上实验本之前，把书页的空白留宽一点

写完 [第五篇](05_chronology_and_limits.md)，Study 1 的 18 个盲测模型和 Study 2 的 16 个双语控变量模型，其实已经把它们能诚实证明的一切都说完了。与其为了凑热闹去闭源黑盒里强行延展猜测，不如把已核验的实证记录优雅地封在第五篇。

不过，一本像样的实验笔记不该只丢下几个悬而未决的问题就转身离场——最好能把咱们反复推敲出来的**可行攻击路线、已经替后来者踩平的暗礁，以及不用烧一分钱 API 就能起步的公域补给地图**一并写在页边空白处。就像旧书页边那句著名的批注一样：也许我们今天暂时停在这里，但只要方向、对照设计和边界条件足够锋利，将来真有人顺着这几条路走下去，说不定能把它彻底打穿。

---

## 二、为什么「生物谱系学」不能直接照搬？先看清三堵硬墙

看着 [第一篇](01_origin_and_three_islands.md) 里泾渭分明的三座大陆和 [第三篇](03_bilingual_skeleton.md) 里的跨语言同构骨架，几乎所有人都会冒出一个极具诱惑力的念头：*能不能把 LLM 骨相学从“表型距离（Phenetics）”升级成真正的“支序谱系学（Phylogenetics）”——靠生成文本给模型画进化树、算血脉混合占比？*

真正动手之前，任何后来者都必须先直面 LLM 与生物物种之间三道绕不开的根本差异：

1. **水平基因转移（HGT）远大于垂直遗传。** 生物进化树之所以成立，是因为物种主要靠垂直遗传，不会一夜之间把邻居家器官整个拷过来。但 LLM 却是“慢变化的垂直基座（预训练权重与分词器）”叠加上极其剧烈的**水平改造**（后训练配方、共享合成轨迹、偏好打分模型、长思考 RLHF）。Study 2 已经亲眼见证：`kimi-k3 → kimi-k3.1-pro` 一代之内在 `L42` 横跨了 `1.17` 个单位；`qwen3.8-max → qwen4-max` 英文到 `claude-haiku-5-5` 的距离一夜暴缩近三倍（`1.590 → 0.574`），中文却纹丝不动。
2. **表面的“零收益微习惯”更像表观遗传，而非化石 DNA。** 生物里的中性碱基突变以百万年计；但在托管模型里，标点与排版习惯几周就能洗牌——2026 年 11 月社区路由审计（`name-that-llm-open-pool` v17）就抓到线上 Gemini 的长破折号使用率在一个月内从 `0–1%` 飙升到了 `20–70%`。任何会随着一次灰度发布一夜翻盘的习惯，追踪的只是*最近一次后训练或系统封装*，远不是稳定的祖先印记。
3. **不可辨识性墙（Identifiability Wall）——哪怕拿到权重也一样。** 在闭源黑盒 API 上，哪怕多烧十倍 token，依然很难把“定向蒸馏某位教师”、“共买同一批第三方标注/合成数据”和“独立 RLHF 审美趋同”彻底切开。更微妙的是：**就算真拿到了模型权重，也只能核验“权重级继承”**（拿既有基座继续预训练或微调）；一旦某家厂商从零初始化一套全新架构、再拿别家输出做**数据级合成蒸馏**，不同随机种子与架构下的梯度轨迹在参数空间里根本没有生物 DNA 那种碱基对应关系——它留下的痕迹，依然只活在输出分布与行为骨架里。

看清这三堵墙并不是判死刑，而是把问题从“闭源血统测谎仪”翻转成**真正可证伪、可定标的机制科学**。下面这五条路线，是我们反复审视后认为最有可能真正做通的突破口。

---

## 三、留给后来者的五条可行突破路线

### 路线 1 · 开源已知真值 `2×2` 因果定标（`亲爹基座 × 养父教师`，零 API 成本）
*这是 v1 缺失的最关键一块压舱石——把黑盒猜谜变成已知真值实验。*

闭源模型没有公开 DNA，但开源世界有大量**“出生证明”100% 透明**的真实蒸馏模型。与其先在闭源黑盒上猜，不如直接构造一张正交 `2×2` 析因表，去校准 `L10 / L21 / L42` 和 `opp_z` 探针到底在测量什么：

| 预训练基座（亲爹） | 原生后训练 | 已知同师数据级蒸馏（养父） |
| :--- | :--- | :--- |
| **`Qwen2.5`** | `Qwen2.5-7B / 32B-Instruct` | `DeepSeek-R1-Distill-Qwen-7B / 32B` |
| **`Llama-3.1 / 3.3`** | `Llama-3.1-8B / 3.3-70B-Instruct` | `DeepSeek-R1-Distill-Llama-8B / 70B` |
| **参照与对照** | 教师正主：`DeepSeek-R1` | 独立长思考对照：`OLMo-3-7B-Think` vs. `OLMo-3-7B-Instruct`（外加 `WildBench-V2` 里现成的 `Llama-3` `Base / SFT / DPO / SimPO`） |

让整组模型在完全相同的同题面板上作答，并用**两台与被测家族零血缘重叠的冻结旁观机**（例如 `Gemma-4-E4B` 搭配一台独立开源 Mistral 或 Llama/Qwen 冻结基座）逐层扫描，正面回答一个一锤定音的机制问题：
> **当板上钉钉的数据级蒸馏发生时，`R1-Distill-Llama` 在骨相空间里究竟粘着亲爹（`Llama` 基座），还是跨海飞向养父（`DeepSeek-R1` 教师）？或者按网络深度彼此解耦——浅/中层保基座与分词器，深层（`L42`）被后训练教师接管？**

这条路线的妙处在于**无论正反都是硬核成果**：如果测出清晰的分层解耦，骨相学立刻拥有了因果定标尺；如果测出连真实蒸馏都与独立长思考混成一团，那也是极有价值的负结果证伪，足以给整个领域的“风格抓蒸馏”叙事降温。

---

### 路线 2 · 「家风（Lab）vs 时代（Era）」跨三年拉力赛（2023 → 2026）
*检验厂商级“共衍征（Synapomorphies）”能否穿越范式剧变。*

依托横跨三年的完整同题公域档案（`Arena-Hard Auto v0.1 / v2.0`、`WildBench-V2`、`EQ-Bench Creative Writing v3`），把几大家族连续三年的代际序列铺进同一套双裁判流形：
- `GPT` 线：`3.5-turbo → 4 → 4o → 4.1 → 4.5 → o1/o3 → 5.6 → 6`
- `Claude` 线：`2.0/2.1 → 3 → 3.5 → 3.7 → 4 → 5`
- `Gemini` 线：`1.0 → 1.5 → 2.0 → 2.5 → 3.x → 4`
- `Qwen` 与 `Llama` 开源外群：`Qwen 1.5 → 2 → 2.5 → 3 → 3.8 → 4`；`Llama 2 → 3 → 3.1 → 4`

用同题分块的方差分解（`PERMANOVA`）和**留一代外推检验（Leave-One-Generation-Out, LOGO）**——在旧代模型上拟合正则化 Shrinkage-LDA 家族轴，把完全未见过的新一代兄弟模型扔进去测试命中率——直接量化两股力量的拉扯：
- 若 **`Lab > Era`**：证明厂商级组织品味、数据管线与对齐传统确实形成了跨代守恒的家族共衍征；
- 若 **`Era > Lab`**（2026 年各家推理模型抱团，离自家 2024 祖宗反而更远）：直接拿硬数字定量测出**行业级行为趋同**的真实强度。

---

### 路线 3 · 代际漂移向量（$\Delta = \text{Child} - \text{Parent}$）与带残差约束的单纯形分解
*做同题差分，抵消基座先验，只看单代演化方向。*

直接比对两个模型的原始质心，永远混杂着基座架构、分词器粒度与最新一轮后训练。只要某对亲代与子代跑在完全相同的题目集合 $P$ 上，就可以按题逐一做配对差分：

$$\Delta_p = x_{\text{child},p} - x_{\text{parent},p}, \qquad \bar{\Delta} = \frac{1}{|P|}\sum_{p \in P} \Delta_p$$

这一步其实在仓库现成的 [`data/study2_gemma_features.npz`](../../data/study2_gemma_features.npz) 上**零成本就能立跑**——把 `kimi-k3.1-pro − kimi-k3`、`qwen4-max − qwen3.8-max-0902` 和干净的族内对照组（`gpt-6-sol − gpt-5.6-sol`、`gpt-6.2-sol − gpt-6-sol` 以及纯尺寸轴 `qwen3.8-max − qwen3.8-27b`）放在一起：
- 计算漂移向量对目标家族的方向余弦 $\cos(\bar{\Delta}, \mu_{\text{target}} - \mu_{\text{parent}})$，配同题块自助法置信区间，并检验 **EN ↔ ZH 漂移同向性**（验证单代跳变是中英同步偏移，还是只在单一语种上撕裂）。
- 若要进一步做多家族非负单纯形投影（$\hat{x} = \sum_f \alpha_f \mu_f$，其中 $\alpha_f \ge 0,\; \sum_f \alpha_f = 1$），必须执行两条铁律：**① 强制同时报告未解释正交残差 $\|x - \hat{x}\| / \|x\|$**（否则任何真正独立的新血统都会被强行凑成虚假混血占比）；**② 强制要求两位非同源冻结裁判交叉一致**（在 Study 1 的 `5 Claude + 4 Gemini + 5 GPT` 档案上，用 `Gemma-4B` 和 `Qwen3.5-4B` 双裁判即可零成本先验 PoC）。

---

### 路线 4 · 筛出真正“奖励盲区”里的中性微习惯（Neutral-Mutation Markers）
*把易碎的标点流行病，和真正抗迭代的结构微习惯切开。*

既然长破折号这种表面排版特征一个月就能洗牌，一个真正合格的“中性突变标记”必须同时过**两道硬筛**：
1. **零基准/零偏好收益**：人类标注员与奖励模型几乎不在意的功能等价替换——例如 `opp_z` 里的等价连接词微偏置（`however / yet / nevertheless`、`therefore / hence / thus`）、`Layer 1A` 的句法附着习惯，以及冻结旁观机里流畅行文下的**高惊奇度长尾残差态**（`high_l21 / high_l42`）。
2. **跨时间快照守恒门禁**：必须先在*同一家族的多日期快照*（如 `gpt-4o-0513` vs. `0806`、`claude-3-5-sonnet-0620` vs. `1022`，或 Kaggle `ntl-extra-api-passages` 里 5 款 Claude 亲兄弟的 998 道完整同题）上证明“它不随小版本乱飘”，才有资格被提拔为谱系标记。

---

### 路线 5 · 可控双语、封装与稳定性干预（Study 3B）
*把“思想钢印”假说与能力稳定性猜想拉进实验室。*

对应 [第五篇](05_chronology_and_limits.md#三三个故意悬在这里留给后人验证的问题) 留下的敞口问题 B 与 C：
1. **双语护栏与封装的 `2×2` 干预**：在固定版本号的线上端点上，用中英严格翻译配对题构造 *(a) 无系统提示 vs. 显式系统提示* × *(b) 中立对照题 vs. 良性边界敏感题*。**关键避坑原则**：必须把直接触发拒答模板的样本单独剔除，**专门测量“未拒答正文”的隐式骨相漂移**——否则拒答套话本身会粗暴拉偏向量，测不出真正的隐式风格分裂。动手花 API 预算前，可以先用公域免费校准集把分析管线打磨成熟（`XSTest` 同权重 wrapper 对照、`Arena-Hard v0.1` 的 `llama-3.1-405b` 有无 system prompt 对照、`crosslingual-rule-following` 10 种对称规则开关、`Chinese Do-Not-Answer` 的 2,724 道 5 模型中文完整题块）。
2. **跨语言离散度能否预测任务发挥方差？** Study 2 发现 `L21` 跨语言迁移保留率与单语题间离散度呈明显负相关（`r = -0.4071` 英 / `-0.4562` 中）。借助自带**同题 3 次重复抽样**的 `EQ-Bench Creative Writing v3` 与 `PPE Best-of-K`，后来者无需重采就能直接验证：骨相离散度高，是不是真的预示着模型在多轮推理和写作上的发挥不稳定。

---

## 四、不用烧 API 就能起步：45 个实测核验的公域补给站

规划 Study 3 时我们差点掉进一个思维惯性——以为每扩一批新模型都得自己花钱调 API。收官前我们按程序实测核验了 Hugging Face、GitHub 与 Kaggle 上的公开库，剔除了 40 个只有分数表或只有 prompt 的空壳，整理出一份 **45 个含真实生成文本的公域语料清单**（完整版见 [`docs/STUDY3_PUBLIC_CORPORA.md`](../STUDY3_PUBLIC_CORPORA.md)）。

**沿用 Study 2 血泪换来的唯一铁律**：*绝不把 HF 上各模型各自一套 prompt 跑出来的散装 SFT 蒸馏包硬拼在一起*；只认 **(Class A) 完整同题矩阵** 或 **(Class B) 同题双盲配对对局**。最值得直接拎出来开工的六座免费矿脉：

| 公域语料（均已实测含真实生成文本） | 级别 | 核验规模 | 对 Study 3 的直接用处 |
| :--- | :---: | :--- | :--- |
| **[EQ-Bench Creative Writing v3](https://github.com/EQ-bench/EQ-bench-site/tree/main/results/creative-writing-v3)** *(GitHub, 2026-10-28)* | A | 29 道完全一致的长篇小说题 × 3 次重复（抽查 17 份已齐 11 大家族；榜单 146 项） | 零成本直连 2026 现役全家桶（`gpt-6-astra`、`claude-opus-5-5`、`gemini-4-argon`、`kimi-k3.1-pro`、`GLM-5.3`、`grok-4.7`、`DeepSeek-V4-Flash`、`Qwen3.8-2.4T`、`gemma-4-31B`），纯长散文且自带题内重复方差。 |
| **[Arena-Hard Auto v0.1 & v2.0](https://huggingface.co/datasets/lmarena-ai/arena-hard-auto)** *(HF, Apache-2.0)* | A | `v0.1`: 76 模型 × 500 题；`v2.0`: 30 模型 × 750 题 | 现成的 2023–2025 多代演化阶梯（`GPT 3.5→4.5/o3`、`Claude 2→3.7`、`Gemini 1→2.5`、`Llama 2→4`、`Qwen 1.5→3`），还自带一对 `llama-3.1-405b` 有/无 system prompt 对照。 |
| **[WritingBench EN100](https://huggingface.co/datasets?search=writingbench-en100&author=ZachW)** *(HF, 2026-04-27)* | A | 11 个开源权重模型 × 96 道完整题（全员 `T = 0`） | 干净的开源外群（`Llama-3.1`、`Mistral-Small-3.2`、`Gemma-3`、`Qwen3`、`gpt-oss-20b`）与配对的 `OLMo-3-7B-Instruct` vs. `OLMo-3-7B-Think`。 |
| **[WritingPreferenceBench](https://huggingface.co/datasets/m-a-p/Writing-Preference-Bench)** *(HF, 2025-10-17)* | B | 26 模型，1,200 英 + 600 中人工校验写作配对 | 文体最贴近骨相学的双语散文库；自带 thinking vs. non-thinking（`Claude-4-Opus`）甚至同模型跨云端路由对照（`Claude-4-Sonnet` vs. `gcp`）。 |
| **[WSDM Multilingual Chatbot Arena](https://huggingface.co/datasets/baohao/WSDM-Cup-Multilingual-Chatbot-Arena)** *(HF)* | B | 60 模型，25,211 英文 + 4,310 中文盲测对局 | 真实流量下的大规模中英文首轮配对复现库。 |
| **[XSTest](https://github.com/paul-rottger/xstest/tree/main/model_completions) · [Chinese Do-Not-Answer](https://github.com/Libr-AI/do-not-answer/tree/main/cdna/model_response) · [Cross-Lingual Rule-Following](https://huggingface.co/datasets/crosslingual-rule-following/model-inference-responses)** | A / C | 450 安全/过拒题；2,724 中文 5 模型题块；10 种对称规则开关 | Study 3B 护栏与系统规则干预的免费校准集。 |

*(45 个语料的完整家族清单、许可协议与方法论避坑提示见 [`docs/STUDY3_PUBLIC_CORPORA.md`](../STUDY3_PUBLIC_CORPORA.md)；可执行任务清单见 [`TODO.md`](../../TODO.md)。)*

---

## 五、把工作台交给你

到这里，`llm-osteology` 暂时先告一段落。所有的探针代码、冻结统计、41 项绿灯测试和诚实划下的边界，都已经整齐码在仓库里。

如果几个月甚至几年后的某一天，你带着更新的开源蒸馏对照、更好的双冻结旁观机，或者比我们更锋利的数学工具路过这里——这页空白还宽得很。无论你是把上面哪一条路亲手做通，还是干脆利落地证伪它，这副骨架都会替你把真相讲清楚。

*(全系列完 · 返回 [中文总览](../../README.zh-CN.md)、[Study 3 待办](../../TODO.md) 或重读 [01 · 意外的起点与三座大陆](01_origin_and_three_islands.md)。)*
