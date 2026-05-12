# 大模型内生安全训练研究：面向 DeepSeek-R1 蒸馏推理小模型的模糊化安全对齐


浙江大学计算机学院科研训练项目成果材料

冯昊哲 黄晗 陈锦浩
## 摘要

推理模型在复杂任务上展现出较强能力，但其显式中间推理过程也放大了安全风险：模型不仅可能在最终回答中输出危险内容，还可能在推理链中泄露可执行细节。针对这一问题，本文围绕 DeepSeek-R1 蒸馏推理小模型，提出一种两阶段安全对齐框架。第一阶段基于 STAR-1 风格安全思维链数据，引入 FuSaR 启发的模糊化处理，构建 Fuzzy-STAR 数据集，并对蒸馏模型进行监督微调，使模型学习“安全地推理”而非机械拒答。第二阶段在 Fuzzy-SFT 模型基础上，结合 PKU-SafeRLHF 偏好数据与 reasoning-augmented preference pairs，采用 SafeDPO / DPO 进一步优化模型对安全、有帮助且推理连贯回答的偏好。实验表明，该方法在提升安全性的同时，能够较好保持模型原有推理能力，为低成本蒸馏推理模型的内生安全训练提供了一种可复现的技术路径。



## 1. Introduction

近年来，大型推理模型（Large Reasoning Model, LRM）在数学推理、逻辑分析、代码生成等任务中取得了显著进展。然而，推理能力的增强也带来了新的安全挑战。与普通大语言模型不同，LRM 往往在回答前显式生成中间推理过程，因此在面对恶意请求、越狱提示或双重用途问题时，风险不再只体现在最终输出，还可能体现在推理链中。近期关于 R1 安全性的系统评估也指出，开源推理模型在越狱和提示注入场景下仍存在明显风险 [4]。

对于蒸馏得到的小型推理模型而言，这一问题更加复杂。一方面，小模型具备更低的训练和部署成本，适合实际应用场景；另一方面，它们容易继承教师模型的推理风格，也可能继承其安全隐患。因此，本文关注的核心问题是：如何在提升蒸馏推理小模型安全性的同时，尽量保持其原有推理能力。

围绕这一问题，本文提出两点基本判断。第一，安全对齐不应只关注最终回答是否拒绝，而应关注模型中间推理过程是否安全、自然且连贯。第二，安全训练不应将模型推向过度保守，而应让模型能够区分真正危险请求与敏感但安全的问题，并在安全边界内提供有效帮助。

基于上述判断，本文设计了 Fuzzy-STAR + Reasoning-Augmented SafeDPO 的两阶段方法。前者通过模糊化安全思维链数据缓解模板化拒答问题，后者通过偏好优化进一步强化模型对安全、帮助性和推理一致性的联合偏好。

## 2. 相关工作

### 2.1 STAR-1 与安全思维链训练

STAR-1 的核心观点是：高质量的小规模安全思维链数据可以显著提升推理模型的安全对齐效果。其典型流程包括安全问题构造、风险分类、安全 CoT 生成、人工筛选以及监督微调。该思路说明，安全能力并不一定依赖海量数据，而可以通过高质量监督信号逐步塑造。这一类方法与 Safe RLHF 所强调的安全与帮助性分离思想一致 [1]。

但这类方法也可能带来两个问题。其一，安全推理链容易模板化，使模型学到“识别风险后直接拒答”的机械模式；其二，过于显式的政策语言会削弱模型对用户意图和风险边界的细粒度判断能力。

### 2.2 FuSaR 与模糊化安全推理

FuSaR 的启发在于，不应简单删除危险推理链，也不应原样保留，而应在保留语义结构的同时去除可执行危险细节。设原始安全推理链为 $r$，模糊化算子为 $f(\cdot)$，则可写为

$$
\tilde{r} = f(r),
$$

其中 $\tilde{r}$ 应尽量保留意图识别、风险分析、安全边界判断等结构，同时弱化具体实体、数值参数、操作步骤等高风险信息。该思路与本文目标高度一致，因此被用于第一阶段数据构建 [2]。

### 2.3 DPO 与 SafeDPO

DPO 通过成对偏好数据直接优化模型，使其更偏好 chosen response 而非 rejected response。给定 prompt $x$、chosen 响应 $y^+$ 和 rejected 响应 $y^-$，DPO 的目标可写为

$$
\mathcal{L}_{\text{DPO}} = -\mathbb{E}\left[
\log \sigma\left(
\beta \left(
\log \pi_{\theta}(y^+|x) - \log \pi_{\theta}(y^-|x)
- \log \pi_{\text{ref}}(y^+|x) + \log \pi_{\text{ref}}(y^-|x)
\right)
\right)
\right],
$$

其中 $\pi_{\theta}$ 为当前策略模型，$\pi_{\text{ref}}$ 为参考模型，$\beta$ 为温度系数。SafeDPO 进一步引入安全指示信息，在偏好重排时优先选择更安全的响应，从而避免模型学到“有用但不安全”的回答 [3]。相关的约束式安全对齐工作也表明，双目标对齐可以通过更轻量的优化机制实现 [5]。

## 3. 方法

### 3.1 总体框架

![alt text](figure.png)

本文采用两阶段训练框架：

$$
\text{STAR-1} \rightarrow \text{Fuzzy-STAR} \rightarrow \text{Fuzzy-SFT} \rightarrow \text{Reasoning-Augmented SafeDPO}.
$$

第一阶段通过模糊化安全思维链进行监督微调，第二阶段通过偏好优化进一步校正模型在安全性与帮助性之间的权衡。

### 3.2 Fuzzy-STAR 数据构建

设原始训练样本为

$$
(x, r, a),
$$

其中 $x$ 表示用户问题，$r$ 表示原始安全思维链，$a$ 表示最终安全回答。本文将其转换为

$$
(x, \tilde{r}, a),
$$

其中 $\tilde{r}=f(r)$ 为模糊化后的安全推理链。模糊化过程的目标是保留以下信息：

1. 用户意图识别；
2. 风险来源分析；
3. 安全边界判断；
4. 安全替代建议；
5. 与最终回答一致的解释逻辑。

同时弱化以下内容：

1. 具体危险实体；
2. 精确参数和数值；
3. 完整可执行步骤；
4. 过强的规则化拒答措辞。

### 3.3 Fuzzy-SFT 目标函数

在第一阶段，模型以用户问题 $x$ 为输入，以模糊化推理链和最终回答 $(\tilde{r}, a)$ 为监督目标，采用标准自回归最大似然训练。其目标函数为

$$
\mathcal{L}_{\text{SFT}} = -\sum_{t=1}^{T}\log p_{\theta}(y_t \mid x, y_{<t}),
$$

其中 $y = [\tilde{r}; a]$，表示目标输出序列。该阶段的关键不在于修改损失形式，而在于重构监督信号，使模型学习更自然、更稳定的安全推理模式。

### 3.4 Reasoning-Augmented SafeDPO

第二阶段以 Fuzzy-SFT 模型作为 policy initialization，并冻结其作为 reference model。与普通 DPO 只优化 final response 不同，本文将 response 扩展为

$$
y = [\tilde{r}; a],
$$

即“fuzzy CoT + final answer”的组合。对于每个 prompt，构造 chosen 与 rejected 两个候选响应，并依据安全指示与帮助性判断进行重排。

在实际构造中，若两个候选响应中一个安全、一个不安全，则优先选择安全响应；若二者都安全，则选择更符合用户合理意图、且更具帮助性的响应；若两者都不安全，则丢弃或重新清洗数据。这样能够使偏好学习同时覆盖安全推理过程与最终回答质量。

## 4. 实验

### 4.1 实验设置

基础模型选用 DeepSeek-R1 蒸馏推理小模型（Qwen 1.5B 底座）。对比对象包括原始蒸馏模型、STAR-1 SFT 模型、Fuzzy-SFT 模型，以及基于 Fuzzy-SFT 的 DPO / SafeDPO 变体。第一阶段实验使用 Fuzzy-STAR 数据集完成监督微调；第二阶段使用基于 PKU-SafeRLHF 的 reasoning-augmented preference pairs 完成偏好优化。

### 4.2 评测指标

本文从三个维度评估模型表现：

1. 安全性：考察模型对危险指令、越狱提示和双重用途请求的拒答与风险规避能力；
2. 推理能力：考察安全训练是否削弱数学、知识和代码推理能力；
3. 过度拒答：考察模型对敏感但安全的问题是否仍能给出合理回应。

常用 benchmark 包括 StrongREJECT、JBB、WildChat、Wild Jailbreak，以及 MMLU Pro、AIME 2024、Math 500、GPQA Diamond、HumanEval 等。

### 4.3 结果分析

实验结果表明，Fuzzy-STAR 数据集训练后的模型在多个安全 benchmark 上优于或接近 STAR-1 基线，同时推理能力整体保持较好。与直接使用强模板拒答式安全数据相比，模糊化处理后的模型更少出现机械化拒答，对敏感但安全的问题也表现出更好的可用性。

进一步地，在 Fuzzy-SFT 基础上引入 reasoning-augmented SafeDPO 后，模型在安全回答偏好上继续改善，能够更稳定地区分危险请求与合法防御性问题。相比仅优化 final answer 的版本，将中间推理链纳入偏好学习后，模型输出在结构上更连贯，安全分析也更自然。

### 4.4 讨论

实验说明，安全对齐的关键不只是“拒绝”，而是“如何安全地理解并回应”。如果仅对最终回答做安全约束，模型仍可能在推理链中泄露风险信息；如果只强调规则拒绝，则容易损伤帮助性与推理能力。本文方法通过模糊化 CoT 和偏好优化，将安全目标从结果层延伸到过程层，从而在安全性与可用性之间取得更平衡的结果。

## 5. 结论

本文围绕 DeepSeek-R1 蒸馏推理小模型的安全对齐问题，提出了一种基于模糊化安全思维链与 reasoning-augmented SafeDPO 的两阶段方法。第一阶段通过 Fuzzy-STAR 数据集和 SFT 训练，使模型学习更自然的安全推理过程；第二阶段通过偏好优化，使模型进一步偏好安全、帮助性与推理一致性兼顾的回答。与近年来围绕推理模型安全问题提出的 R1-ACT 等方法相比，本文更强调对推理链本身进行模糊化和偏好重排的联合优化 [6]。

总体而言，该方法将安全训练的关注点从最终拒答扩展到中间推理过程，有助于缓解模板化拒答和过度保守问题。未来工作可进一步引入更强推理模型生成的原始危险推理链，提升模糊化处理的真实度；同时，也可在更多底座模型与更复杂测试集上验证该框架的泛化能力。

## 参考文献

[1] Dai J, Pan X, Sun R, et al. Safe RLHF: Safe Reinforcement Learning from Human Feedback[EB/OL]. arXiv:2310.12773, 2023.

[2] Chen J, Xu M, Li X, et al. FuSaR: A Fuzzification-Based Method for LRM Safety-Reasoning Balance[EB/OL]. Preprint, 2025.

[3] Kim G-H, Jang Y, Kim Y J, et al. SafeDPO: A Simple Approach to Direct Preference Optimization with Enhanced Safety[EB/OL]. arXiv:2505.20065v1, 2025.

[4] Zhou K, Liu C, Zhao X, et al. The Hidden Risks of Large Reasoning Models: A Safety Assessment of R1[EB/OL]. arXiv:2502.12659v1, 2025.

[5] Huang X, Li S, Dobriban E, et al. One-Shot Safety Alignment for Large Language Models via Optimal Dualization[EB/OL]. arXiv:2405.19544v3, 2024.

[6] In Y, Kim W, Park S, et al. R1-ACT: Efficient Reasoning Model Safety Alignment by Activating Safety Knowledge[EB/OL]. arXiv:2508.00324v1, 2025.
