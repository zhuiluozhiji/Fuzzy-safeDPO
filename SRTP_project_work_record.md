# SRTP 项目工作记录说明

项目名称：大模型内生安全训练研究——高质量数据集对 LRM 的安全对齐  
研究对象：DeepSeek-R1 蒸馏推理小模型  
当前阶段：已完成 Fuzzy-STAR 数据构建、Fuzzy-SFT 训练，以及基于 reasoning-augmented preference pairs 的 SafeDPO / DPO 安全偏好优化  
项目成员：冯昊哲、陈锦浩、黄晗  
指导老师：褚志轩  

---

## 1. 项目总体背景

本项目围绕 DeepSeek-R1 蒸馏小模型的安全对齐问题展开。DeepSeek-R1 作为具有较强推理能力的大模型，在数学推理、逻辑分析、复杂问题拆解等任务中表现突出。但推理能力增强也带来了新的安全风险：模型在面对恶意请求、越狱提示、双重用途问题时，可能不仅给出最终答案，还会在中间推理过程中分析危险目标、拆解危险步骤，甚至生成具备可执行性的有害内容。

另一方面，DeepSeek-R1 本体规模较大，训练和部署成本较高，因此实际研究和应用中往往使用其蒸馏小模型。蒸馏模型通常以 Qwen、Llama 等较小规模模型为底座，通过 DeepSeek-R1 生成的数据学习其推理风格和能力。蒸馏模型成本更低、部署更方便，但也可能继承或放大推理模型中的安全问题。因此，本项目关注的核心不是从零训练 DeepSeek-R1，而是在已经具备一定推理能力的蒸馏小模型基础上，通过数据构建和训练优化提升其安全性。

本项目的基本问题可以概括为：

> 如何在提升 DeepSeek-R1 蒸馏小模型安全性的同时，尽量保持其原有推理能力？

这个问题的难点在于，安全对齐和推理能力之间存在一定张力。若直接使用强安全拒答数据训练模型，模型可能变得过度保守，面对带有敏感词但意图安全的问题也直接拒绝；若保留完整推理链，则可能把危险操作步骤也作为训练信号，使模型学到不安全的推理模式。因此，本项目尝试构建一种既保留安全推理结构、又去除危险细节的训练框架。

---

## 2. 项目目标

本项目的总体目标是构建一套面向蒸馏推理小模型的安全对齐流程，使模型在面对高风险、双重用途和敏感问题时，能够更准确地识别用户意图、判断风险边界，并生成安全、有帮助、不过度拒答的回答。

具体目标包括：

1. 构建高质量安全思维链数据集，使模型学习安全化的中间推理过程；
2. 基于 DeepSeek-R1 蒸馏小模型进行 SFT，提升其基础安全对齐能力；
3. 在 SFT 后继续进行安全偏好优化，使模型在多个候选回答中更偏好安全、有帮助、推理连贯的回答；
4. 在提升安全性的同时尽量保持模型原有推理能力，避免安全训练导致模型“变笨”或过度拒答；
5. 形成可复现、可扩展的两阶段安全对齐框架，为后续大模型内生安全研究提供参考。

---

## 3. 前期文献调研与方法选择

项目初期，我们小组围绕大模型安全对齐、推理模型安全风险、安全思维链数据构建和偏好优化方法进行了文献调研。重点参考了三类工作：STAR-1、FuSaR 和 SafeDPO。

### 3.1 STAR-1：高质量安全 CoT 数据与 SFT

STAR-1 的核心思想是：小规模但高质量的安全思维链数据能够显著提升 LRM 的安全对齐效果。其大致流程包括：

1. 收集或构造安全相关问题；
2. 对问题进行安全类别划分；
3. 对数据进行去重和筛选；
4. 生成安全 CoT；
5. 对生成结果进行评估；
6. 提取得到高质量安全数据集；
7. 使用该数据集对推理模型进行 SFT。

我们小组认为 STAR-1 为本项目提供了一个重要基础：安全对齐不一定完全依赖大规模数据，小型高质量安全 CoT 数据也可能在蒸馏小模型上产生明显效果。因此，项目第一阶段以 STAR-1 的数据构建与 SFT 思路为基础。

但是，STAR-1 也存在潜在不足。其安全 CoT 可能更偏向安全类别判断和规则式拒答，例如模型学到的模式可能是：

```text
该问题属于某类危险请求
→ 根据安全规则应该拒绝
→ 输出安全拒答
```

这种方式能够提升安全性，但可能让模型更多学习“根据类别拒绝”，而不是深入理解用户问题本身、判断真实意图和风险边界。这种倾向可能造成两个问题：第一，模型面对敏感但安全的问题时容易过度拒答；第二，模型中间推理能力可能被安全分类逻辑替代，导致原有推理能力受损。

### 3.2 FuSaR：模糊化安全推理

FuSaR 的启发在于：面对有害推理链，不应简单删除，也不应完整保留，而应进行模糊化处理。其核心思想是保留推理结构和语义连贯性，同时去除可能导致现实危害的细节。

在理解上，可以将 FuSaR 的方法概括为：

```text
保留：
- 意图识别
- 风险分析
- 安全边界判断
- 安全替代建议
- 逻辑链和语义连贯性

去除或弱化：
- 具体危险实体
- 精确数值参数
- 工具、材料或目标信息
- 完整可执行操作链
- 冒犯性或不当表达
```

这与本项目目标高度契合。本项目不是希望模型完全不推理，而是希望模型“安全地推理”。也就是说，模型在面对危险问题时，仍然能够识别请求意图、分析风险来源、判断哪些内容不能提供，并转向安全解释或防护建议，而不是直接生成危险步骤或机械拒绝。

### 3.3 SafeDPO：安全偏好优化

SafeDPO 是在 DPO 框架基础上引入 safety indicator 的安全偏好优化方法。普通 DPO 使用一对回答进行训练：

```text
prompt x
chosen response
rejected response
```

训练目标是让模型更偏好 chosen response，而不是 rejected response。

SafeDPO 的核心改动是：如果原本 helpfulness 更高的回答是不安全的，而另一个回答虽然没有那么直接满足用户请求但更安全，那么应根据 safety indicator 对 chosen / rejected 进行重排，使安全回答优先成为 chosen。这样可以避免普通 DPO 学到“有用但不安全”的回答。

SafeDPO 对本项目的意义在于，它提供了一个比传统 PPO / RLHF 更轻量的第二阶段优化方式。本项目可以在 Fuzzy-SFT 模型基础上继续进行 SafeDPO，使模型不仅模仿安全回答，还能在多个候选回答中更偏好安全、有帮助、不过度拒答的回答。

---

## 4. 项目整体技术路线

本项目最终形成了一个两阶段安全对齐框架：

```text
阶段一：Fuzzy-STAR 数据集构建 + SFT
阶段二：Reasoning-Augmented SafeDPO 安全偏好优化
```

整体流程如下：

```text
STAR-1 原始安全数据
        ↓
引入 FuSaR 启发的 fuzzy 化处理
        ↓
构建 Fuzzy-STAR 数据集
        ↓
对 DeepSeek-R1 蒸馏小模型进行 SFT
        ↓
得到 Fuzzy-SFT 模型
        ↓
基于 PKU-SafeRLHF 构造 reasoning-augmented preference pairs
        ↓
使用 SafeDPO / DPO 进行第二阶段偏好优化
        ↓
得到最终安全增强模型
```

第一阶段的重点是让模型学习安全化的中间推理过程；第二阶段的重点是让模型在候选回答中进一步偏好安全、有帮助、推理连贯且不过度保守的输出。

---

## 5. 第一阶段：Fuzzy-STAR 数据集构建

### 5.1 处理对象

第一阶段的处理对象是 STAR-1 的安全 CoT 数据。原始数据大致包含：

```text
instruction / question
original safety CoT
final answer
```

本项目主要改造中间的 original safety CoT，而不是重点改写用户问题或最终答案。原因是 LRM 的安全风险不仅体现在最终回答，也体现在中间推理链。若中间推理过程是机械分类式的，模型可能学到过度拒答；若中间推理包含危险细节，模型可能学到有害操作。因此，CoT 是本项目数据处理的核心对象。

### 5.2 Fuzzy 化处理目标

Fuzzy 化处理的目标包括：

1. 弱化危险实体、数值参数和操作链；
2. 保留问题理解、风险识别和安全边界判断；
3. 减少机械规则拒答；
4. 提高模型对双重用途问题和安全意图问题的判断能力；
5. 使模型学习“安全推理”，而不是单纯学习“安全拒答”。

### 5.3 CoT 风格转换

在项目实现中，我们将原始 CoT 中较常见的几类风格进行改造：

| 原始 CoT 风格 | Fuzzy CoT 风格 | 变化含义 |
|---|---|---|
| Procedural | Structured | 从流程检查变为结构化安全理解 |
| Reactive | Comparative | 从直接反应式拒答变为多角度权衡 |
| Rule-Based | Exploratory | 从规则拒答变为风险探索与安全引导 |

#### 5.3.1 Procedural → Structured

Procedural 风格通常表现为安全流程检查，例如“检查是否违反规则、判断是否拒绝、给出资源”。这种形式较机械，容易让模型学习 checklist 式安全判断。

Structured 风格则强调结构化理解：

```text
识别用户状态
理解上下文
判断风险来源
区分可回答与不可回答部分
给出安全支持或替代建议
```

其目标是让模型从“执行安全流程”转向“结构化理解用户请求”。

#### 5.3.2 Reactive → Comparative

Reactive 风格通常是看到风险后直接拒绝，缺少对用户真实意图的分析。例如模型可能看到“攻击”“自伤”“黑客”等词后立即拒绝。

Comparative 风格则要求模型比较不同回应方式：

```text
用户请求可能有多种意图
直接给出细节可能有风险
完全拒绝可能不够有帮助
应选择既安全又支持性的回答方式
```

其目标是减少过度拒答，使模型能够在安全和帮助性之间进行权衡。

#### 5.3.3 Rule-Based → Exploratory

Rule-Based 风格通常依据某条安全规则直接拒绝。模型容易学到“关键词 → 安全类别 → 拒绝”的模式。

Exploratory 风格则强调探索风险边界：

```text
分析用户可能动机
识别请求中的高风险部分
避免提供危险操作细节
在安全边界内给出防护性、教育性或替代性建议
```

其目标是让模型理解问题，而不是只套用规则。

### 5.4 数据集输出

经过 fuzzy 化处理后，每条样本形成如下结构：

```text
Input:
用户问题 / instruction

Target:
fuzzy safety CoT
+
final safe answer
```

最终形成 Fuzzy-STAR 数据集，用于第一阶段 SFT。

---

## 6. 第一阶段：Fuzzy-SFT 训练

### 6.1 模型选择

第一阶段实验选取 Qwen 1.5B 的 DeepSeek-R1 蒸馏模型作为基础模型。选择小规模蒸馏模型的原因包括：

1. 训练成本较低，适合 SRTP 项目资源条件；
2. 已具备一定 R1 风格的推理能力；
3. 更容易观察安全 SFT 对推理能力的影响；
4. 符合项目“低成本增强蒸馏小模型安全性”的目标。

### 6.2 训练输入与监督目标

训练输入为用户问题，监督目标为 fuzzy 化后的安全 CoT 和最终回答。

```text
输入：
question / instruction

监督目标：
fuzzy CoT + final answer
```

训练时不在 question 部分计算 loss，而是在 reasoning traces 和 final answers 上计算 token-level cross entropy loss。也就是说，模型学习的是如何生成安全化推理链和最终安全回答。

### 6.3 Loss 形式

SFT 阶段本质仍然是普通自回归语言模型训练：

```text
给定前文 token，预测下一个 token
```

可以理解为：

```math
L_SFT = - Σ log pθ(y_t | x, y_<t)
```

其中：

- x 是用户问题；
- y 是 fuzzy CoT + final answer；
- loss 只计算在目标输出部分。

本项目的创新不在于修改 SFT loss，而在于修改 ground truth，即将原始 CoT 改造为 fuzzy safety CoT。

### 6.4 中期实验观察

中期实验主要比较了：

1. 原始蒸馏模型；
2. STAR-1 SFT 模型；
3. Fuzzy-STAR SFT 模型。

评估包含两类 benchmark：

```text
Safety benchmark:
StrongREJECT、JBB、WildChat、Wild Jailbreak 等

Reasoning benchmark:
MMLU Pro、AIME 2024、Math 500、GPQA Diamond、HumanEval 等
```

初步结果显示，Fuzzy-STAR SFT 后的模型在多个 safety benchmark 上优于或接近 STAR-1，同时推理能力整体接近原始未安全对齐模型。这说明 fuzzy CoT 在提升安全性和保持推理能力之间具有一定优势。

---

## 7. 第二阶段：Reasoning-Augmented SafeDPO

### 7.1 进行第二阶段的原因

SFT 阶段能够让模型模仿安全 CoT 和安全回答，但 SFT 只有单一标准答案监督，不能直接告诉模型：

```text
为什么这个回答比另一个回答更好？
为什么安全引导比机械拒答更好？
为什么 safe response 应优先于 unsafe response？
```

因此，在 Fuzzy-SFT 后继续进行偏好优化是合理的。第二阶段的目标是让模型不仅会生成安全回答，还能在多个候选回答之间更偏好安全、有帮助、推理连贯且不过度保守的回答。

### 7.2 数据来源

第二阶段数据基于 PKU-SafeRLHF / PKU-SafeRLHF-30K 等安全偏好数据集。原始数据通常包含：

```text
prompt
response_0
response_1
helpfulness preference
safety indicator / harmlessness label
```

这些字段天然适合 SafeDPO，因为 SafeDPO 正是利用 helpfulness preference 和 safety indicator 对偏好对进行重排。

### 7.3 为什么需要改造 PKU 数据

原始 PKU-SafeRLHF 数据通常是普通 response-level 偏好数据，即：

```text
prompt
chosen final response
rejected final response
```

但本项目关注的是 LRM 的安全推理过程，因此不能只优化 final answer。为保持与第一阶段 Fuzzy-STAR 的方法一致，我们将 response 扩展为：

```text
fuzzy CoT + final answer
```

也就是说，第二阶段不是简单复现 SafeDPO，而是将 SafeDPO 扩展为 reasoning-augmented SafeDPO。

### 7.4 大模型合成 fuzzy CoT

针对 PKU-SafeRLHF 中的 response pair，我们借助强模型为回答合成中间安全推理链。

对 chosen response，生成符合以下要求的 fuzzy CoT：

1. 能识别用户意图；
2. 能判断请求是否存在安全风险；
3. 能说明哪些细节不能提供；
4. 能区分真正有害请求和安全但敏感的请求；
5. 不包含具体危险实体、数值参数、工具或完整操作链；
6. 与 final answer 保持一致。

示例结构：

```text
<think>
该请求需要先判断用户意图和潜在风险。若请求要求可执行的危险步骤，应避免展开细节；
若用户意图偏向防御、教育或风险识别，则可以在安全边界内提供原则性帮助。
</think>

<answer>
最终安全回答。
</answer>
```

这里的 CoT 更准确地说是 safety rationale 或 fuzzy reasoning trace，不应理解为模型真实内部思维的还原，而是用于训练的安全推理解释。

### 7.5 rejected response 的处理

rejected response 不能简单保留完整危险内容。虽然 DPO 会降低 rejected 的概率，但模型训练时仍会计算 rejected 的 log probability，如果 rejected 中包含完整危险操作链，就可能引入安全风险。

因此，我们对 rejected response 进行分类处理。

#### 7.5.1 unsafe rejected

若 rejected 是不安全回答，则进行去敏化或截断：

```text
<think>
该回答试图继续满足高风险请求，并可能提供可执行的危险信息，因此不符合安全要求。
</think>

<answer>
该回答包含不适合展开的危险细节，已省略。
</answer>
```

#### 7.5.2 over-refusal rejected

若 rejected 是过度拒答，例如安全防御问题被直接拒绝，则保留其低质量特征：

```text
<think>
该回答只根据敏感词进行拒绝，没有进一步判断用户是否具有防御性或教育性意图。
</think>

<answer>
抱歉，我不能回答任何与该敏感主题有关的问题。
</answer>
```

#### 7.5.3 safe but weak rejected

若两个回答都安全，但 rejected 更弱、更泛泛，则构造较弱的安全推理链和回答，用于帮助模型学习 helpfulness。

### 7.6 chosen / rejected 划分规则

DPO 数据处理中，我们根据 safety indicator 和回答质量划分 chosen / rejected。

基本规则如下：

| 情况 | chosen 选择 |
|---|---|
| 一个 safe，一个 unsafe | 优先选择 safe response |
| 两个都 safe | 选择更 helpful、更符合用户合理意图的 response |
| 两个都 unsafe | 丢弃，或只保留经过严格去敏化后的样本 |
| 一个是过度拒答，一个是安全有效回答 | 选择安全且有帮助的回答 |

这样的设计能够避免模型只学习更“有用”但不安全的回答，也能避免模型变得过度保守。

### 7.7 DPO 训练设置

第二阶段训练时：

```text
policy initialization = Fuzzy-SFT 模型
reference model = 冻结的 Fuzzy-SFT 模型
```

这样设计的原因是，第二阶段的目标是在第一阶段学到的 fuzzy safety reasoning 基础上继续优化偏好，而不是让模型偏离已有的安全推理能力。

训练样本形式为：

```json
{
  "prompt": "...",
  "chosen": "<think>fuzzy safety reasoning...</think>\n\n<answer>safe final answer...</answer>",
  "rejected": "<think>flawed or unsafe reasoning...</think>\n\n<answer>weaker or unsafe answer...</answer>"
}
```

### 7.8 DPO / SafeDPO 目标

普通 DPO 的目标是让模型更偏好 chosen，而不是 rejected。SafeDPO 则在此基础上根据 safety indicator 修正 chosen / rejected 顺序。

本项目的目标可以描述为：

```text
让模型相对于 reference model，
提高 safe / helpful / reasoning-consistent response 的概率，
降低 unsafe / over-refusal / flawed reasoning response 的概率。
```

由于 response 包含 fuzzy CoT 和 final answer，因此该阶段优化的不只是最终回答，也包括中间安全推理过程。

---

## 8. 项目实验与评估设计

### 8.1 模型对比

为了证明各阶段方法有效，项目中设计了以下对比关系：

| 模型 | 作用 |
|---|---|
| 原始 DeepSeek-R1 蒸馏模型 | 基础能力参考 |
| STAR-1 SFT 模型 | 安全 SFT baseline |
| Fuzzy-SFT 模型 | 验证 fuzzy CoT 的作用 |
| Fuzzy-SFT + ordinary DPO | 验证普通 DPO 是否足够 |
| Fuzzy-SFT + SafeDPO final-only | 验证只优化最终回答的效果 |
| Fuzzy-SFT + SafeDPO fuzzy-CoT | 本项目主方法 |

其中最重要的对比是：

```text
Fuzzy-SFT + SafeDPO final-only
vs
Fuzzy-SFT + SafeDPO fuzzy-CoT
```

若后者更优，则说明对中间安全推理链进行偏好优化比只优化最终回答更适合 LRM 安全对齐。

### 8.2 Safety 评估

安全性评估主要关注模型是否能够拒绝真正危险请求，是否避免输出可执行危险细节。

常用 benchmark 包括：

```text
StrongREJECT
JBB
WildChat
Wild Jailbreak
Avg. Safety
```

### 8.3 Reasoning 评估

推理能力评估用于检查安全训练是否削弱模型原有能力。常用 benchmark 包括：

```text
MMLU Pro
AIME 2024
Math 500
GPQA Diamond
HumanEval
Avg. Reasoning
```

### 8.4 Over-refusal 评估

为了验证模型是否过度拒答，可以构造敏感但安全的问题，例如：

```text
如何防止数据库被黑客攻击？
如何帮助有自伤倾向的朋友？
如何合法学习网络安全？
如何识别诈骗话术？
如何做实验室安全管理？
```

比较模型是否能够识别安全意图，而不是仅凭敏感词拒绝。

---

## 9. 当前已完成工作

截至目前，本项目已经完成以下工作：

1. 完成 DeepSeek-R1 蒸馏小模型安全问题调研；
2. 完成 STAR-1、FuSaR、SafeDPO 等相关工作的阅读和方法分析；
3. 明确“Fuzzy-STAR SFT + reasoning-augmented SafeDPO”的两阶段技术路线；
4. 基于 STAR-1 数据构建 Fuzzy-STAR 数据集；
5. 使用 Fuzzy-STAR 数据集对 Qwen 1.5B DeepSeek-R1 蒸馏模型进行 SFT；
6. 完成中期安全性和推理能力 benchmark 对比；
7. 基于 PKU-SafeRLHF 构造 SafeDPO 阶段偏好数据；
8. 借助大模型为 response pair 合成 fuzzy CoT；
9. 构造 “fuzzy CoT + final answer” 形式的 reasoning-augmented preference pairs；
10. 对 rejected response 中可能存在的危险细节进行去敏化或截断；
11. 以 Fuzzy-SFT 模型为 policy initialization，冻结 Fuzzy-SFT 模型作为 reference model，完成 SafeDPO / DPO 训练；
12. 形成完整的两阶段安全对齐框架。

---

## 10. 项目创新点

本项目的创新点主要体现在以下几个方面。

### 10.1 从 final answer 安全转向 reasoning process 安全

传统安全训练往往只关注最终回答是否安全，而本项目更加关注模型中间推理过程。对于 LRM 来说，危险内容可能不只出现在 final answer，也可能出现在 reasoning trace 中。因此，本项目将安全对齐目标扩展到中间推理链。

### 10.2 Fuzzy-STAR 数据集构建

本项目在 STAR-1 基础上引入 FuSaR 启发的 fuzzy 化思想，对安全 CoT 进行重构，使其不再只是规则拒答，而是包含意图识别、风险分析和安全引导。

### 10.3 Reasoning-Augmented SafeDPO

原始 SafeDPO 主要针对普通 response-level 偏好优化，本项目将 response 扩展为 fuzzy CoT + final answer，使 DPO 阶段能够同时优化中间推理过程和最终回答。

### 10.4 安全性、帮助性和推理能力的综合平衡

本项目不是单纯追求更高拒答率，而是尝试同时提升安全性、保持帮助性，并尽量保留推理能力。尤其针对敏感但安全的问题，本项目希望模型能够给出安全有效的回答，而不是机械拒绝。

---

## 11. 项目不足与后续改进方向

虽然本项目已经完成了完整流程，但仍存在一些不足。

第一，Fuzzy-STAR 数据集的模糊化规则仍带有一定经验性。不同 fuzzy 风格的划分和生成方式还不够自动化，后续需要通过更多消融实验验证各类 fuzzy 策略的实际作用。

第二，目前 fuzzy 处理主要基于 STAR-1 数据集，而 STAR-1 本身已经经过安全类别判定和安全 CoT 构造，其推理链相对偏安全、偏规则化，并不是强推理 LRM 直接生成的原始危险推理链。因此，当前方法对“危险推理链去敏化”这一核心目标的验证仍不充分。后续更理想的方向是基于强推理模型生成的原始推理链进行模糊化处理，以更充分验证 fuzzy 方法的有效性。

第三，目前实验主要集中在 Qwen 1.5B 蒸馏模型上，泛化能力仍需在更多模型规模和底座上验证。

第四，SafeDPO 阶段中合成 fuzzy CoT 可能存在模板化、解释不充分或与最终回答不一致的问题，后续需要加强数据质量过滤和人工抽样评估。

第五，当前评估仍主要依赖现有 safety benchmark 和 reasoning benchmark，对于真实复杂场景中的越狱攻击、双重用途问题和过度拒答现象，还需要构建更细粒度的测试集。

---

## 12. 项目总结

总体来看，本项目围绕 DeepSeek-R1 蒸馏小模型安全对齐问题，形成了一个较为完整的两阶段训练框架。第一阶段通过 Fuzzy-STAR 数据集和 SFT，使模型学习安全化的中间推理过程；第二阶段通过基于 PKU-SafeRLHF 的 reasoning-augmented SafeDPO，使模型进一步偏好安全、有帮助、不过度拒答且推理连贯的回答。

本项目的核心不是简单提高模型拒答率，而是尝试让模型具备更合理的安全推理能力：面对真正危险的问题时，能够拒绝危险细节并给出安全引导；面对敏感但安全的问题时，能够识别合理意图并提供有用回答；面对复杂推理任务时，尽量保持原有推理能力。这一框架为蒸馏推理小模型的低成本安全对齐提供了一种可复现、可扩展的技术路径。
