---
title: 为什么 On-Policy 是 LLM 训练的关键转折点
description: 从 SFT 到 RL、PPO、GRPO 与可验证奖励，梳理 LLM on-policy 训练的核心概念。
---

大语言模型（LLM）的 On-Policy 强化学习，是指让模型从**自身当前策略生成的数据**中学习并不断改进的训练范式。它是 DeepSeek-R1、OpenAI o1 等推理模型背后的核心技术引擎，也是当前 LLM 后训练（post-training）领域最活跃的研究前沿。本文面向有一定机器学习基础、希望系统了解该方向的技术人员，从基本原理出发，逐层深入算法细节、工程实现与前沿趋势，帮助读者建立从概念到实践的完整知识框架。无论你是准备在现有项目中引入 RL 训练的工程师，还是希望追踪学术前沿的研究者，这篇文档都将为你提供一份系统且可操作的路线图。

---

## 一、引言：为什么 On-Policy 是 LLM 训练的关键转折点

### 1.1 从 SFT 到 RL：LLM 后训练的演进

大语言模型的训练通常分为三个阶段：预训练（pre-training）、监督微调（SFT）和对齐/强化学习。预训练阶段模型通过海量文本学习语言理解能力，SFT 阶段通过指令-回复对让模型学会"听话"，而强化学习阶段则教会模型"好的回答长什么样"——即将模型输出与人类偏好或客观正确性对齐。

2022 年 InstructGPT 的里程碑论文确立了 RLHF（Reinforcement Learning from Human Feedback）的经典管线：先用人类偏好数据训练奖励模型（Reward Model），再用 PPO 算法优化 LLM 策略。这一过程中，模型需要不断从**自身当前策略**采样新的回复，用奖励模型打分，再据此更新参数——这就是典型的 on-policy 训练。

### 1.2 On-Policy vs Off-Policy：一个核心区分

理解 on-policy 和 off-policy 的区别，是把握整个领域的钥匙。

用一个直观的类比：想象你在学习下棋。**On-policy** 相当于你每次都自己下一局完整的棋，根据这局棋的输赢来调整策略——你学习的永远是"自己的错误"和"自己的成功"。**Off-policy** 则相当于你观看别人下的棋谱来学习——你学的是"别人的经验"，但别人的决策模式可能和你完全不同。

在 LLM 语境下：

- **On-policy 方法**（如 PPO、GRPO、REINFORCE）：每一步训练，先用**当前模型**对一批 prompt 生成回复，再对这些回复评分并据此更新模型。训练数据随模型参数实时变化。
    
- **Off-policy 方法**（如标准 DPO）：在一个**固定的偏好数据集**上训练，数据来自某个历史版本的模型或完全不同的模型。训练数据在整个过程中保持不变。
    

这个区分为什么重要？因为它直接影响训练效果的上限。当模型在训练过程中不断进化，它生成回复的分布也在持续变化。如果仍然用旧数据训练，模型学到的信号会逐渐与自身实际行为脱节——这就是所谓的**分布偏移**（distribution shift）问题。On-policy 方法通过始终从当前策略采样，天然地规避了这一问题。

### 1.3 为什么现在是 On-Policy 的时代

2024-2025 年是 on-policy RL for LLM 的爆发期，几个关键事件推动了这一浪潮：

第一，DeepSeek-R1-Zero 证明了一个惊人的结论：仅靠 on-policy RL（GRPO）配合可验证奖励（答案对错的二值信号），模型就能自发涌现出复杂的推理能力，包括自我反思、纠错和多步推导，完全不需要人工标注推理过程。

第二，多项实证研究系统性地揭示了 online 和 offline 方法之间的性能差距。Cameron Wolfe 等人的深度分析表明，on-policy 方法在可验证任务上显著优于 offline 对标方案，且这一优势在模型能力越强时越明显。

第三，开源基础设施的成熟（veRL、OpenRLHF、TRL 等）大幅降低了 on-policy 训练的工程门槛，使得中等规模的团队也能复现相关实验。

---

## 二、核心概念与基本原理

### 2.1 策略梯度：On-Policy RL 的数学基础

On-policy RL 的所有算法，本质上都是**策略梯度**（Policy Gradient）方法的变体。核心思想可以用一句话概括：让好的回复更可能被生成，让差的回复更不可能被生成。

在 LLM 场景下，"策略"π_θ 就是语言模型本身——给定一个 prompt x，它输出回复 y 的概率分布。最基本的策略梯度（REINFORCE 算法）的更新公式为：

> ∇J(θ) = E[∇log π_θ(y|x) · (R(x,y) - b)]

$$\nabla J(\theta) = \mathbb{E}\left[\nabla \log \pi_\theta(y|x) \cdot \left(R(x,y) - b\right)\right] \tag{1}$$

其中 R(x,y) 是回复 y 的奖励，b 是一个基线（baseline），用于降低梯度的方差。直觉上，如果某个回复获得了高于平均水平的奖励（R > b），就增大该回复的生成概率；反之则降低。

这个公式看似简单，但从它出发衍生出了整个 on-policy 算法族。不同算法之间的区别，主要在于三个维度：**如何估计优势（advantage）**、**如何约束策略更新幅度**、**如何设计奖励信号**。

### 2.2 从 REINFORCE 到 PPO：稳定性的追求

最原始的 REINFORCE 算法有一个致命弱点：**方差极高**。因为它用单次采样的回报来估计梯度，就像你只下一盘棋就总结整局策略一样，偶然性太大。

为了降低方差，引入了两个关键技术：

**Actor-Critic 架构**：训练一个额外的"评论家"模型（Critic / Value Model），专门预测"在当前状态下，未来的期望回报是多少"。有了这个基线，策略梯度只需要关注"实际回报比预期好了多少"（即优势函数 Advantage），方差大幅降低。

**信赖域约束**：模型每一步更新不能太大，否则可能"跳"到一个很差的策略区域。PPO（Proximal Policy Optimization）通过 clipped surrogate objective 来实现这一点：将新旧策略的概率比值裁剪在 [1-ε, 1+ε] 范围内，防止单步更新过于激进。

PPO 正是因为在方差控制和更新稳定性之间找到了良好平衡，才成为了 LLM RLHF 的事实标准长达数年之久。

### 2.3 奖励信号的两大来源

On-policy 训练中，奖励信号告诉模型"什么是好的回复"。当前主流有两种奖励来源：

**奖励模型****（****Reward Model****）**：一个独立训练的模型，接受 prompt 和回复作为输入，输出一个标量分数。奖励模型通过人类偏好数据（"A 回复比 B 回复好"）训练得到。优势是适用于任何任务（写作、对话、创意等），劣势是自身可能存在偏差（如偏好更长的回复）。

**可验证奖励（Verifiable Reward）**：通过确定性规则判断回复的正确性，返回二值信号（1=正确，0=错误）。典型场景包括数学题（答案是否与标准答案一致）、代码（是否通过测试用例）、逻辑推理（结论是否正确）。优势是信号精确无噪声，劣势是仅适用于有明确正确答案的任务。

DeepSeek-R1 的重要发现是：对于推理类任务，可验证奖励就已经足够——不需要复杂的奖励模型，甚至不需要 SFT 阶段，纯 RL 就能训出强大的推理模型。

---

### 2.4 KL 散度约束：不要忘记你是谁

On-policy 训练中有一个常见的失败模式：模型为了追求高奖励，可能生成"讨好"奖励模型但实际质量很差的回复（reward hacking）。例如，模型可能学会输出一堆无意义但奖励模型会给高分的模式化文本。

为了防止这种退化，几乎所有 on-policy 算法都会加入 KL 散度惩罚——衡量当前策略与参考策略（通常是 SFT 后的模型）的偏离程度。当模型"跑太远"时，KL 惩罚会将其拉回，确保模型在对齐过程中不丢失基础能力。

## 三、关键算法详解

这一章是本文的核心，我们将逐一拆解当前最重要的 on-policy 算法。

### 3.1 PPO：经典但沉重的老将

**全称**：Proximal Policy Optimization

**核心机制**：Actor-Critic 架构 + Clipped Surrogate Objective + GAE（Generalized Advantage Estimation）

**在** **LLM** **RLHF** **中的典型部署**需要同时加载四个模型：

|   |   |   |
|---|---|---|
|组件|作用|是否需要训练|
|Policy Model（Actor）|当前待优化的 LLM|是|
|Reference Model|SFT 后的模型快照，用于 KL 惩罚|否（冻结）|
|Reward Model|给回复打分|否（冻结）|
|Value Model（Critic）|预测期望回报，估计优势函数|是|

PPO 的训练循环如下：对每个 batch 的 prompt，用 Policy Model 生成回复（on-policy 采样），用 Reward Model 打分，用 Value Model 计算优势，然后同时更新 Policy 和 Value Model。

**优势**：训练稳定，理论保证好，是 InstructGPT、ChatGPT 等里程碑产品的核心算法。

**劣势**：四模型并行加载导致显存消耗巨大（一个 7B 模型的 PPO 训练可能需要 4×7B = 28B 参数量的显存）；Value Model 的训练本身就不容易，调参复杂；整体工程复杂度高。

### 3.2 GRPO：DeepSeek 的轻量级革新

**全称**：Group Relative Policy Optimization

**提出者**：DeepSeek 团队（首次出现于 DeepSeekMath，在 R1 中大放异彩）

GRPO 的核心创新是**用组内相对排序替代 Value Model**。具体做法：

1. 对每个 prompt，从当前策略采样 K 个回复（如 K=8 或 K=16）
    
2. 用奖励函数对每个回复打分
    
3. 在这 K 个回复中计算归一化优势：A_k = (r_k - mean(r)) / std(r)
    
4. 用 PPO 风格的 clipped objective 更新策略
    

关键的区别在于第 3 步：GRPO 不需要单独的 Critic 模型来估计优势——它直接用同一个 prompt 下多个采样的**相对比较**来代替。这就好比你不需要一个教练告诉你"这步棋好不好"，只要你同时下 K 盘棋，比较哪盘最好就行了。

**优势**：只需要 Policy Model + Reference Model（+ 可选的 Reward Model），显存需求减半；实现简洁，调参更少；在推理任务上效果与 PPO 不相上下。

**劣势**：每个 prompt 需要 K 次采样，推理成本较高；组内标准差归一化可能引入长度偏置和难度偏置（后文详述）。

### 3.3 REINFORCE 与 RLOO：回归简洁

**REINFORCE** 在 LLM 场景中被重新审视，研究者发现一个被忽略的事实：LLM 的 RLHF 场景与传统 RL 有本质不同——模型从强大的预训练权重起步，且每个"episode"只有一步（生成完整回复），因此 PPO 的很多复杂设计（如多步 GAE、复杂的 Critic）可能是过度工程。

REINFORCE 在 LLM 中使用**bandit formulation**：对每个 prompt 生成一个回复，用奖励的移动平均或 batch 平均作为基线，直接计算策略梯度。无需 Critic，无需多步优势估计。

**RLOO**（REINFORCE Leave-One-Out）是 REINFORCE 的改进版本：对每个 prompt 采样 K 个回复，第 k 个回复的基线是其余 K-1 个回复的平均奖励。这种 leave-one-out 基线能显著降低方差，同时保持实现的简洁性。

值得注意的是，GRPO 本质上可以视为 RLOO 的一个变体，区别主要在优势的归一化方式上。

### 3.4 REINFORCE++：无 Critic 的稳定训练

REINFORCE++ 在经典 REINFORCE 基础上引入了三项关键改进，旨在不使用 Critic 的情况下达到 PPO 级别的训练稳定性：

- **Token 级 KL 惩罚**：将 KL 约束细化到每个 token 级别（而非回复级别），提供更精细的正则化
    
- **PPO** **风格的信赖域裁剪**：对策略比率进行 clipping，防止过大更新
    
- **全局优势****归一化**：在整个 batch 而非单个 prompt 组内进行归一化
    

这些看似简单的改动，组合起来形成了一个既高效又稳健的训练方案，在多个基准上展现出了对 prompt 分布变化和奖励模型噪声的良好鲁棒性。

### 3.5 GRPO 的修正变体：Dr. GRPO 与 DAPO

GRPO 虽然简洁有效，但后续研究发现它存在两个隐蔽的偏置问题：

**长度偏置**：GRPO 原始公式中对每个回复的 loss 按长度取平均（除以 |o_k|），这意味着长回复中每个 token 的梯度贡献被稀释，导致模型倾向于生成短回复（或反过来，在某些配置下倾向长回复）。

**难度偏置**：组内标准差归一化（除以 std(r)）意味着所有 prompt 不论难度，对 loss 的贡献被拉到同一量级。这会导致简单题（标准差小，归一化后梯度大）获得过多关注，而真正有学习价值的中等难度题反而被忽视。

**Dr.** **GRPO**（"GRPO Done Right"）通过两个极简修改解决了这些问题：

1. 移除长度归一化（不再除以 |o_k|）
    
2. 移除标准差归一化（只减均值，不除标准差）
    

修改后的优势估计变为：A_k = r_k - mean(r)，简洁得令人惊讶。

**DAPO**（Decoupled Clip and Dynamic Sampling Policy Optimization）则从系统工程的角度对 GRPO 进行了规模化改进，是 ByteDance 团队推出的开源方案。它的关键改进包括：

- **Clip** **解耦**：对"被鼓励"和"被抑制"的回复使用不同的裁剪范围
    
- **动态采样**：根据 prompt 难度自适应调整采样数量
    
- **Token 级 loss masking**：更精细的梯度控制
    

DAPO 在 AIME 2024 等高难度推理基准上展现了优于标准 GRPO 的性能，并被发表为 NeurIPS 2025 Poster。

### 3.6 Scaf-GRPO：脚手架式渐进训练

标准 GRPO 的一个实际问题是：如果 prompt 对模型来说太难（所有 K 个采样全部失败），就完全没有学习信号。这些 hard sample 被浪费了。

Scaf-GRPO（Scaffolded GRPO）采用一种"脚手架"策略：当模型在某个难题上独立学习停滞时，才提供最小化的渐进式提示（hierarchical hints），将不可解的问题转化为有价值的学习信号。这类似教学中的"最近发展区"理论——不是直接给答案，而是搭一个"脚手架"让学生够得着。

实验数据很有说服力：Scaf-GRPO 将 Qwen2.5-Math-7B 在 AIME24 基准上的 pass@1 成绩提升了 44.3%（相对于 vanilla GRPO）。

### 3.7 Online DPO：让离线方法"上线"

标准 DPO 的训练数据是固定的偏好对（chosen/rejected），但可以通过**周期性地用当前模型重新采样**来将其转化为 online 方法。具体流程：

1. 用当前模型对一批 prompt 生成多个回复
    
2. 用奖励模型（或人工）对回复排序，形成新的偏好对
    
3. 在新数据上进行 DPO 训练
    
4. 回到第 1 步，重复
    

这种方法保留了 DPO 实现简单（只需两个模型）、无需 RL 基础设施的优势，同时获得了 on-policy 的好处。NeurIPS 2025 的工作"What Matters in Data for DPO?"甚至发现，Online DPO 在某些配置下本质上退化为对高质量 chosen 回复的监督学习。

---

## 四、关键组成模块与工程架构

### 4.1 On-Policy 训练的流水线

一个完整的 on-policy LLM 训练系统包含以下核心模块：

**Rollout 引擎（生成器）**：负责从当前策略采样回复。这是整个流水线的吞吐瓶颈，因为 LLM 的自回归生成速度远慢于前向/反向传播。现代系统普遍使用 vLLM、SGLang 等高性能推理引擎来加速这一环节。

**奖励计算模块**：对生成的回复进行评分。可以是奖励模型推理，也可以是规则判定（可验证奖励），或者两者混合。

**Trainer（****优化器****）**：接收 rollout 数据和奖励信号，计算策略梯度，更新模型参数。通常使用 FSDP 或 Megatron 等分布式训练框架。

**权重同步模块**：确保 Rollout 引擎使用最新的模型权重。在 veRL 中，Actor 和 Rollout 共享权重内存；在 OpenRLHF 中，采用异步的参数广播机制。

### 4.2 主流开源框架对比

当前生态中有多个成熟的 on-policy RL for LLM 框架，各有侧重：

|   |   |   |   |   |   |
|---|---|---|---|---|---|
|框架|维护方|GitHub Stars|核心优势|支持算法|推理后端|
|**veRL**|ByteDance|12.9k|灵活高效可扩展，单控制器架构|SFT/DPO/GRPO/PPO|vLLM, SGLang|
|**OpenRLHF**|开源社区|高|完整的端到端 RLHF 栈，异步数据流|PPO/DPO/GRPO/REINFORCE++|vLLM|
|**TRL**|Hugging Face|高|与 Transformers 生态深度集成|PPO/DPO/GRPO/RLOO|vLLM|
|**NeMo-RL**|NVIDIA|0.8k|模块化设计，Megatron 原生支持|SFT/DPO/GRPO|vLLM|

如果你的优先级是**快速实验**，TRL 是最低门槛的选择——几行代码就能跑起 GRPO。如果你需要**规模化训练**（70B+ 模型、数百 GPU），veRL 和 OpenRLHF 的分布式架构更为合适。如果你的基础设施基于 NVIDIA Megatron，NeMo-RL 提供了最原生的集成。

### 4.3 Rollout 效率：On-Policy 训练的关键瓶颈

On-policy 训练最大的工程挑战不是梯度计算，而是**生成（rollout）**。以 GRPO 为例，每个 prompt 需要采样 K=8~16 个回复，如果模型是 7B 参数量、回复长度 2048 tokens，每个 training step 就需要生成百万级 token。这个过程通常占据总训练时间的 60-80%。

几种主流的加速策略：

- **高性能推理引擎**：vLLM 的 PagedAttention 和 continuous batching 可以将 rollout 吞吐提升 3-5 倍
    
- **GPU** **协同定位**：veRL 的设计允许训练和推理共享同一组 GPU，避免数据在设备间搬运
    
- **异步****流水线**：OpenRLHF 将 rollout 和训练重叠执行，让 GPU 始终有活干
    
- **投机采样**：用小模型辅助大模型加速生成
    

---

## 五、典型应用场景

### 5.1 推理增强（Reasoning Enhancement）

这是当前 on-policy RL 最耀眼的应用场景。DeepSeek-R1 的训练流程清晰地展示了这条路径：

**阶段一（R1-Zero）**：从 DeepSeek-V3 base 模型出发，仅使用 GRPO + 规则奖励（答案正确性），不经过 SFT。模型自发涌现出了"让我想想"（think step-by-step）、"等等，这里有问题"（self-correction）等推理行为。这个发现的意义是深远的——它证明了推理能力可以通过 RL 从潜在的预训练知识中"激发"出来，而不需要人工标注推理链。

**阶段二（R1）**：在 R1-Zero 基础上加入 SFT 冷启动（使用少量高质量推理链数据），再进行多阶段 RL 训练——先用规则奖励训练推理能力，再用模型奖励训练通用能力。最终得到的 R1 在数学、代码、科学推理等任务上达到了与 OpenAI o1 相当的水平。

后续工作 OpenReasonerZero 验证了这一路径可以在 Qwen2.5、LLaMA 等不同底座上复现，且 Dr. GRPO 等改进算法能进一步提升效果。

### 5.2 安全对齐（Safety Alignment）

RLHF 的原始使命——让模型安全、有用、诚实——依然是 on-policy 方法的核心应用场景。与 offline DPO 相比，on-policy PPO 在安全性上的优势更为显著，因为模型需要学会在"自己可能犯错的场景"中保持安全，而非仅在训练集见过的场景中安全。

### 5.3 Agent 与多轮交互

一个新兴且极具潜力的方向：将 on-policy RL 从单轮问答扩展到多轮 Agent 交互。在这种场景下，LLM 需要学习"何时调用工具"、"如何规划多步操作"、"如何从环境反馈中调整策略"。

veRL 生态中的 verl-agent 项目和 verl-tool 项目正在探索这个方向，使用 GRPO 的变体（如 GiGPO）来训练长视野（long-horizon）的 Agent 策略。

### 5.4 多模态模型

On-policy RL 的思路也被迁移到视觉语言模型（VLM）和图像/视频生成模型中。DanceGRPO 将 GRPO 适配到扩散模型（diffusion model）的训练中，将"组内相对比较"的思路应用于图像生成质量的优化。

---

## 六、On-Policy 方法的优势与局限

### 6.1 核心优势

**规避分布偏移**：这是 on-policy 方法最根本的优势。训练数据始终来自当前策略的分布，模型永远在学习"自己当前最需要改进的地方"。随着训练推进，模型的能力边界不断外扩，训练数据也同步更新——这形成了一个良性循环。

**探索能力强**：on-policy 采样天然具备探索性。模型可能偶然生成一个出人意料的好回复，这个回复会被高奖励标记并强化。在 DeepSeek-R1-Zero 中，这种探索正是推理行为涌现的关键。

**信号时效性**：奖励信号直接反映模型当前状态下的输出质量，不存在"过时信号"的问题。

**无需配对数据**：与 DPO 系列需要严格的偏好对不同，on-policy RL 只需要一个打分函数，数据获取更为灵活。

### 6.2 关键局限

**计算成本高**：这是 on-policy 方法最大的实际瓶颈。每个 training step 都需要做完整的模型推理（rollout），而且 GRPO 类算法还要求每个 prompt 多次采样。粗略估计，同样的训练效果，on-policy 方法的计算量是 offline DPO 的 5-10 倍。

**样本利用率低**：每次 on-policy 采样的数据只用一次就丢弃（严格的 on-policy 要求），不像 off-policy 方法可以反复利用历史数据。虽然 PPO 允许在同一 batch 上做几个 epoch 的更新，但这已经是轻度的"off-policy"了。

**工程复杂度**：需要同时管理生成引擎、训练引擎、奖励模型（或判定器）、权重同步等模块，系统的稳定性和调试难度远高于简单的 SFT 或 DPO。

**奖励设计难题**：对于没有明确正确答案的任务（如开放式对话、创意写作），奖励信号的设计本身就是一个难题。奖励模型的偏差会被 on-policy 训练放大，导致 reward hacking。

**超参数****敏感**：学习率、KL 系数 β、clip 范围 ε、采样数 K、温度等超参数之间存在复杂的交互作用，调参需要大量实验。

### 6.3 混合策略：SIMPLEMIX 的务实路线

面对 on-policy 和 off-policy 各自的优劣，一种务实的方案是**混合使用**。SIMPLEMIX 的研究发现：在 DPO 训练中简单地混合 on-policy 数据（从当前模型采样）和 off-policy 数据（从其他高质量模型采样），就能同时获得两者的优势——on-policy 数据提供探索和分布覆盖，off-policy 数据提供多样性和质量锚定。

---

## 七、实践指南：入门路径与最佳实践

### 7.1 从零开始的推荐路径

**第一步：理论奠基（1-2 周）**

- 阅读 Cameron Wolfe 的 GRPO 深度解析（cameronrwolfe.substack.com/p/grpo），这是当前最好的入门材料之一
    
- 阅读"From REINFORCE to Dr. GRPO"博客（lancelqf.github.io），理清算法族谱的数学联系
    
- 浏览 Sebastian Raschka 的"State of RL for LLM Reasoning"综述
    

**第二步：动手复现（1-2 周）**

- 选择 TRL 框架，在 Qwen2.5-1.5B 或 LLaMA-3.2-3B 上跑 GRPO 实验
    
- 任务选择 GSM8K（小学数学），用答案正确性作为可验证奖励
    
- 观察训练曲线：奖励是否上升？回复长度如何变化？pass@1 是否提升？
    

**第三步：进阶实验（2-4 周）**

- 切换到 veRL 或 OpenRLHF，尝试更大模型（7B）和更难任务（MATH、AIME）
    
- 对比不同算法：GRPO vs Dr. GRPO vs REINFORCE++
    
- 实验不同超参数的影响：采样数 K、温度 τ、KL 系数 β
    

**第四步：深入研究或工程落地**

- 如果走研究方向：关注 RLVR 在非数学领域的泛化、多轮 Agent RL、长推理链控制等开放问题
    
- 如果走工程方向：关注 rollout 效率优化、大模型 RL 的分布式架构、异步训练管线
    

### 7.2 关键训练技巧

**数据方面**：

- 确保 prompt 有**难度多样性**。如果全是简单题，模型很快饱和；如果全是难题，所有采样都失败，没有学习信号
    
- Dr. GRPO 的作者特别强调：数据难度的均衡比算法选择更重要
    
- 对于推理任务，200-500 个精心选择的高质量 prompt 可能就够了（OpenReasonerZero 验证了这一点）
    

**超参数****方面**：

- 采样数 K：通常 8-16 是好的起点。K 太小方差大，K 太大推理成本高
    
- KL 系数 β：从 0.01 开始尝试。β 太小模型容易 reward hack，β 太大模型学不到东西
    
- 学习率：通常比 SFT 小一个量级，1e-6 到 5e-6 是常见范围
    
- Clip 范围 ε：PPO/GRPO 通常用 0.2，DAPO 建议对正负样本解耦
    

**监控方面**：

- 跟踪奖励的均值和方差——奖励上升但方差坍缩可能意味着模式崩塌
    
- 跟踪 KL 散度——KL 持续增大说明模型偏离参考策略太远
    
- 跟踪回复长度——长度异常增长或缩短通常是偏置的信号
    
- 定期做样本检查——机器指标不能替代人工阅读模型的实际输出
    

---

## 八、常见问题与误区

### Q1：On-policy RL 是否真的比 DPO 好？

取决于任务。对于**可验证任务**（数学、代码），on-policy 方法的优势已被多项研究证实。对于**开放式任务**（对话、写作），两者的差距缩小，DPO 的简单性可能更有吸引力。一个实用的策略是：从 DPO 开始快速迭代，确认了方向后再投入 on-policy RL 的基础设施。

### Q2：GRPO 和 PPO 应该选哪个？

对于推理类任务，优先选择 GRPO 或其变体。GRPO 实现更简单、显存更少、在推理任务上效果不逊于 PPO。PPO 的优势在于理论保证更强，且在非常复杂的奖励景观中可能更稳定。但在实践中，GRPO 的变体（特别是 Dr. GRPO 和 DAPO）已经在大多数场景下取代了 PPO。

### Q3：On-policy RL 能从零训出推理能力吗？

DeepSeek-R1-Zero 证明了这一点：从 base 模型出发，不经过 SFT，纯 GRPO + 可验证奖励就能涌现推理行为。但有重要前提：base 模型在预训练阶段必须已经具备了潜在的推理知识。RL 的作用是"激发"和"强化"已有能力，而非"从无到有地创造"。如果 base 模型的预训练数据中缺少数学/推理相关的语料，RL 的效果会大打折扣。

### Q4：可验证奖励的适用范围有多大？

目前被验证有效的场景包括：数学（答案精确匹配）、代码（执行测试用例）、逻辑推理（结论验证）、结构化输出（格式合规性）。对于主观任务（如"这篇文章写得好不好"），仍需依赖奖励模型。一个活跃的研究方向是设计更多领域的可验证奖励，例如"回复是否包含事实性错误"（factuality verification）。

### Q5：显存不够怎么办？

几个实用策略：

- 使用 GRPO 而非 PPO（省掉 Critic 模型，减少约 25-30% 显存）
    
- 使用 LoRA/QLoRA 对策略模型进行参数高效训练
    
- 使用 SPR（Successive Policy Re-weighting）算法，其显存消耗与 SFT 持平
    
- 使用 GPU 协同定位（如 veRL），让训练和推理共享显存
    
- 降低 batch size 或采样数 K（以训练速度换显存）
    

---

## 九、未来发展趋势

### 9.1 从单轮到多轮：Agent RL

当前 on-policy RL 主要处理单轮问答，但 LLM 越来越多地被用作 Agent——需要在多轮交互中规划、调用工具、处理环境反馈。将 GRPO 等算法扩展到多轮场景面临新的挑战：奖励如何分配给每一轮？如何处理极长的 rollout？如何在工具调用中保持探索？verl-agent 和 PipelineRL 等项目正在前沿探索这些问题。

### 9.2 长推理链的控制

随着推理模型的 CoT（Chain-of-Thought）越来越长（动辄数千 token），如何控制推理的"深度"成为新课题。L1 是第一篇研究用 RL 控制推理链长度的工作，核心思想是让模型学会"知道什么时候该停止思考"——在简单问题上快速给出答案，在难问题上深入推理。

### 9.3 异步与 Off-Policy 混合架构

严格的 on-policy 要求每一步都用最新策略采样，导致 rollout 和 training 必须串行执行，GPU 利用率受限。一个趋势是引入**轻度的 off-policy**：允许 rollout 使用稍旧的策略版本，让生成和训练并行进行。veRL 已经在其路线图中规划了异步和 off-policy 架构的支持。

### 9.4 奖励信号的自动化与泛化

如何为更多类型的任务设计可验证奖励？如何减少对人类标注的依赖？几个值得关注的方向包括：

- **Self-play 与自我博弈**：让模型作为自己的对手来生成训练信号（如 SPPO）
    
- **Reasoning** **Reward Model**：用另一个推理模型来评估回复质量（如 RM-R1）
    
- **Process** **Reward Model****（PRM）**：不仅评判最终答案，还评判每一步推理过程的正确性
    

### 9.5 规模化定律

OpenAI、DeepSeek 等团队的实践暗示，RL 训练阶段也存在类似预训练的 scaling law——投入更多计算（更多 rollout、更大 batch、更长训练）能持续提升性能。POLARIS 等工作正在系统性地探索 RL 后训练的规模化规律。

---

## 十、延伸阅读与资源索引

### 综述与教程

- **A Survey of** **Reinforcement Learning** **for Large Reasoning Models**（TsinghuaC3I, 2025）：最全面的 RL for LLM 综述，GitHub 仓库持续更新
    
- **The State of** **Reinforcement Learning** **for** **LLM** **Reasoning**（Sebastian Raschka, 2025）：高质量的行业观察
    
- **From REINFORCE to** **PPO****: The Complete On-Policy** **RL** **Journey**（taewoon.kim, 2025）：从零开始的数学推导教程
    

### 关键论文

- DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning（Nature, 2025）
    
- GRPO: Group Relative Policy Optimization（DeepSeekMath, 2024）
    
- DAPO: An Open-Source LLM Reinforcement Learning System at Scale（NeurIPS 2025）
    
- Dr. GRPO: Understanding R1-Zero-Like Training（2025）
    
- Scaf-GRPO: Scaffolded Group Relative Policy Optimization（arXiv, 2025）
    
- REINFORCE++: Stabilizing Critic-Free Policy Optimization（2025）
    
- Bridging Offline and Online Reinforcement Learning for LLMs（ICLR 2026）
    

### 工具与框架

- veRL: github.com/verl-project/verl（ByteDance, 12.9k stars）
    
- OpenRLHF: github.com/OpenRLHF/OpenRLHF（端到端 RLHF 框架）
    
- TRL: github.com/huggingface/trl（HuggingFace 出品，最易上手）
    
- Unsloth: github.com/unslothai/unsloth（针对消费级硬件优化）
    

---

_本文撰写于 2026 年 3 月，基于截至此时的公开研究成果和工程实践。LLM on-policy_ _RL_ _领域正在快速演进，建议读者关注上述资源的持续更新。_
