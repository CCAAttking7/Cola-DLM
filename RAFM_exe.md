# RAFM: Reasoning-Anchored Flow Matching

> 最后更新：2026-05-24
> 目标会议：ICLR 2027
> 基座模型：Cola DLM (ByteDance Seed, 2026, arXiv:2605.06548)

---

## 三幕叙事结构

```
Act 1: 诊断 — 连续 dLLM 的梯度路径语义损耗 (Exp A)
    ↓
Act 2: 方法 — RAFM 锚点约束机制 + 5 组对照训练 (Stage 1)
    ↓
Act 3: 证据 — 解释器实验 + 消融 (Stage 2)
```

---

## Act 1: 诊断 — 为什么 dLLM 需要轨迹约束？

### 核心问题

连续潜空间扩散语言模型（dLLM）存在一个结构性的训练-推理鸿沟：

1. **训练目标与语义目标不对齐**：FM 的 embedding MSE 最小化不等于语义质量最大化。
2. **中间轨迹语义盲目**：去噪过程的中间步 x-prediction 不承载推理结构——模型只是在"降噪"，而非"推理"。
3. **可解释性缺失**：无法像 AR 模型的 CoT 那样逐 token 追踪推理过程。

### 独特动机：梯度路径语义损耗

> **这是 RAFM 区别于其他 dLLM 微调方法的核心诊断贡献。**

- AR 模型：CE 损失直接作用于离散 token 分布，梯度方向直接对应语义修正方向。
- 连续 dLLM：FM 损失作用于 latent velocity (16 维向量)，经过 VAE 解码器的非线性映射后才产生语义。FM 梯度方向和语义质量梯度方向可能接近正交。
- **这是连续扩散模型独有的 pathology**——在 token 级扩散模型（LLaDA, Dream）中不存在，因为它们的损失直接作用于 token 空间。

### 实验 A：梯度路径语义损耗测量

**状态**：🔄 进行中

**方法**：
- 200 条 GSM8K 样本
- Cola DLM: 计算 ∂L_FM/∂(v_pred) 和 ∂L_CE/∂(v_pred)（通过 VAE 解码器反传）的余弦相似度
- AR 基线 (GPT-2 medium): 计算两个 batch 的 ∂L_CE/∂(hidden) 的余弦相似度作为"语义一致梯度"的参考值
- Welch t-test 比较两组余弦相似度

**决策表**：

| 结果 | 行动 |
|------|------|
| Cola FM-CE cos_sim ≪ AR CE-CE cos_sim, p<0.01 | **强 Figure 1**，梯度路径损耗被实验证实 |
| 差异不显著 | 弱化梯度损耗 claim，转向"中间步语义盲目"作为主 motivation |
| 差异反向（Cola > AR）| 实验结果不支持当前叙事，需重新思考 motivation |

**产出**：Figure 1 的核心素材——梯度余弦相似度对比图。

---

## Act 2: 方法 — RAFM 锚点约束

### 方法概要

在标准 FM 损失基础上，约束中间 block 的 x-prediction 向 CoT 步骤的语义编码靠拢：

```
L = L_FM + λ · L_anchor

L_anchor = (1/K) Σ_b Σ_t w(t) · MSE( mean_pool(x̂₀^(b,t)), Enc(step_b) )

其中:
  x̂₀^(b,t) = z_t - t · v_pred          — 对干净 latent 的估计
  Enc(step_b) = VAE_encode(step_b).mean(dim=0)  — 步骤语义锚点
  w(t) = exp(-(t-0.5)² / σ²)            — 高斯时间核，强调中期
```

**锚点损失形式（由 Stage 0 实验 C/D 确定）**：
- 损失函数：**MSE**（实验 C 表明 cos 和 MSE 信号均存在；MSE 更简单稳定）
- 锚点来源：**VAE mean pooling**（实验 C: cross-modal gap=+0.125, p<0.0001, d=0.69）
- 时间权重：**高斯核**（σ=0.05, 中心 t=0.5）
- λ 值：**0.1**（实验 D 验证可行）

### Stage 0 诊断实验（已完成）

| 实验 | 状态 | 结论 |
|------|------|------|
| A: 梯度路径损耗 | 🔄 进行中 | 待定 |
| B: 锚点信号 gap | 🚫 受阻 | Cola DLM GSM8K≈0%，无法分组。移至 Stage 1 后 |
| C: VAE 语义区分度 | ✅ 完成 | VAE 可做 content anchor，不能做 correctness signal |
| D: 锚点梯度验证 | ✅ 完成 | 梯度有效 (mean |g|=3.06), FM 稳定 (1.43→0.61) |
| D-control: λ=0 | ✅ 完成 | FM 训练本身也减小 anchor 距离 (-58%)，anchor 独立贡献待 Stage 1 验证 |

### Stage 0.5: CoT SFT 预验证

**状态**：⏳ 待执行

**目标**：在投入完整 Stage 1 之前，确认 Cola DLM 基模型在 CoT 数据 + FM 训练下能学到推理能力。

**方法**：500-1000 条 GSM8K CoT 数据，纯 FM 训练 (λ=0)，1000-2000 步。

**决策表**：

| GSM8K Acc | 行动 |
|-----------|------|
| >10% | 进入 Stage 1 |
| 5-10% | 进入 Stage 1，但需更多训练步数 / 更大数据量 |
| <5% | 🛑 基座太弱，需换模型或换任务 |

### Stage 1: 主实验 — 5 组对照

| # | 组名 | 数据 | 损失 | 回答什么问题 |
|---|------|------|------|-------------|
| 1 | Cola DLM (zero-shot) | 无 | 无 | 基座天花板 |
| 2 | GSM8K FM SFT | Q→A | FM | 微调本身有帮助？ |
| 3 | **CoT SFT** (核心基线) | Q→CoT+A | FM | CoT 数据有帮助？ |
| 4 | Endpoint Anchor | Q→CoT+A | FM + anchor(t=0) | 终点约束够吗？ |
| 5 | **RAFM** | Q→CoT+A | FM + full anchor | 轨迹约束有独立价值？ |

**因果推断链**：
```
3 vs 2:  CoT 数据的价值
4 vs 3:  终点锚点 vs 纯 CoT 数据
5 vs 4:  轨迹中间约束 vs 仅终点约束  ← 核心 claim
5 vs 3:  完整 RAFM vs 纯 CoT 数据    ← 支撑 claim
```

**主评测**：GSM8K（主结果）、MATH-500、Countdown
**辅助评测**：MMLU, OBQA（知识保留）、WMT14 BLEU（生成质量）
**机制分析**：收敛速度、anchor distance 变化曲线

**消融**：
1. λ ∈ {0.01, 0.05, 0.1, 0.5}
2. 时间核：均匀 vs 高斯 vs 晚期
3. 锚点 block 数量：全部 vs 最后一个 vs 渐进
4. 对齐策略：过滤步骤数 vs 插值 vs padding
5. 锚点编码：VAE mean pool vs 外部编码器 (MiniLM)

### Stage 2: 解释器实验

**目标**：证明 RAFM 的中间轨迹包含可解码的推理步骤——这是独立于准确率的、证明"轨迹约束"独特价值的证据。

**方法**：
- 训练解释器：冻结 GPT-2 small + cross-attention adapter
  - Adapter: 2 层 transformer，将 x̂₀^(b) ∈ R^(block_size × 16) 映射为 hidden states
  - GPT-2: 用 cross-attention 读取 adapter 输出，自回归解码为文本
- 训练数据：1000 条 GSM8K 样本，ground truth = 对应步骤文本

**三组对照**：
| 组 | x̂₀ 来源 | 预期 ROUGE-L |
|---|---------|-------------|
| Cola DLM (zero-shot) | 标准推理轨迹 | 低（baseline） |
| CoT SFT | CoT 数据 + FM 训练的轨迹 | 中（有 CoT 数据但不保证轨迹质量） |
| RAFM | CoT 数据 + FM + anchor 训练的轨迹 | **高**（关键假设） |

**评估**：
- ROUGE-L（自动）
- 人工评估：3 annotators × 100 samples，判断解码文本是否包含正确推理步骤
- 消融：不同 block 位置的可解释性梯度

**判断**：若 RA-FM ROUGE-L > CoT SFT ROUGE-L（p<0.01），则证明了独立于准确率的轨迹约束价值——即使准确率差距不够大，这也是 oral 级贡献。

---

## Act 3: 风险矩阵与 Contingency Plans

| 风险 | 概率 | 影响 | 缓解 |
|------|------|------|------|
| Exp A 梯度差异不显著 | 中 | 中 | Act 1 转向"中间步语义盲目"叙事；FM-CE gap 仍可作为 Figure 1 的弱版本 |
| CoT SFT 学不到 (acc<5%) | 中 | 极高 | 换基座模型 (LLaDA, Dream)，或换到更简单的推理任务 |
| RA-FM ≈ Endpoint Anchor | 高 | 极高 | **转向 Stage 2**：即使准确率相同，若 RAFM 轨迹更可解释，仍是有效的贡献。叙事从"更好的推理"转为"更透明的推理" |
| RA-FM ≈ CoT SFT | 中 | 极高 | 论文降级为"anchor loss 分析"，不 claim improvement。或放弃 |
| 4090 不够用 | 中 | 中 | 升级到 A100 80GB |

### 如果关键假设全部失败

最坏情况：RA-FM ≈ CoT SFT ≈ Endpoint Anchor，且 Stage 2 解释器也没有显著差异。

**Plan B**：将 RAFM 从"方法论文"转为"分析论文"——
- 主要贡献：对 dLLM 推理训练的系统性诊断（梯度路径损耗 + VAE 语义区分度 + anchor 梯度行为）
- 结论：轨迹约束不足以改善推理，dLLM 推理可能需要根本不同的方法
- 仍然有价值：目前没有人做过这些诊断

---

## 时间线

| 时间 | 工作 | 硬件 |
|------|------|------|
| 第 1 周 | Exp A + CoT SFT 预验证 + 文档完善 | 4090 |
| 第 1-2 周 | 5 组训练管线完善 + eval 脚本 | 4090 |
| 第 2-3 周 | Stage 1 完整 5 组训练 | A100（推荐） / 4090 |
| 第 3-4 周 | 消融实验 + Stage 2 解释器 | A100（推荐） |
| 第 4-5 周 | 分析 + 论文写作 | — |
| 第 6 周 | 初稿完成 | — |

---

## 实验执行状态追踪

```
Stage 0 诊断:
  Exp A (梯度路径):   🔄 进行中 (script written, pending run)
  Exp B (信号 gap):   🚫 受阻 (base model GSM8K≈0%)
  Exp C (VAE 探针):   ✅ 完成 (content-level anchor viable, λ≈0.1)
  Exp D (梯度验证):   ✅ 完成 (gradients alive, FM stable)
  Exp D (λ=0 对照):   ✅ 完成 (FM alone reduces anchor dist -58%)

Stage 0.5 预验证:
  CoT SFT probe:      ⏳ 待执行

Stage 1 主实验:        ⏳ 待 Stage 0.5 通过
Stage 2 解释器:        ⏳ 待 Stage 1 完成
```

---

> **注意**：本文档中所有未标明数据来源的数字（准确率、loss 值、ROUGE-L 等）均为 `[PLACEHOLDER]`，正式提案中应替换为实际结果或明确标记为预期值。
