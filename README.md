# 纯音频单句双情绪识别与时序定位

在线完整图文与数学推导主页：[https://suranchen.github.io/pure-audio-emotion-shift/](https://suranchen.github.io/pure-audio-emotion-shift/)

本研究针对 $16\,\mathrm{kHz}$ 单声道纯音频（不提供文本转写与视觉画面）中的单句双情绪识别与时序边界定位问题，基于 `Qwen2.5-Omni-7B` 微调 $0.6\%$ 参数（$44.55\,\mathrm{M}$），在四套说话人与对白场景互斥的冻结评测基准（合计 $N = 1{,}620$ 条录音）上完成训练与评估。

## 1. 训练方法概览

- **结构化输出与分层 LoRA 架构**：将时间轴按 $0.25\,\mathrm{s}$ 量化为 $161$ 个离散时间词元，并采用因果后置输出序列（先预测两段时间边界与分段情绪及韵律变化方向，末尾给出切换判别）。主干冻结基础上，保持音频编码器底层（卷积层与第 $0$–$23$ 层）参数不变，在音频编码器顶层（第 $24$–$31$ 层与跨模态映射层，$3.03\,\mathrm{M}$）及语言解码器（第 $0$–$27$ 层，$40.37\,\mathrm{M}$）挂载 LoRA（$r = 16,\ \alpha_{\mathrm{LoRA}} = 32$），并独立更新 $161$ 个时间词元嵌入与输出层（$1.15\,\mathrm{M}$）。
- **阶段一（跨段遮蔽有监督微调）**：在解码器全部 $28$ 层施加四维注意力掩码，阻断首段情绪标签对后续解码位置的自回归先验干扰；采用 $1:1$ 正负互补配对微批采样，联合优化切换分类交叉熵、成对逻辑排序损失、逆温度 $\beta = 0.75$ 的时序指数倾斜情感损失 $L_\beta$ 及距离加权时间戳损失。
- **阶段二（物理韵律验证与子群均衡 GRPO）**：以阶段一模型为参考策略 $\pi_{\mathrm{ref}}$（$\beta_{\mathrm{KL}} = 0.05$），每条语音采样 $K = 6$ 条单调时间候选序列，综合双情绪有序全对率与区间交并比 $\overline{\mathrm{IoU}}$、基于基频半音差 $\Delta F_{0,\mathrm{st}}$ 与能量差 $\Delta E_{\mathrm{dB}}$ 的物理韵律一致性奖励 $\tau(X_i) R_{\mathrm{pros}}$，以及跨（语料域 $\times$ 性别）子群的动态均衡权重；推理阶段由独立校准集按目标误报率 $\alpha$ 确定切换判定阈值。

## 2. 四套基准主实验结果

![四库帧级情感定位与双情绪有序全对率主结果对比](assets/fig1_four_benchmarks.png)

**图 1.** 四套冻结纯音频测试集（$N = 1{,}620$）上的帧级定位 $\mathrm{Duration\ F1}$ 与公共四类双情绪有序全对率对比（误差棒为 $2{,}000$ 次说话人整簇 Bootstrap $95\%$ 置信区间）。两阶段训练在四套基准上呈现一致单调提升。

**表 1.** 四套冻结基准端到端主对比（格内数值为 $\mathrm{Duration\ F1}$ / 公共 $4$ 类双情绪有序全对率）。

| 模型或训练阶段 | `RAVDESS` ($480$) | `CREMA-P2` ($480$) | `TED-TTS` ($300$) | `MELD` ($360$) | 四库 $\mathrm{Duration\ F1}$ 均值 | 四库 $4$ 类全对均值 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MiniCPM-o 4.5`（零样本） | $4.4\%\ /\ 0.0\%$ | $1.9\%\ /\ 0.0\%$ | $2.1\%\ /\ 2.5\%$ | $2.0\%\ /\ 0.0\%$ | $2.6\%$ | $0.6\%$ |
| `Kimi-Audio-7B`（零样本） | $11.0\%\ /\ 2.4\%$ | $10.2\%\ /\ 0.6\%$ | $20.6\%\ /\ 5.4\%$ | $7.4\%\ /\ 0.7\%$ | $12.3\%$ | $2.3\%$ |
| `Qwen2.5-Omni-7B`（零样本） | $17.8\%\ /\ 3.0\%$ | $15.9\%\ /\ 0.0\%$ | $35.8\%\ /\ 2.9\%$ | $29.1\%\ /\ 2.8\%$ | $24.6\%$ | $2.2\%$ |
| 仅语言侧 LoRA（冻结声学编码器） | $63.6\%\ /\ 38.1\%$ | $52.5\%\ /\ 31.0\%$ | $69.6\%\ /\ 61.3\%$ | $40.6\%\ /\ 6.2\%$ | $56.6\%$ | $34.1\%$ |
| 阶段一：跨段遮蔽反事实微调 | $66.8\%\ /\ 50.0\%$ | $63.5\%\ /\ 51.2\%$ | $73.7\%\ /\ 72.1\%$ | $43.8\%\ /\ 22.1\%$ | $61.9\%$ | $48.8\%$ |
| 阶段二：物理韵律与子群均衡 GRPO | **$66.6\%\ /\ 52.4\%$** | **$63.5\%\ /\ 53.0\%$** | **$73.9\%\ /\ 71.7\%$** | **$45.4\%\ /\ 24.1\%$** | **$62.3\%$** | **$50.3\%$** |

在目标误报率 $\alpha = 0.10$ 的说话人簇保形校准约束下，完整方案在三库上取得 $39.7\%$ 有序全对率与 $93.3\%$ 特异度（GRPO 阶段净增 $+10.1\,\mathrm{pp}$），四库边界 $\mathrm{mIoU}$ 均达到 $74.8\%$–$77.9\%$，并在 $60$ 对同文本反事实测试中取得 $+30.0\,\mathrm{pp}$ 净声学检出（语义复刻率降至 $5.0\%$）。

## 3. 详细实验文档与参考文献

- 在线实验报告（含全部训练配置、消融与公式渲染）：[https://suranchen.github.io/pure-audio-emotion-shift/](https://suranchen.github.io/pure-audio-emotion-shift/)
- 数学形式化与统计推导：[docs/mathematical_formulation_and_proofs.md](docs/mathematical_formulation_and_proofs.md)
- 实验汇总指标文件：`data/main_four_benchmarks_ablation_metrics.csv` 与 `data/main_conformal_and_theory_audit.csv`

### 参考文献

- **Mohamed, M., Hansen, J. H. L., & Tan, Z.-H. (2026).** *Finding Emotions Where They Belong: Rethinking Audio Emotion Recognition through Masked Temporal Affective Grounding.* [arXiv:2609.32804](https://arxiv.org/abs/2609.32804v1)
- **Pang, J., et al. (2026).** *Minimax-Gap Balanced Training for Multilingual Speech Emotion Recognition.* *Interspeech 2026.* [arXiv:2603.21050](https://arxiv.org/abs/2603.21050v3)
- **Wang, D., Liu, S., Meng, H., et al. (2026).** *EmotionThinker: Prosody-Aware Reasoning and Reinforcement Learning for Speech Emotion Recognition.* *ICLR 2026.* [arXiv:2601.15668](https://arxiv.org/abs/2601.15668v2)
