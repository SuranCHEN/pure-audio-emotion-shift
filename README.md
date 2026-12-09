# 纯音频单句双情绪识别与时序定位（近两周研究跟进小结）

在线展示网页：[https://suranchen.github.io/pure-audio-emotion-shift/](https://suranchen.github.io/pure-audio-emotion-shift/)

这两周的任务聚焦于 **$16\,\mathrm{kHz}$ 纯音频单句双情绪识别与时序定位**（无文本转写、无视觉画面）。我以 `Qwen2.5-Omni-7B` 为主干，通过分层低秩微调（LoRA）与两阶段训练（仅微调 $0.6\%$ 参数，$44.55\,\mathrm{M}$），完成了四套冻结测试集（$N = 1{,}620$）上的端到端建模、消融分析与纯声学反事实检验。

## 1. 我设计的核心方案

- **结构化时间 token 与分层 LoRA 架构**：我将连续时间轴按 $0.25\,\mathrm{s}$ 量化为 $161$ 个离散时间 token，并把输出序列改为“先定位两段时间区间与情绪、再判别是否切换”的因果后置格式。微调时冻结音频编码器底层（卷积层与第 $0$–$23$ 层），只对音频编码器顶层（第 $24$–$31$ 层与跨模态映射层，$3.03\,\mathrm{M}$）和语言解码器（第 $0$–$27$ 层，$40.37\,\mathrm{M}$）挂载 LoRA（$r = 16,\ \alpha_{\mathrm{LoRA}} = 32$），并独立训练 $161$ 个时间 token 的嵌入与输出层（$1.15\,\mathrm{M}$）。
- **阶段一（全层跨段遮蔽与配对 SFT）**：我在语言解码器全部 $28$ 层施加四维注意力掩码，阻断首段情绪标签 token 对后续解码位置的干扰，并按 $1:1$ 配对微批联合优化切换分类交叉熵、成对逻辑排序损失、逆温度 $\beta = 0.75$ 的时序指数倾斜损失 $L_\beta$ 及距离加权时间戳损失。
- **阶段二（物理韵律验证与子群均衡 GRPO）**：我以阶段一权重作参考策略 $\pi_{\mathrm{ref}}$（$\beta_{\mathrm{KL}} = 0.05$），每条语音采样 $K = 6$ 条单调时间候选轨迹，将双情绪有序全对与边界 $\overline{\mathrm{IoU}}$、基于半音基频差 $\Delta F_{0,\mathrm{st}}$ 与能量差 $\Delta E_{\mathrm{dB}}$ 的物理韵律一致分 $\tau(X_i) R_{\mathrm{pros}}$ 以及 $6$ 个（语料域 $\times$ 性别）子群动态均衡权重融入策略优化。

## 2. 主要成果与四套测试集表现

![四库帧级情感定位与双情绪有序全对率主结果对比](assets/fig1_four_benchmarks.png)

**图 1.** 四套冻结纯音频测试集（$N = 1{,}620$）上的帧级定位 $\mathrm{Duration\ F1}$ 与公共四类双情绪有序全对率对比（误差棒为 $2{,}000$ 次说话人整簇 Bootstrap $95\%$ 置信区间）。我的两阶段训练方案在全部四个基准上实现一致显著提升。

**表 1.** 四套冻结基准端到端主对比（格内数值为 $\mathrm{Duration\ F1}$ / 公共 $4$ 类双情绪有序全对率）。

| 模型或训练阶段 | `RAVDESS` ($480$) | `CREMA-P2` ($480$) | `TED-TTS` ($300$) | `MELD` ($360$) | 四库 $\mathrm{Duration\ F1}$ 均值 | 四库 $4$ 类全对均值 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MiniCPM-o 4.5`（零样本） | $4.4\%\ /\ 0.0\%$ | $1.9\%\ /\ 0.0\%$ | $2.1\%\ /\ 2.5\%$ | $2.0\%\ /\ 0.0\%$ | $2.6\%$ | $0.6\%$ |
| `Kimi-Audio-7B`（零样本） | $11.0\%\ /\ 2.4\%$ | $10.2\%\ /\ 0.6\%$ | $20.6\%\ /\ 5.4\%$ | $7.4\%\ /\ 0.7\%$ | $12.3\%$ | $2.3\%$ |
| `Qwen2.5-Omni-7B`（零样本） | $17.8\%\ /\ 3.0\%$ | $15.9\%\ /\ 0.0\%$ | $35.8\%\ /\ 2.9\%$ | $29.1\%\ /\ 2.8\%$ | $24.6\%$ | $2.2\%$ |
| 仅语言侧 LoRA（冻结声学编码器） | $63.6\%\ /\ 38.1\%$ | $52.5\%\ /\ 31.0\%$ | $69.6\%\ /\ 61.3\%$ | $40.6\%\ /\ 6.2\%$ | $56.6\%$ | $34.1\%$ |
| 阶段一：跨段遮蔽反事实微调 | $66.8\%\ /\ 50.0\%$ | $63.5\%\ /\ 51.2\%$ | $73.7\%\ /\ 72.1\%$ | $43.8\%\ /\ 22.1\%$ | $61.9\%$ | $48.8\%$ |
| 阶段二：物理韵律与子群均衡 GRPO | **$66.6\%\ /\ 52.4\%$** | **$63.5\%\ /\ 53.0\%$** | **$73.9\%\ /\ 71.7\%$** | **$45.4\%\ /\ 24.1\%$** | **$62.3\%$** | **$50.3\%$** |

- **帧级定位与边界精度**：四库 $\mathrm{Duration\ F1}$ 从零样本底座的 $24.6\%$ 提升至 **$62.3\%$**（$+37.7\,\mathrm{pp}$），双情绪有序全对率从 $2.2\%$ 跃升至 **$50.3\%$**（$+48.1\,\mathrm{pp}$），四库边界交并比 $\mathrm{mIoU}$ 均达到 **$74.8\%$–$77.9\%$**，变点中位时间误差仅为 **$0.07$–$0.16\,\mathrm{s}$**，单调时间格式合规率达到 **$100.0\%$**。
- **可控误报率下的纯声学增益**：在目标误报率 $\alpha = 0.10$ 的保形校准约束下，三库有序全对率达到 **$39.7\%$**（特异度 **$93.3\%$**，GRPO 阶段净增 $+10.1\,\mathrm{pp}$）；在 $60$ 对同文本反事实测试中，净声学检出从 $-3.3\,\mathrm{pp}$ 提升至 **$+30.0\,\mathrm{pp}$**，语义复刻率降至 **$5.0\%$**。

## 3. 详细展示与参考工作

- 在线展示网页（含训练方案、全部实验图表与数学公式）：[https://suranchen.github.io/pure-audio-emotion-shift/](https://suranchen.github.io/pure-audio-emotion-shift/)
- 训练目标数学推导附注：[docs/mathematical_formulation_and_proofs.md](docs/mathematical_formulation_and_proofs.md)

### 参考文献

- **Mohamed, M., Hansen, J. H. L., & Tan, Z.-H. (2026).** *Finding Emotions Where They Belong: Rethinking Audio Emotion Recognition through Masked Temporal Affective Grounding.* [arXiv:2609.32804](https://arxiv.org/abs/2609.32804v1)
- **Pang, J., et al. (2026).** *Minimax-Gap Balanced Training for Multilingual Speech Emotion Recognition.* *Interspeech 2026.* [arXiv:2603.21050](https://arxiv.org/abs/2603.21050v3)
- **Wang, D., Liu, S., Meng, H., et al. (2026).** *EmotionThinker: Prosody-Aware Reasoning and Reinforcement Learning for Speech Emotion Recognition.* *ICLR 2026.* [arXiv:2601.15668](https://arxiv.org/abs/2601.15668v2)
