# 纯音频单句双情绪识别与时序定位（近两周研究跟进小结）

在线展示网页：[https://suranchen.github.io/pure-audio-emotion-shift/](https://suranchen.github.io/pure-audio-emotion-shift/)

这两周的任务聚焦于 **$16\,\mathrm{kHz}$ 纯音频单句双情绪识别与时序定位**（无文本转写、无视觉画面）。我在 `Qwen2.5-Omni-7B` 上仅微调 $0.6\%$ 参数（$44.55\,\mathrm{M}$），通过分层 LoRA、全解码层跨段遮蔽与物理韵律强化学习（GRPO），在四套冻结测试集（$N = 1{,}620$）上实现了大幅提升。

## 核心性能与训练前后提升总览

**表 1.** 训练前后核心性能总览表（四套冻结测试集 $N = 1{,}620$；括号内分库数值依次为 $\mathrm{Duration\ F1} / \text{公共 4 类双情绪有序全对率}$）。

| 评测指标 / 测试基准 | 训练前：原版底座 | 基线：仅语言侧 LoRA | 阶段一：跨段遮蔽微调 | 训练后：我的完整方案 | 训练前后净提升 ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 四库帧级定位 $\mathrm{Duration\ F1}$（均值） | $24.6\%$ | $56.6\%$ | $61.9\%$ | **$62.3\%$** | **$+37.7\,\mathrm{pp}$** |
| 四库双情绪有序全对率（公共 $4$ 类均值） | $2.2\%$ | $34.1\%$ | $48.8\%$ | **$50.3\%$** | **$+48.1\,\mathrm{pp}$** |
| 四库时序边界交并比 $\mathrm{mIoU}$（均值） | $51.9\%$ | $68.0\%$ | $75.3\%$ | **$76.3\%$** | **$+24.4\,\mathrm{pp}$** |
| 保形门控全对率（$\alpha = 0.10$，三库均值） | $2.0\%$ | $20.0\%$ | $29.5\%$ | **$39.7\%$** | **$+37.7\,\mathrm{pp}$**（特异度 $93.3\%$） |
| $60$ 对同文本纯声学净检出 $\Delta_{\mathrm{CF}}$（$\alpha = 0.10$） | $-3.3\,\mathrm{pp}$ | $+3.3\,\mathrm{pp}$ | $+16.7\,\mathrm{pp}$ | **$+30.0\,\mathrm{pp}$** | **$+33.3\,\mathrm{pp}$**（复刻降至 $5.0\%$） |
| 分库 · `RAVDESS` ($N = 480$) | $17.8\%\ /\ 3.0\%$ | $63.6\%\ /\ 38.1\%$ | $66.8\%\ /\ 50.0\%$ | **$66.6\%\ /\ 52.4\%$** | **$+48.8\ /\ +49.4\,\mathrm{pp}$** |
| 分库 · `CREMA-P2` ($N = 480$) | $15.9\%\ /\ 0.0\%$ | $52.5\%\ /\ 31.0\%$ | $63.5\%\ /\ 51.2\%$ | **$63.5\%\ /\ 53.0\%$** | **$+47.6\ /\ +53.0\,\mathrm{pp}$** |
| 分库 · `TED-TTS` ($N = 300$) | $35.8\%\ /\ 2.9\%$ | $69.6\%\ /\ 61.3\%$ | $73.7\%\ /\ 72.1\%$ | **$73.9\%\ /\ 71.7\%$** | **$+38.1\ /\ +68.8\,\mathrm{pp}$** |
| 分库 · `MELD` ($N = 360$) | $29.1\%\ /\ 2.8\%$ | $40.6\%\ /\ 6.2\%$ | $43.8\%\ /\ 22.1\%$ | **$45.4\%\ /\ 24.1\%$** | **$+16.3\ /\ +21.3\,\mathrm{pp}$** |

![训练前后核心性能与四库双情绪识别提升对比综览图](assets/fig_overview_gain.png)

**图 1.** 训练前后核心性能与四库双情绪识别提升综览。（a）五项核心指标从原版零样本底座、仅语言侧 LoRA 到两阶段完整方案的整体跃升；（b）四个测试集上的公共四类双情绪有序全对率对比（误差棒为 $2{,}000$ 次整说话人簇 Bootstrap $95\%$ 置信区间）。

## 1. 我设计的核心方案

- **结构化时间 token 与分层 LoRA 架构**：将时间轴按 $0.25\,\mathrm{s}$ 量化为 $161$ 个离散时间 token，输出顺序采用“先定位两段时间与情绪、再判别是否切换”的因果后置格式。冻结音频编码器底层（卷积层与第 $0$–$23$ 层），只在音频编码器顶层（第 $24$–$31$ 层与跨模态映射层，$3.03\,\mathrm{M}$）和语言解码器（第 $0$–$27$ 层，$40.37\,\mathrm{M}$）挂载 LoRA（$r = 16,\ \alpha_{\mathrm{LoRA}} = 32$），并独立更新 $161$ 个时间 token 的嵌入与输出层（$1.15\,\mathrm{M}$）。
- **阶段一（全层跨段遮蔽与配对 SFT）**：在解码器全部 $28$ 层施加四维注意力掩码切断首段标签 token 对后续解码位置的传播，按 $1:1$ 配对微批联合优化切换二分类交叉熵、成对逻辑排序损失、逆温度 $\beta = 0.75$ 的时序指数倾斜损失 $L_\beta$ 与距离加权时间戳损失。
- **阶段二（物理韵律验证与子群均衡 GRPO）**：以阶段一模型作参考策略 $\pi_{\mathrm{ref}}$（$\beta_{\mathrm{KL}} = 0.05$），每条语音采样 $K = 6$ 条单调候选轨迹，综合双情绪有序全对、边界 $\overline{\mathrm{IoU}}$、基于半音基频差 $\Delta F_{0,\mathrm{st}}$ 与能量差 $\Delta E_{\mathrm{dB}}$ 的物理韵律一致分 $\tau(X_i) R_{\mathrm{pros}}$ 及跨子群动态均衡权重进行策略更新。

## 2. 详细文档与参考文献

- 在线展示网页（含完整训练配置、模块消融与反事实细节）：[https://suranchen.github.io/pure-audio-emotion-shift/](https://suranchen.github.io/pure-audio-emotion-shift/)
- 训练目标数学推导附注：[docs/mathematical_formulation_and_proofs.md](docs/mathematical_formulation_and_proofs.md)

### 参考文献

- **Mohamed, M., Hansen, J. H. L., & Tan, Z.-H. (2026).** *Finding Emotions Where They Belong: Rethinking Audio Emotion Recognition through Masked Temporal Affective Grounding.* [arXiv:2609.32804](https://arxiv.org/abs/2609.32804v1)
- **Pang, J., et al. (2026).** *Minimax-Gap Balanced Training for Multilingual Speech Emotion Recognition.* *Interspeech 2026.* [arXiv:2603.21050](https://arxiv.org/abs/2603.21050v3)
- **Wang, D., Liu, S., Meng, H., et al. (2026).** *EmotionThinker: Prosody-Aware Reasoning and Reinforcement Learning for Speech Emotion Recognition.* *ICLR 2026.* [arXiv:2601.15668](https://arxiv.org/abs/2601.15668v2)
