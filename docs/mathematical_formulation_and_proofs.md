# 训练目标数学推导附注

## 1. 任务形式化与时间 token 量化

给定 $16\,\mathrm{kHz}$ 单声道纯音频输入 $X$（总时长 $D\,\mathrm{s}$），我将单句双情绪识别与变点检测表述为二元假设检验与时序结构预测问题：

$$H_0:\ C = 0,\quad \Omega = [0, D],\quad z_0 \in \mathcal{Y},$$

$$H_1:\ C = 1,\quad \Omega_1 = [s_1, e_1],\quad \Omega_2 = [s_2, e_2],\quad 0 \le s_1 < e_1 \le s_2 < e_2 \le D,\quad (z_1, z_2) \in \mathcal{Y}^2,\ z_1 \ne z_2.$$

情感类别空间为 $\mathcal{Y} = \{\texttt{anger},\ \texttt{disgust},\ \texttt{fear},\ \texttt{happiness},\ \texttt{neutral},\ \texttt{sadness},\ \texttt{surprise}\}$（$|\mathcal{Y}| = 7$）。我将连续时间按步长 $\Delta t = 0.25\,\mathrm{s}$ 离散化为 $161$ 个独立时间 token：

$$\mathcal{G} = \{\texttt{<|0.00|>},\ \texttt{<|0.25|>},\ \dots,\ \texttt{<|40.00|>}\}, \qquad q(t) = \operatorname{clip}\!\big(0.25\,\operatorname{round}(t / 0.25),\ 0,\ 40\big).$$

## 2. 全解码层四维跨段遮蔽掩码

在主干参数保持冻结条件下，我对音频编码器顶层 $8$ 层（第 $24$–$31$ 层）与跨模态映射层、以及语言解码器全部 $28$ 层（第 $0$–$27$ 层）采用低秩分解更新：

$$W = W_0 + \frac{\alpha_{\mathrm{LoRA}}}{r}\,B A, \qquad r = 16,\quad \alpha_{\mathrm{LoRA}} = 32.$$

为确保第二段情绪标签严格依托音频特征预测，我在辅助前向通道中保持音频编码器特征 $\mathbf{H}_{\mathrm{aud}}$ 与位置编码不变，并在语言解码器全部 $L = 28$ 层施加四维注意力掩码 $M \in \{0, -\infty\}^{B \times H \times T \times T}$：

$$M_{q, c} = \begin{cases} -\infty, & c \in \mathcal{C}_{z_1} \cup \mathcal{C}_{\Delta}\ \land\ q > c, \\ 0, & \text{otherwise}, \end{cases}$$

$$\mathrm{Attention}(Q, K, V) = \mathrm{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V.$$

此处 $\mathcal{C}_{z_1}$ 与 $\mathcal{C}_{\Delta}$ 分别表示首段情绪标签 token 与韵律属性 token 所在的键值列索引。令 $M_{q,c} = -\infty$ 即可切断首段标签对后续全部查询位置的直接或间接传播，由此读出两段解耦的归一化后验分布 $p_1^{\mathrm{mask}}(X)$ 与 $p_2^{\mathrm{mask}}(X)$。

## 3. 阶段一联合目标与指数倾斜损失

记两段情感标签在掩码通道下的负对数似然分别为 $a = \ell_1^{\mathrm{mask}} \ge 0$ 与 $b = \ell_2^{\mathrm{mask}} \ge 0$，我定义逆温度为 $\beta > 0$ 的时序指数倾斜损失：

$$L_\beta(a, b) = \frac{1}{\beta}\log\frac{e^{\beta a} + e^{\beta b}}{2},$$

其双段梯度权重分别为 $w_1 = \sigma(\beta(a - b)) \in (0, 1)$ 与 $w_2 = 1 - w_1 \in (0, 1)$，全程严格为正且自动聚焦于较弱分段；海森矩阵 $\nabla_{(a,b)}^2 L_\beta = \beta w_1 w_2 \begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix} \succeq 0$。第一阶段在 $1:1$ 配对微批 $\mathcal{B}$ 上优化量纲均衡的五项损失和：

$$\mathcal{L}_{\mathrm{total}}(\mathcal{B}) = 1.5\,\overline{\mathcal{L}}_{\mathrm{chg}}(\mathcal{B}) + 1.0\,\mathcal{L}_{\mathrm{rank}}(\mathcal{B}) + 1.0\,\overline{\mathcal{L}}_{\mathrm{emo}}^{\mathrm{mask}}(\mathcal{B}) + 0.25\,\overline{\mathcal{L}}_{\mathrm{time}}^{\mathrm{dist}}(\mathcal{B}) + 0.25\,\overline{\mathcal{L}}_{\mathrm{seq}}^{\mathrm{fmt}}(\mathcal{B}),$$

其中切换逻辑排序损失为（记 $T_{\mathrm{train}}(x) = v_{\mathrm{yes}}(x) - v_{\mathrm{no}}(x)$）：

$$\mathcal{L}_{\mathrm{rank}}(\mathcal{B}) = \frac{1}{|\mathcal{M}(\mathcal{B})|}\sum_{(i^+, i^-) \in \mathcal{M}(\mathcal{B})} \log\!\Big(1 + \exp\!\big(1.5 - [T_{\mathrm{train}}(x_{i^+}) - T_{\mathrm{train}}(x_{i^-})]\big)\Big).$$

## 4. 阶段二物理韵律验证与 GRPO 目标

我以阶段一权重作为参考策略 $\pi_{\mathrm{ref}}$ 并初始化可训练策略 $\pi_\theta$，每条样本 $X_i$ 在 $9$ 个结构化槽位上按温度 $T \in \{0,\ 0.85,\ 1.20\}$ 采样 $K = 6$ 条单调时间轨迹 $\{o_{i,1}, \dots, o_{i,6}\}$。总奖励包含三项核心设计：

1. **端到端结果、边界交并比与倾斜密集奖励**：对切换样本奖励双情绪有序全对、平均区间交并比 $\overline{\mathrm{IoU}}(\hat{\Omega}, \Omega^*)$ 以及倾斜软极小分段得分 $0.60\,R_{\mathrm{tilt}, 1.5}(r_1, r_2)$（$r_r = 0.70\,\mathbb{I}\{\hat{z}_r = z_r^*\} + 0.30\,p_{r,\mathrm{ref}}^{\mathrm{mask}}(z_r^*)$）；对稳态样本采用动态投影对偶乘子 $\lambda_{\mathrm{FP}}^{(t+1)} = \operatorname{clip}\big(\lambda_{\mathrm{FP}}^{(t)} + 0.50(\hat{f}_0^{(t)} - 0.10),\ 0.30,\ 1.40\big)$ 约束假阳性切换率。
2. **波形物理韵律验证**：从原始波形直接提取两段半音基频差 $\Delta F_{0,\mathrm{st}} = 12\log_2(F_{0,2}/F_{0,1})$ 与短时能量差 $\Delta E_{\mathrm{dB}} = E_2 - E_1$，结合声学编码器投影前窗口特征均值余弦距离 $d_{\mathrm{cos}}$ 合成韵律一致分 $R_{\mathrm{pros}}(o, X_i) = 0.6\,r_\Delta + 0.4\,\psi_{C_i}(d_{\mathrm{cos}}) \in [0, 1]$，按组内合格与不合格轨迹均值差构造置信门控 $\tau(X_i) = \min\big(1,\ \exp(\bar{R}_{\mathrm{pros}}^+ - \bar{R}_{\mathrm{pros}}^-)\big)$ 并给予 $+0.50\,\tau(X_i)\,R_{\mathrm{pros}}$ 奖励；对同文本稳态对照误判切换施加 $-0.60$ 惩罚。
3. **跨子群动态权重与剪切更新**：对 $6$ 个 `(语料域 × 性别)` 子群更新正权重 $w_g^{(t)} \in [0.50,\ 2.20]$，结合标准化组内优势 $\hat{A}_{i,k}$ 与 KL 正则（$\beta_{\mathrm{KL}} = 0.05$）联合优化：

$$\mathcal{L}_{\mathrm{step}} = \frac{1}{|\mathcal{B}|}\sum_{i \in \mathcal{B}} w_{g(i)}^{(t)} \left[-\frac{1}{K}\sum_{k=1}^K \min\!\big(\rho_{i,k}\hat{A}_{i,k},\ \operatorname{clip}(\rho_{i,k}, 0.8, 1.2)\hat{A}_{i,k}\big) + 0.05\,\widehat{\mathbb{D}}_{\mathrm{KL}, i, k}\right] + 0.10\,\mathcal{L}_{\mathrm{emo}}^{\mathrm{mask, GT}} + 0.05\,\mathcal{L}_{\mathrm{time}}^{\mathrm{dist, GT}} + 0.05\,\mathcal{L}_{\mathrm{seq}}^{\mathrm{fmt, GT}}.$$

## 5. 说话人簇加权保形校准

我在独立留出的单情绪稳态校准集（$M = 95$ 个说话人或场景簇，共 $305$ 条样本）上，按簇反比权重 $\omega_{m,j} = \frac{1}{M n_m}$ 计算检验统计量 $T(X)$ 的加权 $(1 - \alpha)$ 上分位数 $\hat{q}_{1-\alpha}$，并在推理期执行确定性判别 $G_\alpha(X) = \mathbb{I}\{T(X) > \hat{q}_{1-\alpha}\}$：当 $G_\alpha(X) = 1$ 时输出联合后验最大的互异双情绪有序对 $(\hat{z}_1^*, \hat{z}_2^*)$，当 $G_\alpha(X) = 0$ 时按预测时长加权融合输出单情绪类别 $\hat{z}_0^*$。
