# 数学形式化与统计保证

## 1. 问题定义与结构化输出空间

给定单声道 $16\,\mathrm{kHz}$ 纯音频输入 $X$（总时长为 $D\,\mathrm{s}$，不包含文本转写与视觉帧），单句双情绪识别与变点检验可形式化为二元复合假设检验与时序结构预测问题：

$$H_0:\ C = 0,\quad \Omega = [0, D],\quad z_0 \in \mathcal{Y},$$

$$H_1:\ C = 1,\quad \Omega_1 = [s_1, e_1],\quad \Omega_2 = [s_2, e_2],\quad 0 \le s_1 < e_1 \le s_2 < e_2 \le D,\quad (z_1, z_2) \in \mathcal{Y}^2,\ z_1 \ne z_2.$$

其中情感标签空间为

$$\mathcal{Y} = \{\texttt{anger},\ \texttt{disgust},\ \texttt{fear},\ \texttt{happiness},\ \texttt{neutral},\ \texttt{sadness},\ \texttt{surprise}\}, \qquad |\mathcal{Y}| = 7.$$

连续时间轴按步长 $\Delta t = 0.25\,\mathrm{s}$ 离散化为原子时间戳词表

$$\mathcal{G} = \{\texttt{<|0.00|>},\ \texttt{<|0.25|>},\ \dots,\ \texttt{<|40.00|>}\}, \qquad |\mathcal{G}| = 161,$$

其量化映射定义为 $q(t) = \operatorname{clip}\!\big(0.25\,\operatorname{round}(t / 0.25),\ 0,\ 40\big)$。

## 2. 跨段标签遮蔽的四维注意力掩码与参数化分解

在主干参数保持 `BF16` 冻结条件下，声学编码器顶层 $8$ 层（第 $24$–$31$ 层）与跨模态投影层、以及语言解码器全部 $28$ 层（第 $0$–$27$ 层）采用低秩适应修正：

$$W = W_0 + \frac{\alpha_{\mathrm{LoRA}}}{r}\,B A, \qquad B \in \mathbb{R}^{d_{\mathrm{out}} \times r},\ A \in \mathbb{R}^{r \times d_{\mathrm{in}}},\ r = 16,\ \alpha_{\mathrm{LoRA}} = 32.$$

对于深度为 $L = 28$ 层的自回归语言解码器，若仅在顶层遮蔽第二段情绪预测位 $\texttt{pos}(z_2)$ 对首段标签位 $\texttt{pos}(z_1)$ 的注意力，两者之间的过渡占位词元（如分隔符与时间戳词元）仍可在浅层读取 $z_1$ 并经由残差流向后传递，产生跨段标签先验泄漏。

为此，在辅助无偏前向通道中，保持音频编码器输出特征 $\mathbf{H}_{\mathrm{aud}}$ 与 `mrope` 位置编码完全不变，并在全部解码层 $l \in \{0,\dots,27\}$ 上施加四维注意力掩码 $M \in \{0, -\infty\}^{B \times H \times T \times T}$：

$$M_{q, c} = \begin{cases} -\infty, & c \in \mathcal{C}_{z_1} \cup \mathcal{C}_{\Delta}\ \land\ q > c, \\ 0, & \text{otherwise}, \end{cases} \qquad \mathrm{Attention}(Q, K, V) = \mathrm{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V.$$

此处 $\mathcal{C}_{z_1}$ 与 $\mathcal{C}_{\Delta}$ 分别对应首段情绪标签与韵律属性字段所在的键值列索引。当 $M_{q,c} = -\infty$ 时，对应的注意力权重严格为零。设由该掩码前向通道读出的两段合法七类归一化后验分布为 $p_1^{\mathrm{mask}}(X)$ 与 $p_2^{\mathrm{mask}}(X)$，在优化器第 $0$ 步篡改输入序列首段标签词元时，第二段预测位对数几率（logits）的最大绝对变化在无掩码对照下为 $4.250000$，而在启用全 $28$ 层四维掩码后严格为 $0.000000$。

## 3. 时序指数倾斜损失与逐样本误差上界

记两段情感标签在掩码通道下的字段总负对数似然分别为 $a = \ell_1^{\mathrm{mask}} \ge 0$ 与 $b = \ell_2^{\mathrm{mask}} \ge 0$，令差值为 $d = a - b$，均值为 $m = \frac{a + b}{2}$，临界交叉熵常数为 $h = \log 2$。

若采用二次方差惩罚目标 $L_{\mathrm{hard},2}(a, b) = m + \lambda d^2$（$\lambda > 0$），则偏导数较小项为 $\min(\partial_a L_{\mathrm{hard},2}, \partial_b L_{\mathrm{hard},2}) = \frac{1}{2} - 2\lambda |d|$。当 $|d| > \frac{1}{4\lambda}$ 时，损失较小分段将进入负梯度区域。为保证双段梯度权重恒正且聚焦于较弱分段，定义逆温度为 $\beta > 0$ 的时序指数倾斜损失：

$$L_\beta(a, b) = \frac{1}{\beta}\log\frac{e^{\beta a} + e^{\beta b}}{2}.$$

其梯度、曲率矩阵与渐近展开满足以下三条性质：

1. 两段权重分别为 $w_1 = \partial_a L_\beta = \sigma(\beta d) \in (0, 1)$ 与 $w_2 = \partial_b L_\beta = 1 - w_1 \in (0, 1)$，全程严格为正。
2. 二阶海森矩阵为半正定矩阵：
   $$\nabla_{(a,b)}^2 L_\beta = \beta w_1 w_2 \begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix} \succeq 0.$$
3. 在 $|\beta d| \ll 1$ 处泰勒展开可得 $L_\beta = m + \frac{\beta}{8} d^2 + O(\beta^3 d^4)$。

进一步令事件 $E_{\mathrm{lab}}$ 表示序列至少答错一段情感标签，定义阈值 $c_\beta = L_\beta(h, 0) = \frac{1}{\beta}\log\frac{1 + 2^\beta}{2} \in \left(\frac{h}{2}, h\right)$。由于贪心解码错选任一错误标签时，真实标签概率必不超过 $\frac{1}{2}$，从而 $\max(a, b) \ge h$，由 $L_\beta$ 的单调性与对称性逐样本成立：

$$\mathbb{I}\{E_{\mathrm{lab}}\} \le \mathbb{I}\{L_\beta(a, b) \ge c_\beta\} \le \min\!\left(1,\ \frac{L_\beta(a, b)}{c_\beta}\right) \le \min\!\left(1,\ \frac{a + b}{h}\right).$$

第一阶段训练的复合损失函数在配对微批 $\mathcal{B}$ 上定义为量纲均衡的五项加权和：

$$\mathcal{L}_{\mathrm{total}}(\mathcal{B}) = 1.5\,\overline{\mathcal{L}}_{\mathrm{chg}}(\mathcal{B}) + 1.0\,\mathcal{L}_{\mathrm{rank}}(\mathcal{B}) + 1.0\,\overline{\mathcal{L}}_{\mathrm{emo}}^{\mathrm{mask}}(\mathcal{B}) + 0.25\,\overline{\mathcal{L}}_{\mathrm{time}}^{\mathrm{dist}}(\mathcal{B}) + 0.25\,\overline{\mathcal{L}}_{\mathrm{seq}}^{\mathrm{fmt}}(\mathcal{B}),$$

其中 $\mathcal{L}_{\mathrm{chg}}$ 为末位 `[change]` 二分类交叉熵，$\mathcal{L}_{\mathrm{rank}}$ 为互补配对样本 $(i^+, i^-) \in \mathcal{M}(\mathcal{B})$ 间的逻辑排序边际损失（设 $T_{\mathrm{train}}(x) = v_{\mathrm{yes}}(x) - v_{\mathrm{no}}(x)$）：

$$\mathcal{L}_{\mathrm{rank}}(\mathcal{B}) = \frac{1}{|\mathcal{M}(\mathcal{B})|}\sum_{(i^+, i^-) \in \mathcal{M}(\mathcal{B})} \log\!\Big(1 + \exp\!\big(1.5 - [T_{\mathrm{train}}(x_{i^+}) - T_{\mathrm{train}}(x_{i^-})]\big)\Big).$$

## 4. 物理韵律验证与组内相对策略优化（GRPO）

第二阶段采用不合并双适配器热启动策略，在同一冻结 `BF16` 主干上将阶段一权重作为冻结参考 `"ref"` 与精确张量克隆策略 `"policy"` 并存。每步对音频编码器仅前向一次以共享特征，策略解码器针对每条样本 $X_i$ 的 $9$ 个结构化槽位按温度 $T \in \{0,\ 0.85,\ 1.20\}$ 采样 $K = 6$ 条满足单调时间网格约束（$0 \le \hat{s}_1 < \hat{e}_1 \le \hat{s}_2 < \hat{e}_2 \le q(D)$）的完整轨迹 $\{o_{i,1}, \dots, o_{i,6}\}$。每条轨迹的总奖励由三部分构成：

1. **端到端结果、边界与倾斜密集奖励**：对 $H_1$ 样本联合奖励有序全对（$+1.0$）、两段平均时间交并比（$+0.30\,\overline{\mathrm{IoU}}(\hat{\Omega}, \Omega^*)$）、漏报开关门惩罚（$-0.30$）与倾斜软极小密集分段得分 $0.60\,R_{\mathrm{tilt}, 1.5}(r_1, r_2)$：
   $$r_r(o) = 0.70\,\mathbb{I}\{\hat{z}_r = z_r^*\} + 0.30\,p_{r,\mathrm{ref}}^{\mathrm{mask}}(z_r^* \mid X_i, \hat{\Omega}_r), \qquad R_{\mathrm{tilt}}(r_1, r_2) = -\frac{1}{\beta_r}\log\!\left(\frac{e^{-\beta_r r_1} + e^{-\beta_r r_2}}{2}\right),\quad \beta_r = 1.5;$$
   对 $H_0$ 样本奖励闭合单情绪正确判别（$+1.0$），并对假阳性分割施加面向目标误报率 $\alpha = 0.10$ 的投影对偶乘子惩罚：
   $$\lambda_{\mathrm{FP}}^{(t+1)} = \operatorname{clip}\!\Big(\lambda_{\mathrm{FP}}^{(t)} + 0.50\big(\hat{f}_0^{(t)} - 0.10\big),\ 0.30,\ 1.40\Big).$$
2. **波形物理韵律验证与反事实惩罚**：直接由音频波形测算两段间半音基频差 $\Delta F_{0,\mathrm{st}} = 12\log_2(F_{0,2}/F_{0,1})$ 与短时能量差 $\Delta E_{\mathrm{dB}} = E_2 - E_1$，结合音频编码器投影前窗口均值特征的余弦距离 $d_{\mathrm{cos}} = \frac{1}{2}\big(1 - \cos(\bar{h}_{\hat{\Omega}_1}, \bar{h}_{\hat{\Omega}_2})\big)$，合成客观韵律一致分 $R_{\mathrm{pros}}(o, X_i) = 0.6\,r_\Delta(o, X_i) + 0.4\,\psi_{C_i}(d_{\mathrm{cos}}(o)) \in [0, 1]$，其中 $\psi_1(d_{\mathrm{cos}}) = \min(1, d_{\mathrm{cos}}/0.25)$ 且 $\psi_0 = 1 - \psi_1$。依组内合格轨迹集 $\mathcal{G}^+$ 与不合格轨迹集 $\mathcal{G}^-$ 构造可信度门控系数
   $$\tau(X_i) = \min\!\big(1,\ \exp(\bar{R}_{\mathrm{pros}}^+ - \bar{R}_{\mathrm{pros}}^-)\big),$$
   并额外叠加 $+0.50\,\tau(X_i)\,R_{\mathrm{pros}}(o, X_i)$ 奖励；对于同文本稳态样本复刻原切换版第二段情绪标签或误开切换的行为施加 $-0.60$ 惩罚。
3. **跨子群熵镜面动态正权重**：对 $6$ 个 `(语料域 × 性别)` 子群按滑动平均失败率 $\hat{\mathcal{E}}_g^{(t)}$（$\mathrm{EMA} = 0.05$）更新归一化全正权重：
   $$\tilde{w}_g^{(t)} = \operatorname{clip}\!\left(\frac{6\,e^{0.80\,\hat{\mathcal{E}}_g^{(t)}}}{\sum_{g'=1}^6 e^{0.80\,\hat{\mathcal{E}}_{g'}^{(t)}}},\ 0.50,\ 2.20\right), \qquad w_g^{(t)} = \frac{6\,\tilde{w}_g^{(t)}}{\sum_{g'=1}^6 \tilde{w}_{g'}^{(t)}} > 0.$$

组内标准化优势函数定义为 $\hat{A}_{i,k} = \frac{R(o_{i,k}, X_i) - \frac{1}{K}\sum_{j=1}^K R(o_{i,j}, X_i)}{\max\!\big(\mathrm{std}(\{R(o_{i,j}, X_i)\}_{j=1}^K),\ 0.15\big)}$，策略每步按剪切比值 $\epsilon_{\mathrm{clip}} = 0.20$、Schulman 无偏 KL 正则（$\beta_{\mathrm{KL}} = 0.05$）与轻量有监督锚定项联合更新（禁用教师强制 `[change]` 监督）：

$$\mathcal{L}_{\mathrm{step}} = \frac{1}{|\mathcal{B}|}\sum_{i \in \mathcal{B}} w_{g(i)}^{(t)} \left[-\frac{1}{K}\sum_{k=1}^K \min\!\big(\rho_{i,k}\hat{A}_{i,k},\ \operatorname{clip}(\rho_{i,k}, 0.8, 1.2)\hat{A}_{i,k}\big) + 0.05\,\widehat{\mathbb{D}}_{\mathrm{KL}, i, k}\right] + 0.10\,\mathcal{L}_{\mathrm{emo}}^{\mathrm{mask, GT}} + 0.05\,\mathcal{L}_{\mathrm{time}}^{\mathrm{dist, GT}} + 0.05\,\mathcal{L}_{\mathrm{seq}}^{\mathrm{fmt, GT}}.$$

## 5. 说话人簇加权保形门控校准

设独立留出的单情绪稳态校准集包含 $M$ 个互不相交的说话人或场景簇（合计 $305$ 条稳态样本，$95$ 个簇），第 $m$ 簇有 $n_m$ 条校准录音。为避免样本量较大的说话人主导阈值估计，对第 $m$ 簇第 $j$ 条校准样本赋予簇反比权重 $\omega_{m,j} = \frac{1}{M n_m}$，满足 $\sum_{j=1}^{n_m} \omega_{m,j} = \frac{1}{M}$ 且总和为 $1$。

变点非符合度检验统计量由两段掩码后验异类对数几率与自由前缀切换 logits 组合而成。在指定目标误报率 $\alpha \in \{0.10, 0.05\}$ 下，计算校准集加权经验 $(1 - \alpha)$ 上分位数 $\hat{q}_{1-\alpha}$。推理阶段执行确定性门控决策：

$$G_\alpha(X) = \mathbb{I}\{T(X) > \hat{q}_{1-\alpha}\},$$

当 $G_\alpha(X) = 1$ 时输出联合后验最大的互异双情绪有序对 $(\hat{z}_1^*, \hat{z}_2^*) = \arg\max_{y_1 \ne y_2} p_1^{\mathrm{mask}}(X)[y_1]\,p_2^{\mathrm{mask}}(X)[y_2]$；当 $G_\alpha(X) = 0$ 时按两段预测时长比例加权融合 $p_1^{\mathrm{mask}}(X)$ 与 $p_2^{\mathrm{mask}}(X)$，输出整句单情感类别 $\hat{z}_0^*$。在独立簇可交换性条件下，未见测试簇上的期望稳态假阳性分割率受控于目标误报率 $\alpha$。
