# 预测编码实验事实表

**来源口径。**「本项目原始实验」指上游提交 `a5ee025` 保存的两套 CIFAR-10 模型、代码、图和摘要，归属组员完成的原始工作。「本地复放」使用既有权重重新推断。「本地复现」指依据论文重建或重训的实验。「额外验证」包括线性受控对照、初态及夹持消融、稳定点检查和采样诊断。本文图号均为本地素材编号，引用论文图号时注明论文。已有讲解、逐页方案、讲稿、问答另行存档。 [Git 与原始资料](../notes/GIT_WORKFLOW.md) · [图片索引](../presentation_assets/FIGURE_INDEX.md) · [原有讲解](KNOWLEDGE_GUIDE.md) · [逐页方案](PPT_CONTENT.md) · [讲稿](SPEAKER_NOTES.md) · [问答](QA.md)

## 1. CIFAR-10 原始实验

输入是 \(3\times32\times32\) 的彩色图像，图像活动在模型中以 \([-1,1]\) 表示。标签用十维 one-hot 向量。以下 \(x_i\) 是第 \(i\) 层活动。夹持意味着运行中保持给定值，初始化只设置第零步。两套网络的预测方向、连接参数和训练过程各自独立。

### 1.1 判别式 ConvPCN

- **结构与目标函数。** 预测链为 \(3\times32\times32\to64\times16\times16\to128\times8\times8\to256\times4\times4\to512\to10\)。前三次预测使用卷积、GroupNorm、GELU 与平均池化。其后是展平、线性层、LayerNorm、GELU 和最终线性读出。设 \(f_i\) 是第 \(i\) 个预测模块，残差 \(e_i=x_i-f_i(x_{i-1})\)，预测误差能量 \(E=\tfrac12\sum_{i=1}^5\|e_i\|_2^2\)。代码用当前活动重新计算残差。 [网络与能量定义](../pcn_cifar10.py#L25)
- **训练。** 每批固定真图和正确标签，隐藏活动由前向预测初始化。先冻结参数，裁剪活动梯度并调整四层隐藏活动。再固定这批已调整活动，以相邻层残差的平方和为目标，通过自动求导更新参数。主程序设 25 轮、每批 10 次活动更新，连接用 AdamW，学习率 \(5\times10^{-4}\)，权重衰减 \(10^{-3}\)。真实测试图用一次前向计算，读取分数最高的类别。原摘要准确率为 **81.03%**。 [训练和分类](../pcn_cifar10.py#L111) · [主配置](../pcn_cifar10.py#L400) · [原摘要](../results/summary.json) · [原检查点](../results/conv_pcn_cifar10.pt)
- **固定类别反推。** 冻结全部训练参数，固定目标 one-hot，放开像素与四层隐藏活动。隐藏活动以当前灰图或噪声图的前向结果初始化。主程序三组均运行 1000 步，以 Adam 更新像素和隐藏活动，两者学习率均为 0.05，像素每步截到 \([-1,1]\)。第三组在预测误差能量外加像素平方惩罚 \(0.02\) 和总变差惩罚 \(0.15\)，其中总变差惩罚相邻像素差。原摘要中纯灰图、纯噪声、灰图加惩罚的生成图重新由原分类器前向评价，依次为 **5/10、10/10、5/10**。另有兼容同一权重的后处理入口以不同种子和 2500 步、学习率 0.02 生成相同命名的图。原始图文件的存在不足以确定究竟由哪个入口最后写入。 [反推与测量代码](../pcn_cifar10.py#L182) · [主程序三组配置](../pcn_cifar10.py#L463) · [另一个入口](../run_equilibrium.py#L120) · [原结果图](../results/equilibrium_inputs_all_classes.png) · [原能量曲线](../results/training_and_energy_curves.png)
- **CPU 复放。** Fig02–03 使用原检查点、种子 42、1000 步和学习率 0.05，得到灰图 **3/10**、噪声 **9/10**。Fig03 的预测误差能量使用仍然夹持标签的完整活动，目标概率则来自当前像素另做一次前向后的 softmax。猫、鹿末步标签正确，狗被判作鸟。即使重新分类正确，画面仍可能是噪点。这十张生成图的分类比例与真实测试集准确率是不同的量。历史摘要与 CPU 复放数字分列，现有记录未分离运行设备、随机流和记录时刻各自的影响。 [复放实现与快照](../presentation_assets/replay_cifar.py) · [配置与检查点哈希](../presentation_assets/appendix/cifar_replay/manifest.json) · [噪声原数组](../presentation_assets/appendix/cifar_replay/discriminative_noise.npz) · [灰图原数组](../presentation_assets/appendix/cifar_replay/discriminative_gray.npz)

### 1.2 生成式 GenerativeConvPCN

- **结构与目标函数。** \(10\to256\times4\times4\to128\times8\times8\to64\times16\times16\to3\times32\times32\)。标签侧用线性映射、LayerNorm 与 GELU，图像侧用转置卷积放大，最终用 Tanh。设 \(g_i\) 是从 \(x_{i+1}\) 预测 \(x_i\) 的模块，则 \(E=\tfrac12\sum_{i=0}^{3}\|x_i-g_i(x_{i+1})\|_2^2\)。训练固定真图与正确标签，先冻结权重、从标签的逐层预测初始化三层隐藏活动并调整，再固定这些活动并更新连接。主程序 12 轮，每批 8 次活动更新，活动步长 0.04，AdamW 学习率 \(10^{-3}\)、权重衰减 \(10^{-4}\)。 [结构](../gpcn_cifar10.py#L25) · [训练函数](../gpcn_cifar10.py#L95) · [主配置](../gpcn_cifar10.py#L400) · [原检查点](../results_gpcn/gpcn_cifar10.pt)
- **单次自顶向下生成。** 固定标签，从 \(x_4\) 向下递推 \(x_i=g_i(x_{i+1})\)。按构造得到零预测误差，像素由给定标签与固定参数决定。不存在额外的类内潜值或随机起点。**噪声初态推断**则固定标签和权重，从随机输入及随机隐藏活动起步，以同步的裁剪梯度调整像素和三层隐藏活动。原设置种子 42，像素噪声尺度 0.6、隐藏活动噪声尺度 0.3、300 步、步长 0.08，梯度裁剪到 \([-5,5]\)，像素截到 \([-1,1]\)。末图与单次生成结果不同。 [直接计算](../gpcn_cifar10.py#L67) · [原噪声推断](../gpcn_cifar10.py#L201) · [原结果图](../results_gpcn/gpcn_equilibrium_10classes.png) · [复放原数组](../presentation_assets/appendix/cifar_replay/generative.npz)
- **分类和补查。** 原摘要在真实测试图上报告迭代释放标签活动 **13.03%**、与十张生成原型按像素欧氏距离最近匹配 **28.22%**。两者测的是分类。CPU 步长补查复用相同权重和噪声初态，0.08×300 与 0.02×1200 的步长乘步数均为 24，平均末步能量 **322.3→192.4**，达到像素边界的比例约 **45.3%→28.5%**，与单次生成图的活动均方根差 **0.942→0.833**。两个末图都未达到逐层赋值的零能量。Fig04 的类别平均图按每类 5000 张训练图逐像素计算，视觉上的相似性不能确认网络学到的函数就是类平均。 [原分类方法](../gpcn_cifar10.py#L135) · [原摘要](../results_gpcn/summary_gpcn.json) · [步长数据](../presentation_assets/appendix/cifar_step_check/generative.npz) · [真图索引和类平均](../presentation_assets/appendix/cifar_replay/cifar_reference.npz)

## 2. Sun & Orchard（2020）

### 2.1 衰减对象与线性原理

| 作者符号 | 对象和阶段 | 代码及比较口径 |
| --- | --- | --- |
| \(\lambda_M,\lambda_W\) | 从训练时的预测连接 \(M\)、误差反馈连接 \(W\) 的更新中分别减去 \(\lambda_M M,\lambda_W W\)。式 (3.12) 写预测权重，正文紧接着说明也衰减反馈权重 | 作者公开归档的连接更新可分别对两套矩阵减去与参数成比例的项，两者可共用字段。原定理约束线性预测映射，不对反馈权重给出同样的定理 |
| \(\lambda_x\) | 与自由**活动**值成比例的回拉，式 (3.11) 以输入活动写出。多层生成时自由的输入及隐藏值可受此项影响，夹持标签仍保持指定值，预测与反馈权重冻结 | 本地 MNIST 的 \(-ad\,h\) 只在未夹持活动更新中生效。作者存档复放通过逐层设置活动衰减值，再在固定标签的入口运行 |
| \(\nu\) | 误差活动方程中的漏项，作用于误差单元当前数值，帮助其趋向预测残差 | 与对输入或隐藏活动作 \(L_2\) 回拉、对训练权重作衰减均为不同的项。Ganjidoost 以 \(\xi\) 表示同类误差漏项 |

[Sun §2、式 3.11–3.12 及讨论](https://cs.uwaterloo.ca/~jorchard/academic/SunOrchard_NECO2020.pdf#page=15) · [作者连接更新](https://github.com/jorchard/peBogacz/blob/master/python/NeuralNetwork.py#L157) · [作者活动和误差更新](https://github.com/jorchard/peBogacz/blob/master/python/NeuralNetwork.py#L637) · [作者活动衰减设置](https://github.com/jorchard/peBogacz/blob/master/python/NeuralNetwork.py#L975) · [本地 MNIST 更新](../paper_reproduction/mnist_runs.py#L34)

令 \(A\) 为线性预测映射，\(x\) 为输入，\(y\) 为目标输出。若 \(Ax=y\) 有解，且 \(Az=0\)，则 \(A(x+z)=y\)。存在非零 \(z\) 时，精确反推不唯一。精确解集中的唯一最短解为 \(A^\dagger y\)，其中 \(\dagger\) 表示 Moore–Penrose 伪逆。在线性、对称反馈的单层二次例子，有限活动衰减求解

$$
\min_x \tfrac12\|Ax-y\|_2^2+\tfrac{\lambda_x}{2}\|x\|_2^2,\qquad
x_{\lambda_x}=(A^\top A+\lambda_x I)^{-1}A^\top y .
$$

\(I\) 为输入空间单位矩阵。有限 \(\lambda_x>0\) 的解唯一，但允许非零输出残差。仅当 \(\lambda_x\to0^+\) 且目标可达时，才按精确最小范数逆解解释。

令 \(X,Y\) 分别收集 \(r\) 个训练输入列、对应输出列，\(X\in\mathbb R^{m\times r}\)，\(Y\in\mathbb R^{n\times r}\)，\(r\le n<m\)。\(X\) 列线性独立时，拟合 \(AX=Y\) 的最小 Frobenius 范数映射是 \(A_*=YX^\dagger\)。对应训练权重衰减的单层有限强度解是 \(A_{\mu}=YX^\top(XX^\top+\mu I)^{-1}\)，\(\mu\) 是权重的平方惩罚系数。训练与生成的最小范数分别约束 \(A\) 和 \(x\)。原文定理 1 证明中把 \(\ker A_*\) 与训练输入列空间的正交补等同，这一步要求 \(Y\) 满列秩，或等价的输出可辨认条件。每个原型给不同的 one-hot 标签满足该条件。此时 \(x_i\) 与任意允许增加的 \(z\) 正交，故 \(\|x_i+z\|_2^2=\|x_i\|_2^2+\|z\|_2^2\)，最短逆解为对应的 \(x_i\)。两个不同原型若共享同一标签，唯一逆解无法同时恢复两者。该证明不推出一般非线性、多层或独立反馈网络的全局收敛与精确恢复。 [原文定理 1、§3.2、§4.5](https://cs.uwaterloo.ca/~jorchard/academic/SunOrchard_NECO2020.pdf#page=13)

### 2.2 论文实验与对应的本地结果

| 证据项 | 论文设置与原结果 | 本地设置、结果和差异 |
| --- | --- | --- |
| 浅层 \(3\to2\) | 论文图 4–5 的三维输入、二维输出示例用来观察同一标签的多解，以及随衰减改变的终点 | 早期对称反馈实验每标签 150 个随机初态。无衰减、仅活动、联合的平均原型距离 **0.840、0.348、0.221**。独立反馈另有不稳定轨迹。后续 Fig06 为独立的配对解析核验实验，见下文，两批结果不混用。 [早期浅层指标](../paper_reproduction/outputs/sun_shallow_symmetric/metrics.json) · [独立反馈指标](../paper_reproduction/outputs/sun_shallow/metrics.json) |
| 低维 \(10\to5\to3\) | 论文图 6 比较有无衰减的训练与生成效果。表 1 在不同训练条件上，各标签用 100 个起点，比较活动衰减 0 和 0.05 对每坐标标准差的影响。表 2 两组生成都用活动衰减 0.01，只改变训练是否对 \(M,W\) 衰减。各组十套权重、每套三类各一次，平均距离为无训练衰减 **100.9**、有训练衰减 **0.4076** | 深层本地协议用 3 个配对种子、200 样本、5 轮、每批夹持 4 秒，显式 Euler 步长 1 ms。线性和 Tanh 都有测试。Tanh 的四格距离无、仅权重、仅活动、联合为 **6.55、2.34、4.49、0.95**。线性无衰减有异常大的未稳定轨迹。RMS 散布统计与论文表 1 的逐坐标标准差均值有差异，本地配置也未匹配表 2 的十轮、5 秒/批及全部时间常数。 [本地深层配置](../paper_reproduction/outputs/sun_batch_synthetic/config.json) · [深层汇总](../paper_reproduction/outputs/sun_batch_synthetic/aggregate.json) |
| 线性四格 Fig06 | 对应论文两个衰减因素的数学问题，属于本地受控重建 | 两个三维训练原型，种子 2500–2502，每类 64 个配对初态。反馈采用预测权重的转置，权重衰减与活动衰减各为 0 或 0.05。三种子平均欧氏原型距离按无、仅权重、仅活动、联合为 **0.855、0.792、0.483、0.057**。各组前向分类均 **100%**，权重、反推终点分别与线性解析结果核验。 [脚本](../paper_reproduction/sun_ganjidoost_followup/diagnostics.py#L30) · [配置](../paper_reproduction/sun_ganjidoost_followup/run_02/config.json) · [指标](../paper_reproduction/sun_ganjidoost_followup/run_02/metrics.json) · [数据与权重](../paper_reproduction/sun_ganjidoost_followup/run_02/sun_arrays.npz) |
| MNIST 1000 张 | \(784\to600\to10\)，Tanh，10 对初始化配对网络，比较无衰减与联合衰减。零初态、60 模拟秒、2 ms，表 3 平均同类均图余弦 **0.0098→0.4274** | 同层宽，全零初态，三个种子 610–612，每类 100 张、6 轮、20 ms Euler、3000 步。无、仅权重、仅活动、联合为 **0.343、0.722、0.341、0.502**，真图分类为无／有训练权重衰减 **76.2%／78.9%**。联合优于全无，排序只适用于本地配置。余弦用原始图像数值计算。 [本地配置](../paper_reproduction/outputs/sun_mnist/config.json) · [指标](../paper_reproduction/outputs/sun_mnist/metrics.csv) |
| MNIST 50,000 张 | \(784\to600\to600\to10\)，Tanh，作者训练 10 轮。表 4 平均同类均图余弦 **0.019→0.6682** | 仅复放一份作者训练存档。通过兼容加载恢复网络，调用作者的 `Predict`，全零初态、6 秒、2 ms，活动衰减 0、0.01、0.05 的平均余弦约 **0.5634、0.5631、0.5621**。类均图来自本地 IDX 的前 50,000 张，确切作者索引未知。无原作者的无权重衰减配对存档，本地未重训论文表 4 的两侧。 [兼容加载与复放](../paper_reproduction/sun_ganjidoost_followup/author_mnist.py#L63) · [配置和哈希](../paper_reproduction/sun_ganjidoost_followup/author_mnist_replay/config.json) · [复放指标](../paper_reproduction/sun_ganjidoost_followup/author_mnist_replay/metrics.json) |

[Sun 原文 §4、图 4–10 和表 1–4](https://cs.uwaterloo.ca/~jorchard/academic/SunOrchard_NECO2020.pdf#page=16) · [本地复现总表](../paper_reproduction/SUN_2020.md)

## 3. Ganjidoost & Orchard（2025）

### 3.1 预测图和训练

箭头表示**活动预测**而非误差反馈。原文表 1 从标签写向图像，右侧指向左侧的箭头表示从图像端向标签端预测。在下表统一按信息源到预测目标书写。双箭头表示同一对层级存在两个相反方向的预测映射，每个预测方向另有纠错反馈。\(x\) 表示输入，\(h_1,h_2\) 表示两层分类隐藏活动，\(y\) 表示标签，\(u\) 表示自编码器中间活动，\(z\) 表示低维潜活动。

| 模型 | 六簇三类合成任务 | MNIST | 结构区别 |
| --- | --- | --- | --- |
| Type I | \(x_{20}\to y_3\) | \(x_{784}\to h_{1,128}\to h_{2,64}\to y_{10}\) | 分类器加衰减 |
| Type II | 保留 \(x_{20}\to y_3\)，加入 \(x_{20}\leftrightarrow z_5\) | 保留分类支路，加入 \(x_{784}\leftrightarrow u_{10}\leftrightarrow z_5\) | 自编码支路从输入层分出，在同一预测图中训练 |
| Type III | 同 Type II，潜层加入 Hopfield 循环预测 | 同 Type II，潜层加入 Hopfield 循环预测 | 循环连接位于潜层。本地用一个完整的 \(5\times5\) 潜层自回路矩阵，没有加上潜层到分类标签的直接预测边 |

论文其他合成设置的潜维在表 1 中还有 3。原文报告输入源线性、普通隐藏源 ReLU、潜活动源 Tanh。本地多入边采用对目标层先求和、再形成一个残差的方式，反馈实现是对应预测矩阵的转置。原文图 1、式 (2.1)–(2.5) 分别描述活动和误差状态、预测和纠错权重、偏置，列出的时间常数为 \(\tau=0.1,\gamma=0.2\)，误差漏项 \(\xi=1\)、权重衰减 \(\omega=0.02\)。训练给定真图和标签，活动和误差按动力学调整，权重与偏置按局部误差更新。论文的符号为预测与纠错分写更新方程。无法从公开描述确定每个实验都采用转置同步、同样的多入边汇总、同样的自回路对角规则及逐图停止标准。 [原文式 (2.1)–(2.6) 与表 1](https://assets.pubpub.org/y6z2zi5s/128-71749927994558.pdf#page=3) · [本地预测图](../paper_reproduction/multimodal.py#L14) · [本地残差及反馈](../paper_reproduction/probability_baselines/mnist_pcn.py#L81)

本地早期 20 维合成实验有两种训练日程。在线版 10 轮，每批 1.6 秒，前四分之一只推断，其后同时更新状态和连接。分阶段版 24 轮，每批先固定参数推断 1.6 秒，再用一次局部外积更新预测和反馈，并更新偏置。各批固定真实输入与标签。两者的训练量不同，无法将成功率差异归给其中某一个训练选择。后期 MNIST 每标签 100 张、五个种子 610–614、40 轮，每批 50 张。先固定端点、以当前残差做 30 步内层活动推断，再按批平均局部外积调权重，使用 0.02 权重衰减和本地步长限制。生成时采用误差漏项的分裂积分，常用 0.01 秒步长。主 MNIST 分类评估用固定图像沿分类支路获得分数。作者分类方法的文字有用真图作输入初值的读法，合成复查中「持续固定真图」与「只用真图初始化」分别实现。训练、积分及分类协议均有本地选择。 [合成训练实现](../paper_reproduction/multimodal.py#L59) · [Type III 分类协议比较](../paper_reproduction/type3_followup/REPORT.md#前向分类) · [MNIST 本地协议](../paper_reproduction/probability_baselines/MNIST_PROTOCOL.md)

### 3.2 各生成条件中变量的状态

下列条件均冻结已训练权重。有偏置的实现也冻结偏置。

| 条件 | 标签与潜活动 | 像素与其他活动 | 原文或本地证据 |
| --- | --- | --- | --- |
| 论文 Type I／本地 Type I | 固定标签，无自编码器潜层 | 根据分类预测误差调整自由图像或输入。本地合成和 Fig10 的 MNIST Type I 用生成活动衰减 0.05 | 原文沿用 Sun 的衰减模型，不能用本地 0.05 代替原文各图未明确的数值。 [原文 §3–4](https://assets.pubpub.org/y6z2zi5s/128-71749927994558.pdf#page=4) · [本地 Type I](../paper_reproduction/probability_baselines/mnist_type1_decay.py) |
| 论文 Type II，给定潜值 | 原文 §3 设定指定类别与潜层值。潜值可在真输入及对应标签固定后读出，或将训练样本推断出的潜活动用 K-means 聚类后选中心 | 根据所给潜值与标签恢复输入。论文 Fig. 7(c) 未提供潜先验，Fig. 7(d) 图注用「初始化」描述给潜值，正文以「设定」描述。仅凭原文无法核实 Fig. 7(d) 每一步是否都夹持 | [原文 §3](https://assets.pubpub.org/y6z2zi5s/128-71749927994558.pdf#page=5) · [论文 Fig. 7 图注](https://assets.pubpub.org/y6z2zi5s/128-71749927994558.pdf#page=10) |
| 本地 Type II 持续夹持，Fig09 / Fig10 | 固定标签与选定潜中心。合成跑每类两个潜活动中心，MNIST 每类三个。代码把潜值填入夹持映射，整个生成期间保持给定值 | 输入与其余未夹持活动迭代 | [合成夹持](../paper_reproduction/multimodal.py#L89) · [中心提取和条件名](../paper_reproduction/multimodal.py#L156) · [MNIST 夹持](../paper_reproduction/probability_baselines/mnist_pcn.py#L306) |
| 本地 Type II 仅初始化／无潜值对照 | 两组只夹持标签。第一组第零步将同一中心写入五维潜初态，其后自由。第二组用默认初态，未写入潜中心 | 输入与全部隐藏活动继续迭代 | [初始化切换](../paper_reproduction/probability_baselines/mnist_type2_latent.py) · [三条件指标](../paper_reproduction/probability_baselines/REPORT.md) |
| 论文 Type III／本地无额外线索的 Type III | **只夹持目标标签**。潜层为自由变量，没有输入指定模式的潜中心 | 初态的输入、隐藏及误差按各实验方案构造，推断中共同变化。论文 Type III 给随机初态。本地低维主协议包括零初态与三档噪声尺度，本地 MNIST 包括每标签一个零初态与高斯初态 | [原文 §3、Fig. 7(e)](https://assets.pubpub.org/y6z2zi5s/128-71749927994558.pdf#page=5) · [本地低维生成](../paper_reproduction/multimodal.py#L89) · [本地 MNIST](../paper_reproduction/probability_baselines/mnist_pcn.py#L306) |
| 本地 Type III，Fig09 的样本初态与 Fig11 的预推断初态 | 正式推断仍只夹持标签。Fig09 的真样本只用来初始化输入，潜活动与误差初始为零。Fig11 右面板先暂时固定整张真样本，将求得的活动和误差作为初态，再解除输入约束 | 正式推断时真输入与潜活动均可继续改变。两组右面板各为 48/48，背后的初态不同 | [分条件代码](../paper_reproduction/type3_followup/diagnose.py#L38) · [原轨迹](../paper_reproduction/type3_followup/diagnosis/trajectories_staged_2500.npz) |
| 本地 Type III，持续观测补全 | 固定标签，潜活动自由 | 合成补全全程固定 5/20 个真坐标，另有同一初态随即释放的对照。MNIST 固定中心 14×14 以外的真实像素。缺失区 30 秒 MAE 为 **0.305**，同类平均填补 **0.302**，零填补 **0.370** | [合成观测与释放对照](../paper_reproduction/type3_followup/REPORT.md#2-固定同一个标签时三种条件分别揭示了什么) · [MNIST 协议](../paper_reproduction/probability_baselines/MNIST_PROTOCOL.md) |

### 3.3 复现程度、计分及局部稳定性

- **论文结果。** 合成图 2–5 记录 Type I 在单峰／多峰设置中的生成，以及 Type II 获得潜值后的条件生成。图 6 是给带噪潜值的对照。论文 Fig. 7 以每类 100 张 MNIST 训练，图中有三类模型、Type II 的两种潜条件与 Type III 的不同初态例图。原文以簇中心距离及分类一致性评估，并展示多种样本形态。模型与结果图不提供本地统一判据下的所有随机起点命中率。 [论文图 2–7](https://assets.pubpub.org/y6z2zi5s/128-71749927994558.pdf#page=6)
- **合成复现与计分。** 20 维、6 个独立簇中心、每簇 50 个训练点，噪声标准差 0.3。三个标签分别容许两个正确簇。按原 20 维欧氏距离评估，留出真样本到对应中心的距离第 95 百分位给出接受半径，三种子约 1.66–1.68。最近簇在接受半径内且标签正确才命中。分阶段 Type I 全部簇外，Type II 给指定潜值 **100%**，仅标签 **19.3%**。纯标签 Type III 原 12 秒协议的在线 **43/549（7.8%）**、分阶段 **137/549（25.0%）**。输入一直固定的合成前向分类可达 **100%**。Type II 用 0.3 潜噪声的协议复查报告 **99.1%**，与使用初态噪声尺度作为潜噪声的旧对照分开。原文图 5(b/c) 的全部簇分组及表 2 对 20 个起点求均值的输出未完整复现。 [原低维指标](../paper_reproduction/outputs/multimodal_two_stage/metrics.json) · [低维复现与命中定义](../paper_reproduction/type3_followup/REPORT.md) · [潜噪声协议检查](../paper_reproduction/sun_ganjidoost_followup/REPORT.md#43-修正旧-type-ii-的潜变量噪声)
- **Type III 稳定性。** 目标簇内与簇外的候选根以自由活动及误差同时静止为条件，局部稳定性用雅可比特征值实部核实。正确簇根的最大实部约 \(-1.34\) 至 \(-0.073\) 每模拟秒。六份权重中选 18 个根，施加小扰动共 216 次，均回到同一个根附近。随机起点错误有一批确实进入已验证的簇外稳定状态。根搜索和吸引域切面覆盖有限，不能读为全状态空间中所有稳定点及相对体积。 [稳定性方法](../paper_reproduction/type3_followup/frozen_dynamics.py#L68) · [根、扰动与终点指标](../paper_reproduction/type3_followup/diagnosis/metrics.json) · [低维诊断报告](../paper_reproduction/type3_followup/REPORT.md)
- **本地 MNIST。** 独立图像分类器在与五套 PCN 训练子集分开的 42,000 张真图上训练，留出真测试图准确率 **97.2%**。它在生成后评价目标类别。完整 30 秒组，Type I 活动衰减为 **25.0±9.0%**，Type II 持续夹持潜值 **50.0±10.0%**、仅初始化 **48.0±11.0%**、无潜线索 **48.3±9.3%**，Type III 只固定标签 **43.8±11.7%**。同一预选子集比较 Type III 30／90 秒为 **45.3%→68.0%**，30 秒子集率与完整组分母不同。90 秒仍观测到状态变化。当前图像结果是部分复现，未核验 MNIST 失败是否落入错误固定点，也未建立自主生成对完整类内分布的覆盖。 [本地训练与评估协议](../paper_reproduction/probability_baselines/MNIST_PROTOCOL.md) · [五种子和预算比较](../paper_reproduction/probability_baselines/REPORT.md) · [逐种子数据](../paper_reproduction/probability_baselines/mnist_report_data/per_seed.csv)

## 4. 已有主图与证据口径

本表覆盖当前渲染清单中的 14 张主图。生成与绘图使用存档数组，有坐标轴的合成图以原始空间判分，投影只用于显示。颜色按各图自身图例解释。全部图的主文件与源代码索引见末列。 [渲染清单](../presentation_assets/render_manifest.json) · [图配置](../presentation_assets/figure_config.json)

| 图和文件 | 实际含义、条件及可支持的结论 | 溯源 |
| --- | --- | --- |
| Fig01 [两套预测结构](../presentation_assets/00_overview/Fig01_task.png) | 结构示意。上方判别式图像→隐藏→标签，下方生成式标签→隐藏→图像。箭头是预测，不画误差反馈。没有像素或准确率结果。 | [两套实现](../notes/REPO_AUDIT.md) · [绘图代码](../presentation_assets/figures_cifar.py#L11) |
| Fig02 [CIFAR-10 判别式反推](../presentation_assets/01_classmate_discriminative/Fig02_cifar_discriminative.png) | 列是目标类别，行是真图、噪声初态与末图、灰图初态与末图。CPU 种子 42、1000 步、Adam 0.05。真图先以种子 1729 固定抽取，八个显示类以外的全部十类另有附录。对原分类器的再分类，十类噪声末图 9/10、灰图末图 3/10。在此条件下类别一致可伴随难辨认输入。 | [配置](../presentation_assets/appendix/cifar_replay/manifest.json) · [全部类别阵列](../presentation_assets/appendix/cifar/cifar_all_classes.png) |
| Fig03 [判别式活动推断过程](../presentation_assets/01_classmate_discriminative/Fig03_cifar_energy_score.png) | 同 Fig02 噪声批次。左侧每一行固定一个类别，列为记录的更新步。右侧横轴是更新步数，两个纵轴分别是 PC 能量和图像重新前向后目标的 softmax 概率。青、紫、红为猫、鹿、狗，曲线并非单调。猫与鹿在末步重新前向得到目标类别，狗被判为鸟。低能量与人眼可辨认度没有必然对应。 | [噪声快照与模型输出分数](../presentation_assets/appendix/cifar_replay/discriminative_noise.npz) · [绘图与概率计算](../presentation_assets/figures_cifar.py) |
| Fig04 [两套 CIFAR-10 模型](../presentation_assets/02_classmate_generative/Fig04_cifar_comparison.png) | 同一列的四行依次为同类测试真图、判别式噪声反推末图、生成式单次自顶向下图、该类 5000 张训练图像逐像素平均值。生成式结果有较平滑色块，细节有限。对照涉及独立训练、预测方向与结构均不同的网络，不是控制这些因素的单变量消融。 | [真图与类平均](../presentation_assets/appendix/cifar_replay/cifar_reference.npz) · [两套冻结权重配置](../presentation_assets/appendix/cifar_replay/manifest.json) |
| Fig05 [生成式推断过程](../presentation_assets/02_classmate_generative/Fig05_cifar_generative_trajectory.png) | 行为飞机、汽车、狗和青蛙，列为第 0／15／60／100／300 步及单次自顶向下生成。原权重、种子 42、步长 0.08。第 300 步和右侧零残差图不同。 | [轨迹数组](../presentation_assets/appendix/cifar_replay/generative.npz) · [同初态步长补图](../presentation_assets/02_classmate_generative/panels/Fig05_step_check.png) |
| Fig06 [训练权重与生成活动的四格](../presentation_assets/03_sun/Fig06_sun_decay.png) | 横轴沿两原型之差，纵轴沿训练数据张成空间的正交方向。两颗星是全部训练输入，圆圈是显示轨迹的配对初态，叉为终点，青、紫区分标签。点与轨迹显示种子 2500，每标签 64 个终点、每标签两条固定索引轨迹。图题的平均原型距离按三种子、原三维计算。仅活动衰减时，同类终点已聚集。加入训练权重衰减后，距离由 0.483 降至 0.057。 | [代码与解析验算](../paper_reproduction/sun_ganjidoost_followup/diagnostics.py#L30) · [配置、终点和权重](../paper_reproduction/sun_ganjidoost_followup/run_02/sun_arrays.npz) · [指标](../paper_reproduction/sun_ganjidoost_followup/run_02/metrics.json) |
| Fig07 [Sun 本地 MNIST 四格](../presentation_assets/03_sun/Fig07_sun_mnist.png) | 各列为目标数字，行顺序为全无、仅活动、仅权重、两种都有。种子 610 每标签选第一个结果，四组统一像素显示范围。跨三种子联合比全无更接近同类均图，单独训练权重衰减的余弦最高。 | [本地指标](../paper_reproduction/outputs/sun_mnist/metrics.csv) · [作者固定权重复放补图](../presentation_assets/03_sun/panels/Fig07_author_replay.png) · [统一显示的绘图代码](../presentation_assets/figures_mnist.py) |
| Fig08 [单峰与双峰的受控对照](../presentation_assets/04_multimodal_problem/Fig08_single_vs_two_modes.png) | 本地四维线性验证，种子 6901。横轴为类内形态方向，纵轴为类别方向。灰点为同一目标标签的训练样本，青叉为各条件下的唯一解析生成点。左右共用坐标、噪声尺度、类别任务和衰减规则。前向分类均为 100%，同一固定标签的单峰终点在簇内，双峰终点位于两簇之间，原四维判为未命中。另有把单峰移至一个侧峰的条件，也会失败，见数据。 | [解析构造](../paper_reproduction/sun_ganjidoost_followup/diagnostics.py#L130) · [阵列](../paper_reproduction/sun_ganjidoost_followup/run_02/paired_modes_arrays.npz) · [命中指标](../paper_reproduction/sun_ganjidoost_followup/run_02/metrics.json) |
| Fig09 [Type I–III 合成结果](../presentation_assets/05_ganjidoost/Fig09_type_models.png) | 灰点是真实训练样本，青叉命中，红叉失配。横轴沿标签 0 的两个模式中心连线，纵轴是另一投影方向，命中按原 20 维计算。分阶段种子 2500，Type I 标签条件 12 秒 **0/61**。Type II 持续固定标签及潜值，12 秒 **61/61**。Type III 60 秒随机或零初态 **12/61**，真样本只初始化输入 **48/48**。条件用到的线索和预算不同。 | [I/II 单种子及跨种子指标](../paper_reproduction/outputs/multimodal_two_stage/metrics.json) · [III 轨迹与夹持条件](../paper_reproduction/type3_followup/diagnosis/trajectories_staged_2500.npz) · [绘图](../presentation_assets/figures_synthetic.py) |
| Fig10 [本地 Ganjidoost MNIST](../presentation_assets/05_ganjidoost/Fig10_mnist_fidelity.png) | 各列为目标数字，第一行为真图按类 K-means 的第 2 个像素中心。其后为 Type I 30 秒、Type II 30 秒、Type III 30 和 90 秒。种子 610，每类取第 2 起点。III 两个时刻起点相同，II 持续夹持对应潜中心。图给出成功与失败个例，不提供整批成功比例，也不是论文 Fig. 7 原图。 | [生成数组](../paper_reproduction/probability_baselines/mnist_baseline/images_610.npz) · [长时段同起点数组](../paper_reproduction/probability_baselines/mnist_summary/long_610.npz) · [绘图选样规则](../presentation_assets/figures_mnist.py) |
| Fig11 [Type III 稳定点及访问](../presentation_assets/06_our_extensions/Fig11_type3_access.png) | 横纵轴同 Fig09。灰点是真实训练点，星号是验证过的目标簇内固定点，空圈是所画轨迹的起点，彩色叉为终点。青、紫、红的轨迹线用于个例。种子 2500 分阶段权重、标签 0、60 秒，随机或零初态 **12/61**，真样本预推断再释放 **48/48**。典型轨迹按终点类别选择，计数仍含全部终点。 | [逐终点指标](../paper_reproduction/type3_followup/diagnosis/metrics_staged_2500.json) · [典型路径数据](../paper_reproduction/type3_followup/visuals/representatives_staged_2500.json) |
| Fig12 [Type III 采样与重启比较](../presentation_assets/06_our_extensions/Fig12_sampling.png) | 横轴为原推断、四次重启、固定噪声、退火噪声、类别条件高斯混合模型（GMM）配最小二乘解码。纵轴为正确簇命中率，青、紫为在线、分阶段训练。每个训练日程用三个种子、每种子 288 个输出。按横轴方法依次为 **10.1／28.7／32.1／29.2／99.5%** 与 **23.8／43.1／38.0／39.5／100.0%**。重启按最小内部残差选候选，噪声用验证集选，GMM 最小二乘直接得到输入而不再迭代。这些数适用于该等频数据和已训练模型。 | [配置与计分](../paper_reproduction/type3_sampling/REPORT.md) · [柱状图原数据](../paper_reproduction/type3_sampling/summary_complete/aggregate.json) · [终点投影补图](../presentation_assets/06_our_extensions/panels/Fig12_endpoints.png) |
| Fig13 [MNIST 原解码图的后续推断](../presentation_assets/06_our_extensions/Fig13_mnist_trajectory.png) | 每列一个目标数字，行是 GMM 五维潜样本经本地 Type III 的 \(5\to10\to784\) 解码后的像素初始化，以及 3、12、30 秒的同一轨迹。底行给独立分类器结果。显示种子 610 每类别第一个样本。全 600 对中 **297** 张由目标不一致变一致，**12** 张反向变化，正确率 **10.3%→57.8%**。配对错置潜值条件没有显示类别匹配带来额外提高。 | [原始数组](../paper_reproduction/probability_baselines/mnist_extension/images_610.npz) · [配对统计](../paper_reproduction/probability_baselines/mnist_summary/paired.json) · [错配统计](../paper_reproduction/probability_baselines/mnist_latent_control/metrics.json) · [典型个例图及样本编号](../presentation_assets/06_our_extensions/panels/Fig13_typical_trajectories.png) |
| Fig14 [线性读出初始化的 MNIST 对比](../presentation_assets/06_our_extensions/Fig14_mnist_diversity.png) | 五维潜样本先由训练集拟合的岭回归解码，作为同一批输入初值，再进行 30 秒 PC 推断。左图为种子 610 目标 2 的前四个样本。右侧两图横轴是线性读出与加 PC 推断，纵轴分别为独立分类器目标正确率和相对真图的类内特征散布。细线为五个训练种子，粗线为均值。正确率 **35.3%→68.2%**，散布 **71.1%→42.8%**。类内散布计算每种标签下生成／参考图逐特征维度方差的均值之比再开平方，之后按标签汇总。该下降对应线性读出支路，Fig13 的原解码组散布为 **8.0%→9.2%**。 | [散布计算](../paper_reproduction/probability_baselines/mnist_pcn.py#L243) · [线性读出统计](../paper_reproduction/probability_baselines/mnist_report_data/summary.json) · [五种子结果](../paper_reproduction/probability_baselines/REPORT.md) |

原图阵列与补图可继续追溯。CIFAR-10 有两种生成式步长的完整数组。Sun 本地 MNIST 与 Ganjidoost MNIST 的所有种子图阵列与用于投影的合成终点均由索引列出。 [完整阵列及补图](../presentation_assets/FIGURE_INDEX.md) · [复放与渲染命令](../presentation_assets/FIGURE_INDEX.md#重新出图)

## 5. 使用事实时的限制与歧义

- **同一个词对应不同测量。** 原始 CIFAR 的真图准确率、末图重新前向分类、夹持状态能量、人对图像的辨认可分别变化。Sun 的同类均图余弦只评估向量方向的相似度。Ganjidoost 合成命中是高维中心半径条件，二维图仅用于投影。MNIST 的独立分类器目标命中、特征散布、特征簇覆盖、KID 与遮挡区误差测的也是不同对象。没有真人辨认数据或大脑生理记录。 [CIFAR 评估](../pcn_cifar10.py#L253) · [Sun 复现指标](../paper_reproduction/SUN_2020.md) · [Ganjidoost 本地指标定义](../paper_reproduction/probability_baselines/MNIST_PROTOCOL.md)
- **有限步结果与平衡。** 文件名包含 equilibrium 的噪声实验只有预定步数。生成式 CIFAR 的零残差来自单次逐层赋值。低维 Type III 只有经过全状态方程和稳定性分析的候选能称已验证的局部稳定点。MNIST 30 或 90 秒的状态未作这一归因。 [生成式代码](../gpcn_cifar10.py#L201) · [固定点与有限时间比较](../paper_reproduction/type3_followup/REPORT.md) · [MNIST 预算比较](../paper_reproduction/probability_baselines/REPORT.md)
- **论文与公开存档的运行设置区分。** Sun 定理适用条件见 §2.1，作者存档的 6 秒 MNIST 复放不等同于原表 4。本地对称线性核验不能外推到允许独立反馈的所有训练轨迹。Fig07 现用统一显示范围，本地初代脚本的旧图配置另行规定了逐图缩放，两者的原始余弦都由原数组计算。Ganjidoost Fig. 7(d) 的潜值生命周期仍有正文和图注用语的歧义，本地通过持续夹持、仅初始化和不给潜值三组分开验证。 [Sun 实现和论文差异表](../paper_reproduction/sun_ganjidoost_followup/REPORT.md) · [Sun 旧 MNIST 出图配置](../paper_reproduction/outputs/sun_mnist/config.json) · [Ganjidoost 线索消融](../paper_reproduction/probability_baselines/mnist_type2_latent.py)
- **提前提供的线索影响可比性。** Type II 得到模式对应的潜值，Type III 在 Fig09／11 暖起点组获得真样本信息，持续像素夹持另有一组。它们不能作为只给标签的成功率。本地 Fig12–14 是额外验证，采样、岭回归读出与错配对照均不是作者 Fig. 7 的生成协议。 [低维条件对照](../paper_reproduction/type3_followup/REPORT.md) · [MNIST 条件和额外读出](../paper_reproduction/probability_baselines/MNIST_PROTOCOL.md)
- **尚未完整复现。** Sun 的 50,000 张训练对照只有作者的一份已训练检查点复放。Ganjidoost 的所有合成场景、具体数值协议与 MNIST 下可靠的自主多形态生成没有完整恢复。已有证据可分为结构重建、有条件形成的生成结果和诊断，当前记录不足以判断未复现部分由哪项实现差异造成。 [Sun 复现覆盖](../paper_reproduction/sun_ganjidoost_followup/REPORT.md) · [Ganjidoost 复现与诊断](../paper_reproduction/probability_baselines/REPORT.md)
