# CIFAR-10 Predictive Coding Networks 仓库审计

审计基线为 `a5ee0253084bb24279c27c6e9e8be44120e8088f`。以下行号以 `repo/` 为根，链接指向该版本本地源码。审阅覆盖四个 Python 脚本、两份结果摘要和跟踪文件清单。模型行为由静态代码推导，检查点、训练和生成结果未重新运行验证。现有文件名和调用链可定位两套演示，缺少同学当时使用的命令或输出文件名，因此无法唯一归属其展示。

## 1. 仓库结构与入口

| 路径 | 用途和代码入口 |
| --- | --- |
| [pcn_cifar10.py](../pcn_cifar10.py#L25) | 判别式 `ConvPCN`，向上预测。训练、前馈分类和标签固定的输入优化由 [`main` 364–524](../pcn_cifar10.py#L364) 串联。 |
| [gpcn_cifar10.py](../gpcn_cifar10.py#L25) | 生成式 `GenerativeConvPCN`，向下预测。[`main` 375–470](../gpcn_cifar10.py#L375) 串联训练、两种分类评估、噪声松弛和标签插值。 |
| [run_equilibrium.py](../run_equilibrium.py#L120) | `main` 加载既有判别式检查点，生成三种输入优化条件的图并更新摘要。 |
| [run_continuous_morph.py](../run_continuous_morph.py#L406) | `main` 加载同一判别式检查点并冻结参数，运行全类别时序、标签插值和真实图像改标签三项实验。 |
| `results/`、`results_gpcn/` | 分别跟踪判别式与生成式的 .pt、JSON、PNG/GIF。 |
| `data/cifar-10-batches-py/`、`__pycache__/` | 跟踪了 CIFAR-10 的五个训练批、测试批、元信息和 HTML，以及两个字节码缓存。 |

跟踪清单共 29 个文件。仓库无项目级 README、依赖清单、测试或独立生成器训练脚本。生成式训练、直接解码及生成演示均在 `gpcn_cifar10.py`。

## 2. 网络结构与活动

两套模型都是卷积与全连接混合结构，方向相反，各自实例化模块、训练优化器和参数，并分别保存检查点。卷积内部有常规空间核共享。模型间以及不同预测变换之间没有连接参数绑定，生成式网络未复用或转置判别式网络权重。

| 路径 | 活动形状（省略批维） | 预测模块 |
| --- | --- | --- |
| 判别式 [`ConvPCN.__init__` 38–72](../pcn_cifar10.py#L38) | x₀ RGB 3×32×32 → x₁ 64×16×16 → x₂ 128×8×8 → x₃ 256×4×4 | 每级 3×3 Conv2d、GroupNorm（8/16/32 组）、GELU、2×2 平均池化 |
| 判别式续 | x₃ → x₄ 512 → x₅ 10 | 展平、Linear、LayerNorm、GELU，再 Linear 输出类别分数 |
| 生成式 [`GenerativeConvPCN.__init__` 36–65](../gpcn_cifar10.py#L36) | x₄ 类别向量 10 → x₃ 256×4×4 | Linear、LayerNorm、GELU、Unflatten |
| 生成式续 | x₃ → x₂ 128×8×8 → x₁ 64×16×16 → x₀ RGB 3×32×32 | 每级 4×4 ConvTranspose2d、步长 2、padding 1。前两级有 GroupNorm（16/8 组）和 GELU。像素级用 Tanh |

`xs[i]` 是节点活动 xᵢ。预测值 μᵢ 是相邻活动经模块得到的张量。两者初始化时可以相等。迭代时，自由活动是通过 `detach().clone().requires_grad_(True)` 创建的叶子张量，可以偏离当步预测值。连接参数 θ 是模块参数，包括核、矩阵、偏置和归一化仿射参数。误差 ε 是用活动和预测值临时计算的残差。源码没有把误差设为单独随时间演化的状态。判别式 `layers[k]` 预测 xₖ₊₁，生成式 `layers[k]` 预测 xₖ，使用逐层标量时须显式区分索引。

## 3. 活动推断机制

令 J 表示预测模块对其输入活动的雅可比矩阵。

- 判别式 εᵢ = xᵢ − fᵢ(xᵢ₋₁; θᵢ)，i = 1…5。内部活动的梯度为 εᵢ − J(fᵢ₊₁)ᵀεᵢ₊₁，自由像素的梯度为 −J(f₁)ᵀε₁。实现见 [`ConvPCN.compute_energy` 90–109](../pcn_cifar10.py#L90)。
- 生成式 εᵢ = xᵢ − gᵢ₊₁(xᵢ₊₁; θᵢ₊₁)，i = 0…3。内部活动的梯度为 εᵢ − J(gᵢ)ᵀεᵢ₋₁，像素的梯度为 ε₀，自由标签的梯度为 −J(g₄)ᵀε₃。实现见 [`GenerativeConvPCN.compute_energy` 81–93](../gpcn_cifar10.py#L81)。
- 两个 `compute_energy` 都计算 E = ½ Σᵢ ‖εᵢ‖²，范数平方求和涵盖全部单元和批内样本。默认 `mean` 只除以批大小 B，`sum` 不除。公式中的梯度对应求和形式和未加额外正则的目标。判别式可返回分层能量。现有逐层显式精度均等效于 1，层宽不同会改变各能量项量级。

| 路径与源码 | 固定活动 | 自由活动与初始化 | 更新与步数 |
| --- | --- | --- | --- |
| 判别式训练 [`train_step_pc` 111–150](../pcn_cifar10.py#L111)，[`main` 399–428](../pcn_cifar10.py#L399) | x₀ 训练图、x₅ one-hot | x₁…x₄ 从 [`forward_init` 74–81](../pcn_cifar10.py#L74) 初始化 | 一次 `autograd.grad` 求全部自由活动的 ∇E，再逐元素裁剪到 [−5,5]，执行 x ← x − η·clip(∇E)。函数默认 15 步、η=0.1。主程实际 10 步、η=0.02 |
| 判别式分类 [`evaluate` 153–172](../pcn_cifar10.py#L153)，[`forward` 83–88](../pcn_cifar10.py#L83) | x₀ 测试图 | 隐层和 x₅ 由逐层预测赋值 | 一次向上前馈后对分数取 argmax，理论上构造 E=0，无迭代 |
| 生成式训练 [`train_step_pc` 95–132](../gpcn_cifar10.py#L95)，[`main` 404–424](../gpcn_cifar10.py#L404) | x₀ 训练图、x₄ one-hot | x₁…x₃ 从 [`top_down_init` 67–75](../gpcn_cifar10.py#L67) 初始化 | 同样对求和能量做裁剪梯度下降。函数默认 10 步、η=0.05。主程实际 8 步、η=0.04 |
| 生成式迭代分类 [`evaluate_gpcn_classification` 135–198](../gpcn_cifar10.py#L135) | x₀ 测试图 | x₄ 每维 0.1，x₁…x₃ 从该向量向下初始化 | 冻结参数，对 x₁…x₄ 用 Adam 优化求和能量 35 步、lr=0.1，再取 argmax。x₄ 进入更新后没有概率单纯形约束 |
| 生成式原型分类 [`evaluate_gpcn_classification` 145–165](../gpcn_cifar10.py#L145) | 10 个 one-hot 用于预先生成原型 | 无自由活动优化 | `torch.cdist` 计算图像到各原型的欧氏距离，取最近类别 |
| 判别式基本图像生成 [`relax_input_to_equilibrium` 182–289](../pcn_cifar10.py#L182)，[调用 463–486](../pcn_cifar10.py#L463) | x₅ 为 10 类 one-hot | x₀ 全灰或 σ=0.3 的截断高斯噪声，x₁…x₄ 从 x₀ 前馈初始化 | Adam 最小化批平均能量，可加像素 L2/TV。图像和隐层各 lr=0.05，共 1000 步。每步投影像素范围 [−1,1] |
| 判别式较长松弛 [`relax_input_to_equilibrium_converged` 15–117](../run_equilibrium.py#L15)，[调用 131–150](../run_equilibrium.py#L131) | 同上 | 灰色条件实际加 σ=0.02 噪声，另一条件为 σ=0.25 截断噪声，隐层前馈初始化 | Adam + 余弦退火，目标为批求和能量，可加 L2/TV。2500 步，初始 lr=0.02，像素每步投影 |
| 生成式直接解码 [`generate` 77–79](../gpcn_cifar10.py#L77) | x₄ one-hot 或插值向量 | x₃…x₀ 逐级赋值为预测值 | 一次向下前馈，无活动优化循环。各残差理论上同时为零 |
| 生成式噪声松弛 [`run_noise_to_equilibrium_all10` 201–267](../gpcn_cifar10.py#L201) | x₄ 为 10 类 one-hot | x₀ 为 σ=0.6 截断噪声，x₁…x₃ 独立用 σ=0.3 高斯初始化，种子 42 | 冻结参数，求和能量的裁剪梯度下降 300 步、η=0.08，像素每步投影到 [−1,1] |

所有迭代路径均先用同一轮活动求全部梯度，再更新活动。手写循环中的逐张量原地写入也使用已计算的梯度，因此是同步更新。Adam 路径同样在一次反传后更新其全部活动参数，实际步长受优化器状态影响。像素投影或傅里叶参数化另行约束图像。

迭代路径按固定预算停机。源码没有梯度、能量变化或状态变化的早停判据。`converged` 和图中的 `F*` 是命名。判别式两种像素松弛的 `final_total_energies` 取最后一次更新前缓存，而最终逐层能量和图像在更新、投影后重算，时间点不同（[182–289](../pcn_cifar10.py#L182)，[64–117](../run_equilibrium.py#L64)）。生成式噪声实验在步后记录，并与直接解码做对照。仓库 [`summary_gpcn.json` 17–28](../results_gpcn/summary_gpcn.json#L17) 记录的 300 步末能量约为 237–425，根据 [`record` 233–241](../gpcn_cifar10.py#L233) 为逐样本能量，仍可与直接解码的零残差基线区分。

## 4. 连接权重训练

- 两套构造函数仅创建 PyTorch 层，沿用框架默认参数初始化。脚本在建模前设 `torch.manual_seed(42)`，从新实例开始训练。判别式 `main` 训练 25 epoch，AdamW 初始 lr=5e−4、weight decay=1e−3，每个 epoch 结束做余弦调度，按测试准确率保留最佳权重。生成式训练 12 epoch，AdamW 初始 lr=1e−3、weight decay=1e−4，做余弦调度并保存最后模型。两者批大小均为 256。见 [`pcn_cifar10.main` 396–460](../pcn_cifar10.py#L396)、[`gpcn_cifar10.main` 398–435](../gpcn_cifar10.py#L398)。
- 每批先冻结 θ，固定图像和 one-hot 标签，执行上表的活动推断。再启用 θ 梯度，分离所有活动，以这些固定活动重建批平均能量，调用 `backward()`、全参数梯度范数裁剪至 5、AdamW 更新一次。标量能量虽整体反传，但每个变换只出现在自身残差项内，活动已脱离原图，因此权重梯度来自本地残差，不穿过推断迭代或其他预测模块。代码用 autograd 和 AdamW 实现，注释中的 Hebbian 指本地误差信号。见两版 [判别式 `train_step_pc` 117–148](../pcn_cifar10.py#L117) 和 [生成式 `train_step_pc` 101–130](../gpcn_cifar10.py#L101)。
- 权重训练目标是平方预测误差。`one_hot` 是节点的固定目标，分类评估取 argmax，图像展示中出现的 softmax 只用于汇报类别概率。源码的 L2/TV 是部分图像优化实验的辅助目标，AdamW 的 weight decay 作用于连接参数。误差精度 πᵢ 则表示每个残差项的系数，当前没有估计或配置 πᵢ 的接口。见 [`compute_energy` 90–109](../pcn_cifar10.py#L90)、[`relax_input_to_equilibrium` 242–275](../pcn_cifar10.py#L242)、[生成式 `compute_energy` 81–93](../gpcn_cifar10.py#L81)。
- 仓库已有 `results/conv_pcn_cifar10.pt` 与 `results_gpcn/gpcn_cifar10.pt`。两个判别式后处理脚本显式加载前者，生成式的主程写后者且继续使用内存中的模型。两条训练主程均从新模型开始。已有检查点可供后续只推断实验使用，实际可加载性本次未运行验证。见 [判别式 `main` 458–460](../pcn_cifar10.py#L458)、[`run_equilibrium.main` 120–129](../run_equilibrium.py#L120)、[`run_continuous_morph.main` 406–417](../run_continuous_morph.py#L406)、[生成式 `main` 432–452](../gpcn_cifar10.py#L432)。

## 5. 生成实验与模糊来源

### 生成式网络的类别原型

输入是 10 维类别条件。固定 one-hot 时，`generate` 对每类确定性地产生一个 3×32×32 输出。类别插值采用 (1−α)eₐ+αeᵦ，五对类别各 11 个 α，一次解码各条件。这里没有独立的噪声潜变量。独立噪声只出现在松弛演示的活动初值中。该演示保存逐步图像、GIF 和 300 步结果，并与直接解码对照。见 [`generate` 67–79](../gpcn_cifar10.py#L67)、[`run_noise_to_equilibrium_all10` 201–333](../gpcn_cifar10.py#L201)、[`run_gpcn_label_interpolation` 336–372](../gpcn_cifar10.py#L336)。

类别条件合并了同类图像的姿态、位置和背景差异。对固定输入拟合像素平方误差时，条件均值会弱化彼此不对齐的细节。此处训练实际拟合的是经隐层松弛后的多层预测残差，首层像素预测项仍是平方误差，但直接解码结果不能严格等同于逐类像素均值。32×32 分辨率和确定性类别瓶颈限制了输出细节及类内变化。源码中的训练图像变换为翻转和归一化，无显式模糊。转置卷积容量、训练预算、数据分布各自贡献多少，需对照实验。图表双线性显示可能增加视觉平滑，记录到的噪声松弛末能量又说明有限步数是另一变量。见 [模型 36–65](../gpcn_cifar10.py#L36)、[训练 95–130](../gpcn_cifar10.py#L95)、[绘制 265–299](../gpcn_cifar10.py#L265) 和 [数据 388–399](../gpcn_cifar10.py#L388)。

### 判别式网络产生输入图像

判别式生成沿用分类器的 θ，给定目标类别后反向优化 x₀ 或它的傅里叶参数，以及 x₁…x₄。输出是优化后的 RGB 输入状态。目标约束类别和层间一致性，对同一个类别可有多个像素解，所得图像未必有自然图像细节。灰色开始的基本实验也可能因初始化进入差的解。三种连续演示共用冻结的检查点，具体如下。

| 实验与产物 | 代码依据 |
| --- | --- |
| 灰色、噪声、灰色 + L2/TV 的十类平衡输入图 | [`pcn_cifar10.main` 463–495](../pcn_cifar10.py#L463) 的 1000 步实验，或 [`run_equilibrium.main` 120–216](../run_equilibrium.py#L120) 的 2500 步版本，两者可写同名网格。 |
| `continuous_evolution_10classes.{png,gif}` | [`run_temporal_trajectory_all10` 51–174](../run_continuous_morph.py#L51)，标签固定，随机小幅频谱和前馈隐层起步，Adam 1200 步，频谱按 1/f¹·³ 缩放，加像素 TV，余弦退火。 |
| `label_interpolation_morph.png` | [`run_label_interpolation_morph` 183–275](../run_continuous_morph.py#L183)，固定当前插值标签。频谱和隐层从上一 α 热启动，Adam 每个 α 重建。每对首点 900 步，其后每点 350 步，1/f¹·³ 和 TV。 |
| `real_image_target_morph.png` | [`run_real_image_to_target_morph` 278–403](../run_continuous_morph.py#L278)，从前 500 个测试样本中按原类分数选图，固定另一目标标签，零扰动起步。Adam 800 步，优化 1/f¹·² 缩放的傅里叶扰动和隐层，并对像素扰动加 TV。整张图都可以改变。 |

傅里叶缩放压低高频更新尺度，TV 惩罚像素邻域差异，均会使连续演示变平滑。真实图像变形有明确初始纹理，渲染用双线性插值。`gaussian_blur_2d` 虽在脚本定义，但三条演示路径没有调用。基本平衡实验用像素空间优化并以 nearest 绘图，灰色/噪声条件也有无 TV 的对照。相关函数为 [`run_continuous_morph` 18–48](../run_continuous_morph.py#L18)、[`tv_loss` 175–179](../pcn_cifar10.py#L175) 和 [`save_equilibrium_grid` 292–325](../pcn_cifar10.py#L292)。两套生成路径均没有像素掩码接口。观察者仅凭图像无法区分目标、活动预算及可视化分别造成的模糊。

## 6. 复现入口

以下是未来复现方法。执行时使用已有 PyTorch、torchvision、NumPy、Matplotlib、Pillow 环境和仓库自带数据，固定库版本及设备以便比较。仓库未提供版本锁。脚本会在脚本旁写入产物，建议在单独的实验副本运行既有命令以保留基线文件。本次仅静态核对命令与调用链。

| 目标 | 入口 | 条件 |
| --- | --- | --- |
| 判别式平衡图、能量曲线和更新后的摘要 | `python run_equilibrium.py` | 加载 ConvPCN 检查点，依赖现有 `results/summary.json`。三组共 7500 个批量活动更新步。见 [`main` 120–216](../run_equilibrium.py#L120)。 |
| 判别式三项连续演示 | `python run_continuous_morph.py` | 加载 ConvPCN 检查点，真实图像实验读取本地测试集且 `download=False`。标签插值本身需 5×(900+10×350)=22,000 步，另有时序和变形步数。见 [183–240](../run_continuous_morph.py#L183)、[278–289](../run_continuous_morph.py#L278)、[`main` 406–432](../run_continuous_morph.py#L406)。 |
| 生成式解码与噪声动画 | 在独立驱动中导入 `GenerativeConvPCN`，用 `torch.load(..., map_location=device, weights_only=True)` 和 `load_state_dict` 加载其 .pt。将实验输出目录传给 `run_noise_to_equilibrium_all10` 或 `run_gpcn_label_interpolation`。单次前馈用 `model.generate(torch.eye(10, device=device))`。 | 创建输出目录，模型和标签放在同一设备。检查点的保存格式见 [433–434](../gpcn_cifar10.py#L433)。噪声函数会冻结模型参数，有后续训练时应恢复其状态。 |
| 从头重训并生成训练入口的全套产物 | `python pcn_cifar10.py` 或 `python gpcn_cifar10.py` | 前者 `download=True`，本地数据缺失时可能下载。后者 `download=False`，要求本地数据可用。两者都会写检查点和结果。见 [判别式 377–406](../pcn_cifar10.py#L377)、[生成式 388–410](../gpcn_cifar10.py#L388)。 |

仓库现有 JSON 报告判别式测试准确率 81.03%，生成式迭代分类 13.03%，最近原型分类 28.22%。这三项对应不同的推断路径和检查点，属于上游记录。见 [`summary.json` 第 2 行](../results/summary.json#L2) 和 [`summary_gpcn.json` 2–5](../results_gpcn/summary_gpcn.json#L2)。判别式代码按测试准确率选最佳 epoch，后续严谨评估应另设验证集。

## 7. 研究拓展

首轮 A–C 都可以固定同一检查点和全部 θ，只优化活动。逐层误差权重设为外部超参数 πᵢ，目标改为 Eπ = ½ Σᵢ πᵢ‖εᵢ‖²。权重乘在平方和上，若实现为 `(πᵢ * εᵢ)**2`，实际权重会变成 πᵢ²。最小改动可在新的实验驱动中使用已有 `model.layers` 实现加权残差，无需先修改原模型或训练脚本。若未来将该接口纳入模型，需要处理下列直接手算能量的调用点。

### A. 部分图像约束下的图像补全

- **可行性和改动。** 现有优化器能让 x₀ 和隐层自由变化，但无掩码机制。首选借鉴 [`gpcn_cifar10.run_noise_to_equilibrium_all10` 247–254](../gpcn_cifar10.py#L247)。新实验驱动每轮都构造 `x0 = torch.where(mask, observed, x0_free)`，只让未知区域接受活动梯度，像素保持在 [−1,1]。隐层可从观察图初始化或由先验标签向下初始化。判别式可复用 [`pcn_cifar10.relax_input_to_equilibrium` 217–255](../pcn_cifar10.py#L217) 或 [`run_equilibrium.relax_input_to_equilibrium_converged` 48–87](../run_equilibrium.py#L48) 的像素路径。标签已知时固定类别，标签未知时另行规定候选枚举或带约束的自由标签。不要在标准补全评分中泄露真实标签。
- **训练、精度及开销。** 原有检查点即可试验，精度可先全 1，之后独立配置。难度低到中，单步是一次预测和一次活动梯度计算。gPCN 像素层在其他活动固定时的未知像素最优值等于 g₁(x₁) 对应像素，只要 π₀>0、无额外像素正则，因此还可用此关系消去自由像素、只优化隐层，最后拼回已观测值。采用它时要记录求解方式，有限步轨迹会发生变化。
- **有效性。** 检查输入归一化、掩码通道广播和已观测像素误差为零。缺失区单独计算 MAE/PSNR，和直接原型拼接、简单插值做对照。类别瓶颈可能只给平均原型。判别式只要求分类一致性，可能出现低能量、低保真解。直接用真实图全图初始化会泄露待补像素。傅里叶参数会影响全图，像素掩码应在空间域应用。

### B. 感觉证据与高层先验的竞争

- **可行性和改动。** 原模型无独立设置 πᵢ 的接口。以生成式四项加权能量为主，将 π₀ 对应到观测像素处的底层残差，将高层权重如 π₃ 对应到与固定标签预测 x₃ 的耦合。在有遮挡或不一致的类别线索下扫描 π₀/π₃，其余保持固定。保留已观测像素的硬约束时，π₀ 调的是其残差传给隐层的力度。若要让观测像素自身也可妥协，改用软约束并另设观测项 ½λ‖M⊙(x₀−y)‖²，λ 与 π₀ 分开记录。实现位置见 [生成式 `compute_energy` 81–93](../gpcn_cifar10.py#L81)、[生成式分类 167–181](../gpcn_cifar10.py#L167) 和 [噪声松弛 247–259](../gpcn_cifar10.py#L247)。
- **训练与计算。** 只研究推断可直接冻结 θ，分别给四项或判别式五项设置正标量。不需重训，单步增量接近可忽略，总量随样本数、权重组合和步数成倍增长。若要研究长期在特定精度下学习的网络，才另设训练对照。
- **有效性。** 只固定标签且所有较低活动自由时，gPCN 的直接解码让全部残差归零。任何严格正的 πᵢ 都允许同一零能量解。由噪声起步可能出现暂态差异，但不足以证明平衡时存在证据竞争。需要额外观测或冲突约束。将 πᵢ 设为 0 会解除对应耦合。同比放大所有权重不改变纯能量最优解，却可能通过步长、Adam 数值项、投影和梯度裁剪改变有限步轨迹。

### C. 层级精度对内部活动和最终图像的影响

- **可行性和改动。** 复用 A 的约束和 B 的加权目标，实现同图、同掩码、同初始活动、同求解器的配对扫描。记录各层活动的轨迹、对全 1 基线的 RMS 变化、原始半平方误差、单元均方残差和加权能量，另行保存最终像素与缺失区指标。现有 [`pcn_cifar10.compute_energy` 90–109](../pcn_cifar10.py#L90) 能返回逐层能量，[生成式 `record` 233–241](../gpcn_cifar10.py#L233) 只留总能量和图像，需在新驱动中扩展记录。
- **改动范围、训练与计算。** 首轮可在同一新驱动独立完成，无需重训。若要将精度接入原有判别式演示，还需覆盖手算能量的 [`pcn_cifar10.relax_input_to_equilibrium` 231–268](../pcn_cifar10.py#L231)、[`run_equilibrium` 64–99](../run_equilibrium.py#L64) 和 [`run_continuous_morph` 86–117](../run_continuous_morph.py#L86)、[229–246](../run_continuous_morph.py#L229)、[353–365](../run_continuous_morph.py#L353)。生成式噪声演示的日志也重复写了能量公式。应让更新和日志遵循同一残差定义。实现难度中等。全量活动快照的存储随样本、步数和扫描规模增长，可按选定步采样。
- **有效性。** 按层尺寸分别报告总量和单元均值，避免把维度差当成精度效应。控制随机种子、掩码、总权重尺度、TV、活动优化率和梯度裁剪频率。记录固定预算时的结果和终态判据，例如连续窗口内自由活动 RMS 变化及能量变化，处于像素边界时可另看投影更新量。用相同初始化复跑全 1 权重，检查基线一致与参数未更新。把不同步数、局部极值、正则变化和可视化插值作为可独立控制的因素。
