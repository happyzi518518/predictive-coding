# TagReverse 展示图索引

本仓库为课程精简版。复放所需的原始数组、权重和完整图阵列见[完整实验归档说明](../ARCHIVE.md)。

14 张主图按论文插图比例紧凑裁边，PNG 为 300 dpi。示意图、散点、曲线和柱状图另有同名 SVG。图内只保留简短英文标注，中文图注和实验条件在本索引。图像统一使用 RGB 或灰阶 [0,1]。真图、作者检查点复放、本地复现和扩展的出处在各条中注明。

## A–B 同学的 CIFAR-10

| PPT 图 | 短图注 / English caption | 来源、条件与可讲的结果 |
| --- | --- | --- |
| [Fig01 两套预测方向](00_overview/Fig01_task.png) · [SVG](00_overview/Fig01_task.svg) | 一套从图像预测类别，另一套从类别预测图像。 / *Discriminative and generative predictive coding.* | 开场示意。两套网络独立训练。箭头表示学习到的预测方向。 |
| [Fig02 判别式反推](01_classmate_discriminative/Fig02_cifar_discriminative.png) | 噪声初态 9/10 被原分类器复判为目标，图像仍主要是噪点。 / *Fixed-label inversion from noise and gray starts.* | 同学判别式权重，CPU 种子 42，灰图和噪声各 1000 步、Adam 步长 .05，冻结连接、固定标签、释放像素和四层隐藏活动。灰图 3/10。主图固定省去鹿、马两列，附录有全部类别与固定种子 1729 抽取的真图。 |
| [Fig03 误差、概率、实际图像](01_classmate_discriminative/Fig03_cifar_energy_score.png) · [SVG](01_classmate_discriminative/Fig03_cifar_energy_score.svg) | 预测误差和复判分数可以改善，图像依旧看不出物体。 / *Prediction-error energy, target probability and pixels.* | Fig02 同批快照。猫、鹿是典型复判命中，狗末步被判为鸟。能量由仍夹持标签的活动计算，目标概率由生成图另做一次前向得到。复判第一名与高绝对置信度有区别。曲线保留先升、后降和后期波动。 |
| [Fig04 两套 CIFAR 网络](02_classmate_generative/Fig04_cifar_comparison.png) | 生成式直出比较平滑，物体细节仍模糊。 / *Real images, discriminative inversion, top-down generation and class means.* | 同类测试真图、判别式噪声反推末步、生成式单次直出、该类 5000 张训练 RGB 平均图。只支持对画面差异的描述。两套网络的训练任务和权重不同。 |
| [Fig05 生成式噪声轨迹](02_classmate_generative/Fig05_cifar_generative_trajectory.png) | 从噪声推断与标签直出有很大差距。 / *Noise relaxation and direct top-down generation.* | 原生成式权重，种子 42，像素与三层隐藏活动自由，固定标签，同步裁剪梯度 300 步、步长 .08。四个固定类别。右列是同一权重的单次自顶向下输出，原始逐层能量为零。300 步是记录预算。 |
| [Fig05 步长复查](02_classmate_generative/panels/Fig05_step_check.png) | 减小步长降低残差，末步仍和直接生成不同。 / *Paired numerical step-size check.* | 新补一轮小成本推断，.02 × 1200 与 .08 × 300 共用起点和权重，步长乘步数都是 24。末步平均能量 322.3→192.4，达到像素边界的比例约 45.3%→28.5%，距直出图的活动 RMS 差 0.942→0.833。 |

[判别式原代码](../pcn_cifar10.py#L182) · [生成式原代码](../gpcn_cifar10.py#L201) · [原判别式摘要](../results/summary.json) · [原生成式摘要](../results_gpcn/summary_gpcn.json) · [CPU 配置、权重路径和哈希](appendix/cifar_replay/manifest.json)

[噪声快照及复判 logits（本地归档）](../ARCHIVE.md#experiment-artifacts) · [灰图数据（本地归档）](../ARCHIVE.md#experiment-artifacts) · [生成式原步长（本地归档）](../ARCHIVE.md#experiment-artifacts) · [小步长（本地归档）](../ARCHIVE.md#experiment-artifacts) · [真图索引和训练类均图（本地归档）](../ARCHIVE.md#experiment-artifacts) · [全部类别阵列](appendix/cifar/cifar_all_classes.png) · [Fig04 模型对照子图](02_classmate_generative/panels/Fig04_models.png) · [类均图子图](02_classmate_generative/panels/Fig04_means.png)

复判数字以本次 CPU 回放为准。与历史摘要相比，设备随机流和记录时刻不同，图中给的是本次运行的计数。

## C–D Sun 与多模态过渡

| PPT 图 | 短图注 / English caption | 来源、条件与可讲的结果 |
| --- | --- | --- |
| [Fig06 线性衰减四格](03_sun/Fig06_sun_decay.png) · [SVG](03_sun/Fig06_sun_decay.svg) | 仅活动衰减聚拢终点。训练和生成都加衰减，终点更接近真原型。 / *Paired weight-decay and activity-decay ablation.* | 星号就是全部两个三维训练输入，也是真原型。权重与活动两种衰减分别取 0 或 .05，四组共享初态。绘图用种子 2500 的每类 64 个终点和同四个固定索引的实测轨迹。三种子原型距离 0.855、0.792、0.483、0.057。机制重建通过解析核验。 |
| [Fig07 本地 MNIST](03_sun/Fig07_sun_mnist.png) | 小规模训练时，权重衰减让数字更容易辨认。 / *Local MNIST decay ablation.* | 784–600–10 本地 PCN，610–612，每类 100 张、6 轮。展示种子 610 每类第一个输出。无衰减、只活动、只权重、联合的原型余弦为 .343/.341/.722/.502。MNIST 是部分复现，四组排序依赖这里的设置。 |
| [Fig07 作者权重复放](03_sun/panels/Fig07_author_replay.png) | 同一份作者权重，只改生成时的活动衰减。 / *Fixed-checkpoint replay with the authors’ weights.* | 作者 MNIST50K 存档，兼容恢复后用作者 Predict，零初态、6 秒、2 ms，活动衰减 0/.01/.05。统一 [0,1] 下数字较暗。缺原作者无权重衰减的配对存档。 |
| [Fig08 单峰→双峰](04_multimodal_problem/Fig08_single_vs_two_modes.png) · [SVG](04_multimodal_problem/Fig08_single_vs_two_modes.svg) | 两组分类全对。同一个标签拆成双峰，生成点掉在两簇之间。 / *Unimodal versus bimodal under matched decay.* | 本地四维机制对照，种子 6901。两组用同样分类目标、噪声规模和两种衰减，分别拟合权重。绘 Tag 0，按四维半径判分，单峰命中、双峰失配。每个标签只求得一个不同的解析终点。 |

[Sun 论文](https://cs.uwaterloo.ca/~jorchard/academic/SunOrchard_NECO2020.pdf) · [四格原始权重、终点和配对初态（本地归档）](../ARCHIVE.md#experiment-artifacts) · [线性指标](../paper_reproduction/sun_ganjidoost_followup/run_02/metrics.json) · [单峰、双峰数组（本地归档）](../ARCHIVE.md#experiment-artifacts) · [MNIST 作者运行设置和哈希](../paper_reproduction/sun_ganjidoost_followup/author_mnist_replay/config.json)

[Fig06 仅活动衰减](03_sun/panels/Fig06_3.png) · [联合衰减](03_sun/panels/Fig06_4.png) · [Fig08 单峰](04_multimodal_problem/panels/Fig08_single_at_mean.png) · [双峰](04_multimodal_problem/panels/Fig08_two_balanced_modes.png) · [作者 MNIST 全图（本地归档）](../ARCHIVE.md#experiment-artifacts) · [本地 610（本地归档）](../ARCHIVE.md#experiment-artifacts) · [611（本地归档）](../ARCHIVE.md#experiment-artifacts) · [612（本地归档）](../ARCHIVE.md#experiment-artifacts)

## E–F Ganjidoost 与本地扩展

| PPT 图 | 短图注 / English caption | 来源、条件与可讲的结果 |
| --- | --- | --- |
| [Fig09 三种模型](05_ganjidoost/Fig09_type_models.png) · [SVG](05_ganjidoost/Fig09_type_models.svg) | Type II 借助固定潜值命中两簇。Type III 只给标签也能命中，成功率却低。 / *Type I, latent-clamped Type II and Type III.* | 原 20 维六簇，分阶段权重，种子 2500、Tag 0。Type I、II 是 12 秒终点 0/61、61/61，II 持续给对应簇的潜值。Type III 随机、给一个模式附近的真图作初值是 60 秒终点 12/61、48/48。两种 Type III 随后的迭代只固定标签，后者潜位置与误差从零开始。条件和预算不同。 |
| [Fig10 Ganjidoost MNIST](05_ganjidoost/Fig10_mnist_fidelity.png) | Type III 有时生成可辨认数字，延长迭代后仍有失败。 / *Partial reproduction of Ganjidoost Fig. 7.* | 种子 610 每类预先取第 2 个起点，训练每类 100 张。真图 K-means 像素中心、Type I .05 活动衰减、Type II 持续固定潜中心、Type III 只固定标签。Type III 的 30/90 秒共享起点。训练、求解和预算用本地配置，属于部分复现。 |
| [Fig11 稳定模式与访问失败](06_our_extensions/Fig11_type3_access.png) · [SVG](06_our_extensions/Fig11_type3_access.svg) | 两个真簇都含已核验的稳定点，随机起点多数走不到。 / *Stored modes and limited random-start access.* | 同一 Type III 权重和 Tag 0，左 12/61。右边先给真样本预推断隐藏活动，再彻底撤除真图，48/48。两组报告 60 秒，标线按终点类别取距离中位数的案例，保留全部终点。 |
| [Fig12 重启、扰动与 GMM](06_our_extensions/Fig12_sampling.png) · [SVG](06_our_extensions/Fig12_sampling.svg) | 加噪和重启能救回部分轨迹，等频簇上的 GMM 配一次解码命中率更高。 / *Random restarts, noise and latent GMM decoding.* | 在线和分阶段各 3 种子 × 288 输出。重启按最小模型残差选，噪声预先用验证集选。GMM 一次最小二乘命中 860/864 与 864/864。结果限于等频合成数据。后续原始空间 GMM 和普通 AE 对照见完整报告。 |
| [Fig13 MNIST 迭代前后](06_our_extensions/Fig13_mnist_trajectory.png) | PC 让同一解码图沿迭代发生可见变化。 / *Paired MNIST trajectories from the native decoder.* | 种子 610 每标签固定第一张，显示 0/3/12/30 秒。全 600 对 297 张从错变对，12 张从对变错。配错潜变量的对照未发现按正确类别抽 GMM 有额外贡献。 |
| [Fig14 纠偏与多样性](06_our_extensions/Fig14_mnist_diversity.png) · [SVG](06_our_extensions/Fig14_mnist_diversity.svg) | 更好认，但类内特征变化更少。 / *Target recognition and within-class feature spread.* | 同一批五维潜样本作岭回归线性读出，再继续 Type III 推断。五种子 35.3%→68.2% 类别正确，散布比 71.1%→42.8%。画面用 610 号种子目标 2 的前四张。这是线性读出支路的结果。 |

[Ganjidoost Fig. 7](https://assets.pubpub.org/y6z2zi5s/128-71749927994558.pdf#page=10) · [Type I/II 低维原指标与终点](../paper_reproduction/outputs/multimodal_two_stage/metrics.json) · [Type III 稳定点、完整轨迹与随机起点核验](../paper_reproduction/type3_followup/REPORT.md) · [扰动重启和 GMM 原配置](../paper_reproduction/type3_sampling/REPORT.md) · [MNIST 五种子与低维对照](../paper_reproduction/probability_baselines/REPORT.md)

[Fig09 Type II 子图](05_ganjidoost/panels/Fig09_3.png) · [Type III 随机](05_ganjidoost/panels/Fig09_4.png) · [Type III 模式附近](05_ganjidoost/panels/Fig09_5.png) · [Fig12 含失败的 96 个输出](06_our_extensions/panels/Fig12_endpoints.png) · [Fig13 典型纠偏和持续失败](06_our_extensions/panels/Fig13_typical_trajectories.png) · [案例索引](appendix/mnist/selected_mnist.json) · [遮挡对照（本地归档）](../ARCHIVE.md#experiment-artifacts)

完整随机图阵列按种子保存，每个小阵列一行一个目标数字，一列一个固定起点。

- Ganjidoost 全条件 30 秒 [610（本地归档）](../ARCHIVE.md#experiment-artifacts) · [611（本地归档）](../ARCHIVE.md#experiment-artifacts) · [612（本地归档）](../ARCHIVE.md#experiment-artifacts) · [613（本地归档）](../ARCHIVE.md#experiment-artifacts) · [614（本地归档）](../ARCHIVE.md#experiment-artifacts)
- 扩展迭代前后 [610（本地归档）](../ARCHIVE.md#experiment-artifacts) · [611（本地归档）](../ARCHIVE.md#experiment-artifacts) · [612（本地归档）](../ARCHIVE.md#experiment-artifacts) · [613（本地归档）](../ARCHIVE.md#experiment-artifacts) · [614（本地归档）](../ARCHIVE.md#experiment-artifacts)
- 长预算起点 [610（本地归档）](../ARCHIVE.md#experiment-artifacts) · [611（本地归档）](../ARCHIVE.md#experiment-artifacts) · [612（本地归档）](../ARCHIVE.md#experiment-artifacts) · [613（本地归档）](../ARCHIVE.md#experiment-artifacts) · [614（本地归档）](../ARCHIVE.md#experiment-artifacts)

## 重新出图

在 TagReverse 根目录运行。只重绘用最后一行。若还想重新推断，前三行读已有 CIFAR 缓存和检查点，并写进新的目录。原始源文件、历史结果和权重均可原样复用。

```powershell
python -B presentation_assets/replay_cifar.py --out presentation_assets/appendix/cifar_replay_rerun
python -B presentation_assets/replay_cifar.py --generative-step-check --out presentation_assets/appendix/cifar_step_check_rerun
python -B presentation_assets/render_figures.py --out presentation_assets/render_rerun --cifar-source presentation_assets/appendix/cifar_replay_rerun --cifar-step-source presentation_assets/appendix/cifar_step_check_rerun
python -B presentation_assets/render_figures.py
```

依赖现有 NumPy、Torch、Matplotlib 和 Pillow。低维结果来自原数组。Fig06 中的 $\bar{d}$ 是跨种子的平均原型距离，四条配对轨迹按原方程重放，并与存档终点核对。Fig08 的青色叉号代表反推点。合成数据投影只用于显示，命中仍按原空间计算。[种子、类别与渲染配置](figure_config.json) · [图册总览](PREVIEW.png) · [上游训练与复跑](../paper_reproduction/probability_baselines/REPORT.md)
