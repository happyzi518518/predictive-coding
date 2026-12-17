# TagReverse 相关论文的独立复现

本仓库为课程精简版。复放所需的原始数组、权重和完整图阵列见[完整实验归档说明](../ARCHIVE.md)。

本目录保存 Sun & Orchard（2020）和 Ganjidoost & Orchard（2025）的复现、作者检查点复放及相关对照。原始 CIFAR-10 代码和权重位于仓库原有位置。

## 阅读结果

- [Sun & Orchard 2020](SUN_2020.md)
- [Ganjidoost & Orchard 2025](GANJIDOOST_2025.md)

## 运行

从 Git 仓库根目录运行。系统使用 Python 3.13、NumPy、PyTorch CPU 版和 Matplotlib，低维 Euler 核通过 MSVC 编译。使用 MNIST 的脚本从 `paper_reproduction/data/` 读取 IDX 文件，作者检查点复放从 `paper_reproduction/sources/peBogacz-master/` 读取公开材料。两类原始下载件保留在本地，克隆仓库后可分别从 [MNIST 镜像](https://ossci-datasets.s3.amazonaws.com/mnist/) 和 [peBogacz](https://github.com/jorchard/peBogacz) 补齐，文件名与校验值见 [SHA256.txt](sources/SHA256.txt)。

在 Visual Studio x64 Native Tools 的命令提示符下编译。命令的目标文件均在本目录。

    cl /nologo /O2 /EHsc /LD /Fopaper_reproduction\dynamics.obj /Fepaper_reproduction\dynamics.dll paper_reproduction\dynamics.cpp

在 PowerShell 或命令提示符下执行相应脚本。每轮的配置、模型、原始生成样本、统计和图表写在 outputs 下的具名目录。

    python -B paper_reproduction/sun.py --pilot
    python -B paper_reproduction/sun.py
    python -B paper_reproduction/sun_shallow.py
    python -B paper_reproduction/sun_shallow.py --symmetric
    python -B paper_reproduction/mnist_runs.py sun
    python -B paper_reproduction/multimodal.py --pilot
    python -B paper_reproduction/multimodal.py
    python -B paper_reproduction/multimodal.py --two-stage
    python -B paper_reproduction/multi_single_mode.py
    python -B paper_reproduction/mnist_runs.py multimodal --normalized-step
    python -B paper_reproduction/mnist_generation_audit.py

Sun 的旧目录 sun_synthetic 记录单样本更新的不匹配诊断，正式合成数据在 sun_batch_synthetic。Ganjidoost 在线版本中的非有限结果保留标记，独立的两阶段版本在 multimodal_two_stage。

进一步阅读 [Sun 与 Ganjidoost 原文跟进](sun_ganjidoost_followup/REPORT.md)、[Type III 诊断](type3_followup/REPORT.md)、[Type III 抽样对照](type3_sampling/REPORT.md) 和 [MNIST 复现](probability_baselines/REPORT.md)。

公开参考资料可见 [peBogacz](https://github.com/jorchard/peBogacz) 及 [文件哈希](sources/SHA256.txt)。
