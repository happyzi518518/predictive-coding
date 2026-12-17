# PCN 课程展示第二轮排版

本仓库为课程精简版。复放所需的原始数组、权重和完整图阵列见[完整实验归档说明](../../ARCHIVE.md)。

## 交付文件

- [可编辑 PPTX](PCN_Course_Presentation.pptx)
- [PDF 预览](PCN_Course_Presentation.pdf)
- [生成与渲染脚本](src/)

本目录的 PPTX 是人工编辑后的最终稿，PDF 从这份 PPTX 导出。共 24 页，封面与 17 张主讲页之后是参考文献及 5 张备用页。主讲备注内的建议时间合计 12 分钟。公式和实验图以独立高分辨率 PNG 嵌入 PPTX。网络结构、页面文字和图例是可编辑对象。

## 本轮改动

- 用两套字体与布局各渲染封面、原理、CIFAR-10 图阵列、线性衰减、网络结构及合成数据页。PowerPoint 导出 PDF 时替换了测试的 Noto Sans SC。正式版选用确认能渲染的等线 Regular／Bold、Inter 和 STIX 数学字形。
- 分类与反向推断的固定变量独立成页。生成式 CIFAR-10 实验与平方误差推导分开。MNIST 生成结果与结论分开。扩展后仍沿用终审材料的研究顺序。
- 判别式 CIFAR-10 主讲页把两种评价并排标清，完整推断曲线放备用页。生成式主讲页使用预先确定的五类，并在备用页保留十类原始对照。
- Sun 的几何图共用等比例坐标并标出垂线关系。Type I、II、III 的公共分类支路保持相同节点位置，Type II 从输入端分支，Type III 增加潜层回路。合成数据命中次数与对应生成条件同列。
- 完整实验协议、数值预算和来源置于备注。所有图件从原归档实验数据生成，沿用统一像素范围。几何图和单像素示意标明用于解释公式。

## 重建

从 Git 仓库根目录运行。Python 依赖 NumPy、Matplotlib、Pillow 和 PyMuPDF。Node 脚本使用工作区的 `@oai/artifact-tool`。若 Node 无法直接解析该包，可将 `RUNTIME_NODE_MODULES` 设为运行时包目录的绝对路径。生成器写入 `.work/generated_baseline.pptx`，便于复查设计，避免覆盖人工编辑稿。PowerPoint 导出脚本读取人工编辑稿。

```powershell
python -B course_presentation/design_v2/src/design_figures.py
node --check course_presentation/design_v2/src/deck.mjs
node course_presentation/design_v2/src/deck.mjs
powershell -NoProfile -ExecutionPolicy Bypass -File course_presentation/design_v2/src/render.ps1
python -B course_presentation/design_v2/src/inspect_output.py
```

要复查字体设计样稿，给 `deck.mjs` 与 `inspect_output.py` 增加 `--pilot`，给 `render.ps1` 增加 `-Pilot`。样稿和检查用图写入 `.work`。
