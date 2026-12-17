# Ganjidoost 的 stochastic PCHN

## Ganjidoost 的 stochastic PCHN

查阅了滑铁卢大学 2026 年 12 月 8 日答辩公告、2024 年正式会议论文全文与同年的 arXiv 论文，并在大学论文库与公开代码索引检索了博士论文完整标题、作者与 sPCHN 名称。在本轮可访问资料里找到答辩摘要和已有论文，未找到这份博士论文的全文、博士版本的运行配置或公开实现。答辩摘要称 sPCHN 在**回忆过程**加入受控扰动，用于离开模糊状态与非目标局部极小值。2024 正式论文 Fig. 8 展示 64 维人工图样的例子，从随机起点停在错误状态，扰动后 sPCHN 可以回到一个存储图样。该节主要展示受扰图样/回忆的行为，没有给出我们这次所需的逐步噪声注入位置、强度日程与终止准则的完整实现。该定性案例也没有测量固定类别标签时生成分布的正确性。2024 arXiv 论文 §3.3 独立观察了确定性 PCHN 的随机起点可能到达非目标平衡，并说明代码需索取。本轮 C/D 是在已训练 Type III 上增加可控扰动的工程对照，称为固定噪声与退火。[博士答辩公告](https://cs.uwaterloo.ca/events/phd-defence-scientific-computation-generative-predictive-coding-a-closer-look-into-the-brain-like-network) · [2024 会议论文，Fig. 8](https://assets.pubpub.org/5vbfk74s/GANJIDOOST-21716779873372.pdf#page=8) · [Online Training，§3.3](https://arxiv.org/html/2406.14723v1)
