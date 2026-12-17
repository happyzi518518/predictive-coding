# 课程教学资料

| 材料 | Markdown | PDF |
| --- | --- | --- |
| 实验事实与来源 | [FACT_SHEET.md](FACT_SHEET.md) | [PDF](FACT_SHEET.pdf) |
| 知识讲解手册 | [KNOWLEDGE_GUIDE.md](KNOWLEDGE_GUIDE.md) | [PDF](KNOWLEDGE_GUIDE.pdf) |
| 逐页内容方案 | [PPT_CONTENT.md](PPT_CONTENT.md) | [PDF](PPT_CONTENT.pdf) |
| 课堂问答 | [QA.md](QA.md) | [PDF](QA.pdf) |
| 终审讲稿 | [SPEAKER_NOTES.md](SPEAKER_NOTES.md) | [PDF](SPEAKER_NOTES.pdf) |

终审逐页方案和讲稿保留原有编号。人工修订后的 [PPTX](../course_presentation/design_v2/PCN_Course_Presentation.pptx) 有 24 页，可直接查看对应页面的演讲者备注。

从仓库根目录运行 `node teaching_materials/build_pdfs.mjs` 可重新导出五份 PDF。脚本需要 Node 的 Marked、Playwright，Python 的 Matplotlib，以及本机 Edge 或兼容的 Chromium。可用 `RUNTIME_NODE_MODULES` 指定工作区的 Node 包目录，用 `PCN_BROWSER` 指定浏览器可执行文件。公式渲染为矢量图，中文正文保留可搜索文字。PDF 内的仓库链接指向个人 fork 的 main 分支。
