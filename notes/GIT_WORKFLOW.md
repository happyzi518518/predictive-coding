# PCN 研究协作 Git 工作流

Git 工作区在 TagReverse 的 `repo/`。当前研究分支是 `analysis/pc-mechanism`，基线为上游的 `a5ee025`。原始判别式和生成式 PCN 的 29 个版本文件保留原路径与内容。复现实验、课程图件及教学材料位于仓库内独立目录。

| Remote | 用途 |
| --- | --- |
| [upstream](https://github.com/kub-inst/predictive-coding) | 原始仓库。本地 `main` 仍跟踪 `upstream/main`。 |
| [origin](https://github.com/happyzi518518/predictive-coding) | 个人 fork。默认推送目的地为这份 fork。 |

## 审查本地贡献

```powershell
git status --short --branch
git remote -v
git branch -vv
git diff --cached --stat
git diff --cached --name-status
git diff --cached --diff-filter=MD
```

在当前研究分支确认署名与贡献内容后，可提交、推送到 fork，再从 fork 的研究分支向选定的目标仓库和分支发起 PR。

```powershell
git commit -m "Add PCN paper replications and course materials"
git push -u origin analysis/pc-mechanism
```

## 同步上游

```powershell
git fetch upstream
git switch main
git pull --ff-only
git switch analysis/pc-mechanism
```

若当前网络需要已有代理，可在单条命令中加入 `-c http.proxy=http://127.0.0.1:65532`。保持 GitHub 上游历史，避免强制推送和硬重置。同步上游前先收尾或移走研究分支待提交的改动。
