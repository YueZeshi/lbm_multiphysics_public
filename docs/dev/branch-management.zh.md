# 分支管理与合并流程

> 只讲**怎么做**；规则条目见仓库根 `CONTRIBUTING.md` §9（R78–R83），冲突时以 `CONTRIBUTING.md` 为准。
> 维护者：Sylvain (ZeshiYUE)

## 1 分支模型

- `develop` = **集成分支**，稳定且完成验证的修改同步到此分支并在此提交；`main` = 稳定发布线（只接受从 `develop`
  并入的稳定版本，发版打 tag）。
- 可在临时/功能分支开发；稳定修改合入 `develop` 后，过程分支无需单独提交，可删除。分支前缀：`feat/`、`fix/`、`refactor/`、`perf/`、`docs/`。
- `main` 只用于发布，不将一般日常修复直接提交到 `main`。
- 分支清单**不写死在文档里**：现场查 `git branch -a` / `git branch --contains <sha>`。

## 2 工作流

```bash
git switch develop && git pull origin develop

# 可选：临时工作分支，不要求在此提交
git switch -c fix/<slug> develop
# ...实现并验证...

# 稳定修改同步回 develop，在 develop 创建提交
git switch develop
git merge --no-ff fix/<slug>
git status --short
git diff --cached --stat
git commit -m "fix: <行为变化>"
git push origin develop

# 合入提交后可清理临时分支
git branch -d fix/<slug>
```

也可直接在 `develop` 上完成稳定修改并提交。

`main` 只在 `develop` 稳定（快道 + 相关 slow 门绿）后并入：
`git switch main && git merge --no-ff develop && git tag vYYYYMMDD`。
多 worktree 并行时每条线用独立分支名，收拢时统一合回 `develop`。

## 3 合并门（AGENTS R80–R83）

**合并前**

1. `git merge-base HEAD <remote>/<branch>` 判断分叉性质（纯落后 vs 内容分叉）。
2. `git merge-tree --write-tree <a> <b>` 预览；`<<<<<<<` 计数为 0 才算零文本冲突
   （文档正文里的 `+CONFLICT` 字面串不算）。

**合并后（按顺序，缺一不可）**

1. `python -m compileall -q src tests scripts` —— 语义伤害的第一道门。
2. 全仓 `ruff --isolated --select F821`：本支**增量**归零，存量逐项点名。
3. 常驻门 `tests/misc/test_no_shadowed_definitions.py` + 合并孤儿（merge-orphan）扫描。
4. 语义碰撞：`python scripts/experiments/extract_kernel_formulas.py compare <treeA> <treeB>`。
5. **对方本轮新增/改过的门在合并树上重跑**；slow 改过的腿在新老两棵树各跑一次再判归因。

> 教训（R82）：合并采纳「删导入」+「新增使用」会留下 `NameError: name 'BC' is not defined`；
> 孤儿扫描盯的是被删的**定义**、看不见被删的**导入**，compileall 能抓到。文本零冲突 ≠ 语义零伤害。

## 4 远程

- **唯一远程** = `origin` → `https://gitee.com/yuezeshi/lbm_multiphysics.git`（fetch 走 https，push 走
  `git@gitee.com:yuezeshi/lbm_multiphysics.git`；`git remote -v` 现场核对）。
- 没有 `gitee` / `github` / `ssd` / `usb` 这些远程：旧文档里的 `gitee/develop` 与 `LBM_porousChem`
  是历史遗留（改名前的旧名 + 不存在的第二条远程），见到即按本文件更正。
- push 前 `git remote -v` 核对目标；`git branch -a` 核对远端分支状态。
- 推送前 `git diff <merge-base> <other-tip> -- CONTRIBUTING.md docs/` 为空，才算没丢对方文档（R83）。

## 5 记录

历史整合过程留在 git 历史里（`git log --merges`、`git show <sha>`），本文件不再复述流水账。
需要留档的决策写进 commit message（「旧行为 → 新行为 + 理由 + 退役条件」）或 `docs/audit/`；
不写易变计数，只写「怎么得到读数」（AGENTS R72）。
