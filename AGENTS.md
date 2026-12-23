# NFL 项目协作约定

## 训练与算力

- 深度学习训练优先使用服务器上的两张 RTX 4090，通过已配置的 SSH 别名 `ssh zgy` 登录。连接方式和调度说明放在本文件，不写进 README.md。
- 每次训练前先运行 `ssh zgy 'nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv && nvidia-smi'`，核对卡号、显存、利用率和已有进程。不要假定 0、1 号卡空闲，不中断或抢占已有任务。
- 进入远端项目根目录后先确认 PyTorch 能识别 CUDA，并用 `CUDA_VISIBLE_DEVICES` 限定已确认空闲的卡。两张卡空闲时优先并行跑不同配置或随机种子，使用独立输出目录与日志，避免覆盖。
- 卡都忙时，小实验可在本机 Apple Metal（`DEVICE=mps`）或 CPU 上运行。原始比赛数据、模型权重和逐人预测留在 `data/`，不提交凭证、私钥、虚拟环境、原始轨迹或本地归档 `archive_local/`。

## 当前实验约定（v3.0 最终定稿）

- 研究主线已锁定为 **逃测时代用 10 Hz 多专项 2D 轨迹评估 NFL 防守锋线（DL）新秀**。通俗说明与记分牌见 [README.md](README.md)，任务定义见 [docs/task_spec.md](docs/task_spec.md)，深度学习与消融见 [docs/deep_learning_plan.md](docs/deep_learning_plan.md)，分工与五图清单见 [docs/team_plan.md](docs/team_plan.md)。不再换题，不得因结果不佳改动主指标或调弱基线。
- 候选人群为 `combine_results.csv` 全部 118 名 `combine_position = DL` 球员（不依赖外部 EDP 即可全部打分；EDP 用于角色分组、选秀室分歧展示与对照切片）。2023 届训练（18 人可评），2024 届验证（22 人可评），固定后用 2023–2024 届（40 人可评）重训，2025 届（24 人可评）为已查看过的历史回测。按人隔离，补值、标准化、情境参照、预训练与回归权重全部只用往届；真实选秀顺位、当届比赛和是否满 50 次机会绝不可进入预测。
- 唯一主目标为新秀首年常规赛情境校正冲传施压 `Q`（每 100 次冲传比同类任务往届预期多制造的施压次数，满 50 次机会计入评估，不足单列不补零）。同时汇报全体可评 DL 与**敏捷逃测子集**（跳过三锥与短折返，2024 届 14 人、2025 届 15 人）的 MAE、Spearman 秩相关 $\rho$、同角色成对胜率及按人配对 Bootstrap 95% 区间。
- 四层统一基线共用同一零调参标准化岭回归（`penalty = 1.0`）：**B0 历史均值**、**B1 传统体测表**、**B2 官方运动分**（`ngs_athleticism_score`）、**B3 10 Hz 2D 物理量**（6 项 DL 专项峰值速度/峰值加速度/过弯向心加速度，含 `RUN_THE_HOOP_DRILL`），另附 `1D 速度` 对照、`B2+B3` 融合及含大学表现的 `NGS Final` 参照。
- **复现与两人并行打分**：
  - 复现四层基线与防泄漏自检：`bash scripts/run_baselines.sh`（汇总表输出至 `results/`，逐人文件留在 `data/topic_review/30/`）。
  - 两人各自方法脚本放在 `src/methods/`，将两届嵌入或预测 CSV 导出到 `data/topic_review/30/methods/<方法名>/`，运行 `.venv/bin/python src/eval_submission.py --dir data/topic_review/30/methods/<方法名> --name <显示名称>` 一键生成记分牌、身份错配打假校验与往届相似模板。
