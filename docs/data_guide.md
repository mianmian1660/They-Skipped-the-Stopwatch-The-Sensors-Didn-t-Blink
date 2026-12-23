# NFL Big Data Bowl 2027

[比赛主页](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) · [数据字典](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data) · [参赛规则](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/rules)

## 比赛要回答什么问题？

球员在选秀前联合体测（NFL Scouting Combine）中展现的动作特征，哪些能转化为 NFL 常规赛里的实际表现？NFL 希望参赛者利用每秒 10 帧的轨迹，找出传统体测成绩没有充分反映的信息，帮助球探评估新秀或帮助教练制定分位置训练计划。

本项目聚焦防守锋线（DL）选人评估。针对超过六成 DL 跳过传统敏捷测试、2025 届超三成跳过 40 码的“逃测缺考”现实，利用 6 项 DL 位置专项（重点含 `RUN_THE_HOOP_DRILL` 过弯专项，覆盖 96.6% 的 DL）的 10 Hz 2D 运动轨迹，预测新秀首年情境校正冲传施压 `Q`，并与传统体测、NFL 官方运动分及 2D 物理基线同口径对照，交付选秀室体检卡与赛季教练周报。见[项目首页](../README.md)、[任务定义](task_spec.md)、[深度学习方案](deep_learning_plan.md)和[分工与交付清单](team_plan.md)。

## 参赛与评审

- **提交截止**为北京时间 2027 年 1 月 7 日 07:59（UTC 1 月 6 日 23:59）。官方预计 1 月 7–25 日评审，1 月 26 日公布结果，日程以 Kaggle 为准。
- **赛道**分为公开组和大学组，每队最多 5 人。大学组的成员资格以 [Kaggle 参赛规则](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/rules)为准。两组奖金各 45,000 美元，受邀决赛团队另有机会赢得 10,000 美元。
- **提交形式**为 Kaggle Writeup。正文用清晰的 Markdown 排版，嵌入图表，附公开的 Kaggle Notebook。正文不超过 2,000 个英文单词，图表合计少于 10 个。大部分代码放在附录或 Notebook。
- **评审门槛**包括明确关联体测传感器轨迹与常规赛表现，以及满足上述报告完整性要求。只分析传统体测成绩、未用球员追踪数据的作品不计分。
- [**评分权重**](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/overview/submission-requirements)为美式橄榄球领域价值 30%、数据科学方法 30%、报告写作 20%、数据可视化 20%。

[团队分工与验收清单](team_plan.md)把官方评分项直接对应到五张核心图表：用逃测率趋势与 2D 过弯轨迹说明传统秒表的盲区，用三届跨角色信号说明动作转化，用四层统一基线与消融验证数据科学严谨性，最后用选秀室体检卡和每周对照个人体测基线的教练周报说明球队如何落地使用。

## 做冲传研究，先看哪几张表？

| 要回答的问题 | 使用的资料 | 使用时间 |
|---|---|---|
| 谁是防守锋线候选人？ | `combine_results.csv` 中的 `combine_position = DL`、传统体测和选前评分 | 选秀前 |
| 他是怎么加速、压弯、变向的？ | `combine_tracking.csv` 中的 6 项 DL 位置专项（含 `RUN_THE_HOOP_DRILL`、`PASS_RUSH_DRILL` 等） | 选秀前 |
| 球队可能要花多早的签？ | 公开模拟选秀的预计顺位 EDP | 选秀前 |
| 他在比赛中有几次机会，制造了几次压力？ | `games.csv` 和 `player_play.csv`，检查回合、站位、任务及 `time_to_pressure` | 往届用于学习，当届赛后核对 |
| 开球后第一秒及随后半秒，他实际往前推进了多少？ | `game_tracking_*.csv` 中从开球起的连续轨迹 | 往届用于学习，当届赛后核对 |
| 球队实际花了哪枚签？ | `players.csv` 中的真实选秀轮次和顺位 | 仅事后核对 |

EDP 来自 [Benjamin Robinson 为本届比赛公开的 Grinding the Mocks 数据](https://grindingthemocks.substack.com/p/grinding-the-mocks-provides-public)。运行 `bash scripts/run_baselines.sh` 时，脚本会核对并缓存文件在 `data/topic_review/24/edp.xlsx`。按 `draft_year + nfl_id` 关联体测结束两周后的快照，118 名防守锋线球员中有 100 人匹配成功。主模型不依赖 EDP 即可为全体 118 名 DL 打分，EDP 用于角色分组、选秀室分歧展示与历史对照。

赛后计数还要区分两个范围。首年可识别的冲传机会有 **12,007 次**。其中 **11,315 次**有符合要求的前 1.5 秒轨迹，可以查看分段推进。四分卫提前出手的回合仍能用于计算施压表现。

## 全部比赛数据

从 [Kaggle 数据页](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/data)下载原始 CSV 放入本地 `data/`（已被 `.gitignore` 忽略，不上传 GitHub）。解压后约 2.15 GiB。

| 文件 | 数据行数 | 列数 | 内容 |
|---|---:|---:|---|
| `data/players.csv` | 510 | 10 | 球员姓名、位置、大学、选秀年份和顺位 |
| `data/combine_results.csv` | 510 | 18 | 身体测量、40 码跑、折返跑、跳跃和评分 |
| `data/combine_tracking.csv` | 463,189 | 14 | 6,310 次体测尝试的逐帧运动轨迹 |
| `data/games.csv` | 1,002 | 7 | 赛季、比赛类型、周次和主客队 |
| `data/player_play.csv` | 314,197 | 64 | 球员在具体回合中的站位、路线、接球、施压和擒抱等信息 |
| `data/game_tracking_2023.csv` | 3,665,443 | 12 | 2023 赛季逐帧轨迹，156 名球员 |
| `data/game_tracking_2024.csv` | 7,827,944 | 12 | 2024 赛季逐帧轨迹，318 名球员 |
| `data/game_tracking_2025.csv` | 11,160,903 | 12 | 2025 赛季逐帧轨迹，448 名球员 |
| `data/player_career_successes.csv` | 510 | 9 | 累计出场、首发、攻防及特勤组上场回合与荣誉 |

### 关联数据时要注意什么？

1. **球员和体测**。用 `nfl_id` 关联球员表、体测成绩和轨迹。按 `nfl_id + event_id` 分组、按 `time` 排序可还原一次体测。两类轨迹均为 10 Hz，`x, y` 是位置，`s` 是速度（码/秒），`a` 是加速度（码/秒²）。
2. **比赛和回合**。先用 `game_id` 关联 `games.csv`，筛选 `season_type = 'REG'`。比赛表含 816 场常规赛、147 场季前赛和 39 场季后赛，其中 815 场常规赛有追踪记录。用 `game_id + play_id + nfl_id` 将比赛轨迹关联到球员回合表。统计回合时按这三个字段去重，避免把多帧算成多个回合。
3. **样本覆盖**。510 人都有体测轨迹，497 人出现在球员回合表，401 人有常规赛轨迹。传统体测成绩也有缺失，40 码跑有 424 人、三锥绕桩有 180 人、短距离折返跑有 201 人。读取时将 `NA` 视为缺失值。
4. **观察期**。2023、2024、2025 届分别有 160、177、173 人。比较累计表现时，较早进入联盟的球员有更长的观察期。可以先比较各自新秀赛季，或按有效回合数计算比率。

数据来源为 NFL 在 Kaggle 发布的比赛数据，下载于 2026-12-20。表中行数、覆盖人数和缺失情况均按本地文件统计。

## 离线交互式轨迹查看器

下载原始 CSV 到 `data/` 后，可在项目根目录运行以下命令本地生成交互式离线页面（生成的 HTML 已被 `.gitignore` 忽略，不上传 GitHub）：

- **比赛回合查看器**：运行 `.venv/bin/python report/build_games.py` 生成本地 `views/03_Game.html`，选择赛季、比赛、回合，点球员查看路线、站位与中英文解说。
- **体测轨迹查看器**：运行 `.venv/bin/python report/build_drills.py` 生成本地 `views/02_Combine.html`，选 `DL` 与 `RUN_THE_HOOP_DRILL` / `PASS_RUSH_DRILL`，拖动时间轴逐帧对比 10 Hz 轨迹。
- **入门互动图解**：运行 `.venv/bin/python report/build.py` 生成本地 `views/01_EDA.html`。

在新环境中安装依赖：

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
bash scripts/run_baselines.sh
```
