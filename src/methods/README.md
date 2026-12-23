# 两人并行方法目录（`src/methods/`）

把你和队友各自的建模脚本独立放在本目录（例如 `method_a_tcn.py`、`method_b_transformer.py`），输出文件保存到各自目录 `data/topic_review/30/methods/<方法名>/`，然后运行统一打分器查看记分牌：

```bash
.venv/bin/python src/eval_submission.py --dir data/topic_review/30/methods/<方法名> --name <显示名称>
```

## 支持的两种提交格式

1. **格式 A（交低维表征，推荐）**
   - 文件：`2024_embeddings.csv`（含 ≤2024 届 DL）、`2025_embeddings.csv`（含 ≤2025 届 DL）
   - 列：`nfl_id, z0, z1, ...`（建议 ≤ 4–8 维防过拟合；每折表征必须严格仅用 `< fold_year` 的历史数据训练）
   - 打分器会自动接入与 B0–B3 完全相同的岭回归（`penalty=1.0`），同时输出单模型、`B2+Ours`、`B3+Ours`、身份错配打假检验，并自动生成 `2024_comps.csv` / `2025_comps.csv`（往届最像的 3 名冲传模板）。

2. **格式 B（直接交选前预测）**
   - 文件：`2024_preds.csv`（2024 届 37 名 DL）、`2025_preds.csv`（2025 届 44 名 DL）
   - 列：`nfl_id, pred_Q`
   - 打分器直接按完全相同的口径打印记分牌并与 `B1 / B2 / B3` 对比。
