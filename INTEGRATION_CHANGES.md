# 本地整合版改动说明

工作区：`review/final-integration`  
整合方式：通过合并原 PR 保留组员提交与作者；下列修复另作整合提交。

## 原 PR 内容

- PR #5：公共环境、train/val/test 数据、DQN、评测入口、3D 文件。
- PR #7：表格 Q-learning。
- PR #6：固定顺序策略和检查脚本。
- PR #9：无辅助奖励 Q-learning 消融。
- PR #10：不确定性策略。

## 额外修改

| 文件 | 具体修改 |
|---|---|
| `main.py` | 合并五种策略到同一个入口；演示从 test 改为 val；增加 `tasks_completed` 和 `training_seconds`；调整七种策略对比图布局。 |
| `uncertainty_policy.py` | 时间判断由 `<` 改为 `<=`，修复刚好用完收尾时间时无法提交的问题。 |
| `vis_3d.py` | 3D 页面增加 DQN、Q-learning、无辅助奖励、固定顺序、不确定性五种策略；启动时训练三种学习策略；默认只用 val/train。 |
| `vis_3d.html` | 场景选择去掉 test，只保留 val/train。 |
| `README.md` | 修正 wxk/tsm 分工；更新运行时间和新增输出字段；补充 3D 使用说明。 |
| `output/summary.csv` | 用整合后的七种策略重新生成结果。 |
| `output/figure1.png` | 用七种策略重新生成对比图。 |

## 未改动

`ddl_env.py`、`dqn.py`、`q_learning.py`、`fixed_policy.py`、数据集、评分规则和训练参数均未改动。
