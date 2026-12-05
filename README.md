# 马上 DDL 实验没跑完怎么办？——有限时间与算力下的强化学习实验分配

- **项目名称**：Deadline Crunch 实验分配模拟与强化学习决策（`rl-agent-exp-deadline-crunch`）
- **组别**：强化学习期末项目组（提交前请填写组号：`Group XX`）
- **组员（编号 + 姓名/缩写）**：
  - `01` 谭鸿清1240026714（公共 Pipeline 起头）
  - `02` 邹智湘1230018344（数据集与模拟环境）
  - `03` 严楚涵 1230026880（基线组：表格 Q-learning）
  - `04` 王星柯 1230016171（基线组：不确定性启发式策略）
  - `05` 汤盛媚 1230003441（基线组：辅助奖励与固定顺序策略）
  - `06` 费越 1230009976（对照组：神经网络动作价值拟合）
  - `07` 孙天亦 1230017807（对照组：无中间辅助奖励消融）
  - `08` 殷雨婷 1240017048（整合汇总与演示报告）

## 1. 运行命令

本项目仅使用 `uv`（Python 3.12）管理环境，禁止 `pip install` 与 `python main.py`。在新环境中依次执行：

```bash
uv sync
uv run main.py
```

（组员若需新增依赖，请执行 `uv add 包名` 并同步提交 `pyproject.toml` 与 `uv.lock`；`.venv/` 不提交。）

## 2. 预期结果

- **运行耗时**：包含 DQN 和两次 Q-learning 训练，依机器而变；程序结束时会打印实测耗时。
- **`output/` 生成内容**：
  - `output/summary.csv`：测试集（12 个固定场景）评测指标汇总表，含七种策略的效果、平均完成任务数和各方法实际训练秒数；
  - `output/figure1.png`（`150 DPI`）：核心指标对比与平均模拟耗时图。
- **关键指标预期值（随机种子 `42`）**：
  - `Random`（随机基线）：按时有效交付率 `0.1667`，平均提交质量 `0.4792`，结论正确率 `0.4583`，平均耗时 `41.67 min`，平均算力 `3.42`。
  - `Starter Demo`（最小流程示例）：按时有效交付率 `0.2500`，平均提交质量 `0.6313`，结论正确率 `0.5417`，平均耗时 `83.75 min`，平均算力 `7.58`。

`tasks_completed` 统计五项核心任务的完成数：模型就绪、普通组与困难组各取得至少一个结果、整理结果、写报告。排错是可选动作，不计入完成数。`training_seconds` 是本机运行时测得的训练耗时；规则策略记为 0。

## 3. 代码怎么读、策略怎么接

看两个文件即可：`ddl_env.py` 是大家共用的环境和评分，`main.py` 负责跑测试集并出图。策略之间的差别只应来自“下一步做什么”，不要各自改预算、概率或评分。

一局的调用方式：

```python
from ddl_env import DDLEnv, load_scenarios

scenarios = load_scenarios("train")   # 另有 "val"(8 局)、"test"(12 局)
env = DDLEnv(scenarios[0], use_aux_reward=False)
obs = env.reset()
obs, reward, done, info = env.step(obs["valid_actions"][0])
```

`obs` 里有剩余时间、剩余算力、任务进度、已经看到的 A/B 结果，以及 `valid_actions`。隐藏真值 `truth` 不在 `obs` 里，只在本局结束后的 `info["final_result"]` 中出现。

动作必须来自 `valid_actions`。普通动作用字符串；提交可以写成 `{"name": "submit", "claims": {"normal": False, "hard": True}}`，不传 `claims` 时按已观测均值自动判断。

| 动作 | 时间 | 算力 | 何时合法 |
| --- | ---: | ---: | --- |
| `debug` | 10 | 1 | 还没排错。排错后训练失败率从 0.35 降到 0.05 |
| `train` | 25 | 3 | 模型还没就绪。失败也扣资源 |
| `run_normal` / `run_hard` | 15 / 20 | 2 | 已有模型。约 10% 概率白跑，不产生新结果 |
| `organize` / `write_report` | 10 / 15 | 0 | 还没做过。算力用完后这两项和提交仍可做 |
| `submit` | 0 | 0 | 结束前始终合法 |

终局质量 `quality = 0.60×结论正确率 + 0.15×模型 + 0.10×报告 + 0.05×整理 + 0.10×实验覆盖`。有效交付要同时满足：主动按时提交、模型/报告/整理都完成、两条赛道结论都正确。训练时可以把 `use_aux_reward=True`，每次新进展加 0.05；`main.py` 的正式评测固定关闭它。

把自己的策略加进 `main.py` 的 `policies`：

```python
def my_policy(obs):
    return obs["valid_actions"][0]   # 换成自己的选择逻辑

policies = {
    "Random": random_policy,
    "我的策略": my_policy,
}
```

## 4. 3D 可视化演示

可视化不参与 `uv run main.py` 的结果验收，需要时单独启动：

```bash
uv run vis_3d.py
```

- 浏览器会打开本地 3D 实验室（默认 `http://127.0.0.1:8765`），按 `Ctrl+C` 停止。
- 启动时会训练 DQN 和两版 Q-learning 一次；右上角可切换全部七种策略。交互演示只开放 train / val，test 留给批量最终评测。
- 可拖拽旋转、滚轮缩放；点击工位亲自操作，或用右上角 **AI 单步 / 自动播放** 看策略决策。
- 提交后揭晓隐藏真值，未跑完的实验以半透明柱显示。页面需联网加载 Three.js。

## 5. 单文件提交版

课程最终提交使用 [`final_project.py`](final_project.py)。它把环境、44 个内嵌场景（train/val/test）、Q-learning 主方法、评测和绘图合并在一个文件中，不依赖仓库中的其他 `.py` 文件，也不使用 RAG 或大模型 API。正式报告方法为“表格 Q-learning + 中间辅助奖励”；其他方法仅用于前期对照和设计参考。

### 运行方式

先安装官方 uv（Windows 可使用 `winget install --id astral-sh.uv -e`），然后在仓库目录执行：

```powershell
uv run final_project.py
```

首次运行时 uv 会根据文件顶部的脚本元数据自动准备 Python 环境并安装 `numpy`、`matplotlib`。也可以指定随机种子、训练轮数和输出目录：

```powershell
uv run final_project.py --seed 42 --episodes 500 --output output_final_project
```

程序会重新训练主方法，并在 `output_final_project/` 生成 `summary.csv`、`episodes_test.csv`、`q_table_aux.json`、`figure1.png`、`learning_curve.png` 等结果文件。`summary.csv` 汇报有效交付、质量、结论正确率、任务完成率、时间、算力和超时情况；图表用于检查训练曲线和最终评测。
