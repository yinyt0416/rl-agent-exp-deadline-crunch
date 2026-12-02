# 接口说明

五种策略共用同一个环境 `ddl_env.py` 和同一个评测入口 `main.py`。策略之间只能在「下一步做什么、何时提交」上不同，预算、概率、评分和场景数据都不能自己改。

## 1. 策略要提供什么

一个策略就是一个函数，输入当前观察 `obs`，返回一个动作：

```python
def my_policy(obs):
    return obs["valid_actions"][0]
```

需要训练的策略（Q-learning、DQN 等）参照 `dqn.py`：训练函数返回模型，评测时再包成 `policy(obs)`。

```python
net = train_dqn()                              # 只在 train 场景上训练
policies["DQN (fy)"] = lambda obs: dqn_policy(obs, net)
```

## 2. 一局怎么跑

```python
from ddl_env import DDLEnv, load_scenarios

scenarios = load_scenarios("train")            # 另有 "val"(8 局)、"test"(12 局)
env = DDLEnv(scenarios[0], use_aux_reward=False)
obs = env.reset()
while not obs["done"]:
    obs, reward, done, info = env.step(my_policy(obs))
print(info["final_result"])
```

`step(action)` 返回 `(obs, reward, done, info)`。`info["event"]` 记录这一步发生了什么，例如 `train_failed`、`experiment_failed`、`illegal`。结束时 `info["final_result"]` 里有质量、有效交付、结论正确率，以及隐藏真值 `truth`。

## 3. 观察 `obs`

| 字段 | 含义 |
| --- | --- |
| `remaining_time` | 剩余分钟，初始 120 |
| `remaining_compute` | 剩余算力，初始 10 |
| `progress.debug_done` / `model_ready` / `results_organized` / `report_written` | 四个布尔进度 |
| `progress.tests_run` | `{"normal": n, "hard": n}`，每条赛道已成功拿到的结果数 |
| `observed_results` | `{"normal": [{"a":…,"b":…}, …], "hard": […]}`，已经看到的 A、B 成对结果 |
| `valid_actions` | 当前合法动作列表 |
| `done` | 是否已结束 |

智能体看不到隐藏真值 `truth`，也看不到还没跑出来的结果。

## 4. 动作

动作必须来自 `obs["valid_actions"]`。选了不合法的动作，状态不变，奖励 -0.10。

| 动作 | 时间 | 算力 | 何时合法 |
| --- | ---: | ---: | --- |
| `debug` | 10 | 1 | 还没排错。排错后训练失败率从 0.35 降到 0.05 |
| `train` | 25 | 3 | 模型还没就绪。失败也扣资源 |
| `run_normal` | 15 | 2 | 已有模型。约 10% 概率白跑，不产生新结果 |
| `run_hard` | 20 | 2 | 同上 |
| `organize` | 10 | 0 | 还没整理 |
| `write_report` | 15 | 0 | 还没写 |
| `submit` | 0 | 0 | 结束前始终合法 |

提交有两种写法：

```python
"submit"                                                      # 按已看到的结果自动判断
{"name": "submit", "claims": {"normal": False, "hard": True}} # 自己指定结论
```

公共的判断规则是 `derive_claims(obs["observed_results"])`：已观测 A 减 B 的均值大于 0 就判 A 更好，一条赛道一次都没跑过判 `False`。

时间降到 0 还没提交，本局被强制结束，不算有效交付。

## 5. 奖励与评分

- 训练可以打开辅助奖励：`DDLEnv(s, use_aux_reward=True)`。每次新进展（排错完成、训练成功、两条赛道各第一次出结果、整理完成、报告写完）给一次 +0.05，重复做同一件事不再给。
- 提交时给终局质量分：`0.60×结论正确率 + 0.15×模型 + 0.10×报告 + 0.05×整理 + 0.10×实验覆盖`。
- 有效交付要求主动按时提交，模型、报告、整理都完成，两条赛道结论都判对。
- 正式评测一律关闭辅助奖励。`main.py` 的 `evaluate_policy` 已固定为 `use_aux_reward=False`，不要改。

## 6. 公平比较的约定

1. 不修改 `ddl_env.py`、`data/` 和 `DEFAULT_CONFIG`。要改规则，请告诉负责人统一改，五个策略一起用新版本。
2. 训练只用 `load_scenarios("train")`，调参用 `val`，`test` 只在 `main.py` 里最终评测。
3. 全组固定种子 `SEED = 42`。`main.py` 会让每个策略从同一个种子开始，结果才能复现。
4. 策略只能用 `obs` 里的信息，不能读 `scenario["truth"]`。
5. 对比时同时报告有效交付率、质量、结论正确率、平均耗时和平均算力，不要只看一个综合分。

## 7. 提交方式

- 从 `feat/thq-pipeline-uv` 拉自己的分支，例如 `feat/<缩写>-<内容>`，不要从 `main` 或空仓库另起。
- 只新增自己的文件（如 `dqn.py`、`fixed_policy.py`），文件放在仓库根目录，不要再套一层目录，也不要复制一份 `ddl_env.py`。
- 在 `main.py` 的 `policies` 字典里登记，名字写成「方法 (缩写)」，例如 `"DQN (fy)"`。多人都改这一处，合并时两边的登记都要保留。
- 用 `uv run main.py` 跑通，确认 `output/summary.csv` 里有自己的一行。依赖用 `uv add 包名`，同步提交 `pyproject.toml` 和 `uv.lock`。
- 不要提交 `.venv/`、`__pycache__/` 和个人笔记。
- PR 的目标分支选 `feat/thq-pipeline-uv`，不要选 `main`。PR 描述写清楚做了什么、运行命令、参数和 `test` 12 局的结果表，可参考 [PR #3](https://github.com/yinyt0416/rl-agent-exp-deadline-crunch/pull/3)。
