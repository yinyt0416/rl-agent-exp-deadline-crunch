"""表格 Q-learning —— ych (编号 03)

主方案用一张字典 Q 表学习动作价值。无辅助奖励消融调用同一个
train_q_learning(use_aux_reward=False)，不另写一套更新。

状态先离散成少量档位，再作为字典键。动作只用 7 个字符串。
评测时 ε = 0，只在 valid_actions 里选 Q 最大的动作。
"""

import csv
import json
import random
import time
from pathlib import Path

from ddl_env import DEFAULT_CONFIG, DDLEnv, derive_claims, load_scenarios

# 与环境动作名一致。Q 表不区分提交时的 claims，claims 由已观测结果决定。
ACTIONS = [
    "debug", "train", "run_normal", "run_hard",
    "organize", "write_report", "submit",
]

# 课堂更新式里的步长和折扣。回合短、大奖在提交时才出现，γ 取 0.99 以便传回前面的状态。
ALPHA = 0.15
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.995
EPISODES = 500
EVAL_EVERY = 40
# |mean(A-B)| 不超过这个值时，证据记为“接近 0”，避免把噪声当成确定结论。
EVIDENCE_MARGIN = 0.02
SEED = 42

STATE_FIELDS = [
    "time_bin", "compute", "debug_done", "model_ready",
    "results_organized", "report_written",
    "tests_normal_bin", "tests_hard_bin",
    "sign_normal", "sign_hard",
]


def time_bin(remaining):
    """剩余分钟划成 5 档：耗尽、1–30、31–60、61–90、91–120。"""
    if remaining <= 0:
        return 0
    if remaining <= 30:
        return 1
    if remaining <= 60:
        return 2
    if remaining <= 90:
        return 3
    return 4


def count_bin(n):
    """实验次数压成 0 / 1 / 2 / 3+。覆盖分在 2 次后饱和，3+ 仍表示“还在补证据”。"""
    return 3 if n >= 3 else int(n)


def evidence_sign(items):
    """已看到的 A-B 均值：0 没数据，1 为正，-1 为负，2 接近 0。"""
    if not items:
        return 0
    diff = sum(x["a"] - x["b"] for x in items) / len(items)
    if diff > EVIDENCE_MARGIN:
        return 1
    if diff < -EVIDENCE_MARGIN:
        return -1
    return 2


def state_key(obs):
    """只使用 observe() 里的信息，不读隐藏真值。返回可做字典键的元组。"""
    progress = obs["progress"]
    return (
        time_bin(obs["remaining_time"]),
        int(obs["remaining_compute"]),
        int(progress["debug_done"]),
        int(progress["model_ready"]),
        int(progress["results_organized"]),
        int(progress["report_written"]),
        count_bin(progress["tests_run"]["normal"]),
        count_bin(progress["tests_run"]["hard"]),
        evidence_sign(obs["observed_results"]["normal"]),
        evidence_sign(obs["observed_results"]["hard"]),
    )


def to_env_action(action, obs):
    """Q 表里的 submit 是字符串；交给环境时附上由观测推导的结论。"""
    if action == "submit":
        return {"name": "submit", "claims": derive_claims(obs["observed_results"])}
    return action


class QTable:
    """Q(s, a) 存在字典里。没访问过的键视为 0。"""

    def __init__(self):
        self.values = {}

    def get(self, state, action):
        return self.values.get((state, action), 0.0)

    def update(self, state, action, target, alpha):
        old = self.get(state, action)
        self.values[(state, action)] = old + alpha * (target - old)

    def best_action(self, obs):
        legal = obs["valid_actions"]
        state = state_key(obs)
        return max(legal, key=lambda action: self.get(state, action))


def epsilon_greedy(table, obs, epsilon):
    """以 ε 的概率在合法动作里均匀探索，否则选当前 Q 最大的合法动作。"""
    legal = obs["valid_actions"]
    if random.random() < epsilon:
        return random.choice(legal)
    return table.best_action(obs)


def q_policy(obs, table):
    """评测用的贪心策略。签名与 random_policy 相同：obs -> action。"""
    return to_env_action(table.best_action(obs), obs)


def _mean(rows, key):
    return sum(row[key] for row in rows) / len(rows)


def evaluate_table(table, scenarios):
    """在给定场景上贪心跑完。辅助奖励关闭，指标与 main.evaluate_policy 一致。"""
    rows = []
    for scenario in scenarios:
        env = DDLEnv(scenario, use_aux_reward=False)
        obs = env.reset()
        info = {}
        while not obs["done"]:
            obs, _, _, info = env.step(q_policy(obs, table))
        result = info["final_result"]
        rows.append({
            "effective_delivery": int(result["effective_delivery"]),
            "quality": result["quality"],
            "claim_accuracy": result["claim_accuracy"],
            "time_used": DEFAULT_CONFIG["total_time"] - obs["remaining_time"],
            "compute_used": DEFAULT_CONFIG["total_compute"] - obs["remaining_compute"],
        })
    return {key: round(_mean(rows, key), 4) for key in rows[0]}


def _artifact_paths(use_aux_reward):
    tag = "aux" if use_aux_reward else "no_aux"
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    return {
        "config": out_dir / f"q_learning_{tag}_config.json",
        "table": out_dir / f"q_table_{tag}.json",
        "curve": out_dir / f"q_learning_{tag}_curve.csv",
    }


def save_artifacts(table, curve, config, paths):
    """训练配置、Q 表和曲线都写到 output/。"""
    paths["config"].write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    entries = [
        {"state": list(state), "action": action, "q": round(value, 6)}
        for (state, action), value in sorted(
            table.values.items(),
            key=lambda item: (item[0][0], item[0][1]),
        )
    ]
    paths["table"].write_text(
        json.dumps({"state_fields": STATE_FIELDS, "entries": entries}, ensure_ascii=False),
        encoding="utf-8",
    )
    fieldnames = [
        "episode", "epsilon", "mean_train_return", "mean_train_steps",
        "val_effective_delivery", "val_quality", "val_claim_accuracy",
        "val_time_used", "val_compute_used",
    ]
    with paths["curve"].open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(curve)


def train_q_learning(
    use_aux_reward=True,
    seed=SEED,
    episodes=EPISODES,
    eval_every=EVAL_EVERY,
):
    """在 train 的 24 局里更新 Q 表。use_aux_reward 只切换环境奖励，更新式不变。"""
    random.seed(seed)
    started = time.perf_counter()
    scenarios = load_scenarios("train")
    val_scenarios = load_scenarios("val")
    table = QTable()
    epsilon = EPS_START
    curve = []

    for episode in range(episodes):
        order = list(scenarios)
        random.shuffle(order)
        returns = []
        lengths = []
        for scenario in order:
            env = DDLEnv(scenario, use_aux_reward=use_aux_reward)
            obs = env.reset()
            total = 0.0
            while not obs["done"]:
                state = state_key(obs)
                action = epsilon_greedy(table, obs, epsilon)
                obs_next, reward, done, _ = env.step(to_env_action(action, obs))
                total += reward
                if done:
                    target = reward
                else:
                    next_state = state_key(obs_next)
                    max_next = max(
                        table.get(next_state, next_action)
                        for next_action in obs_next["valid_actions"]
                    )
                    target = reward + GAMMA * max_next
                table.update(state, action, target, ALPHA)
                obs = obs_next
            returns.append(total)
            lengths.append(env.steps)

        epsilon = max(EPS_END, epsilon * EPS_DECAY)
        row = {
            "episode": episode,
            "epsilon": round(epsilon, 6),
            "mean_train_return": round(sum(returns) / len(returns), 6),
            "mean_train_steps": round(sum(lengths) / len(lengths), 4),
            "val_effective_delivery": "",
            "val_quality": "",
            "val_claim_accuracy": "",
            "val_time_used": "",
            "val_compute_used": "",
        }
        if episode % eval_every == 0 or episode == episodes - 1:
            metrics = evaluate_table(table, val_scenarios)
            row["val_effective_delivery"] = metrics["effective_delivery"]
            row["val_quality"] = metrics["quality"]
            row["val_claim_accuracy"] = metrics["claim_accuracy"]
            row["val_time_used"] = metrics["time_used"]
            row["val_compute_used"] = metrics["compute_used"]
            print(
                f"[Q-learning aux={use_aux_reward}] episode {episode}/{episodes} "
                f"epsilon={epsilon:.3f} train_return={row['mean_train_return']:.3f} "
                f"val_quality={metrics['quality']:.3f} "
                f"val_delivery={metrics['effective_delivery']:.3f} "
                f"val_time={metrics['time_used']:.1f}"
            )
        curve.append(row)

    elapsed = time.perf_counter() - started
    paths = _artifact_paths(use_aux_reward)
    config = {
        "algorithm": "tabular_q_learning",
        "member": "ych",
        "use_aux_reward": use_aux_reward,
        "alpha": ALPHA,
        "gamma": GAMMA,
        "epsilon": {"start": EPS_START, "end": EPS_END, "decay": EPS_DECAY},
        "episodes": episodes,
        "seed": seed,
        "evidence_margin": EVIDENCE_MARGIN,
        "state_fields": STATE_FIELDS,
        "actions": ACTIONS,
        "train_scenarios": len(scenarios),
        "q_table_entries": len(table.values),
        "train_seconds": round(elapsed, 3),
        "terminal_target": "y = r",
        "nonterminal_target": "y = r + gamma * max_a' Q(s', a')",
        "artifacts": {name: path.as_posix() for name, path in paths.items()},
    }
    save_artifacts(table, curve, config, paths)
    print(
        f"[Q-learning] 训练完成 {elapsed:.2f}s，Q 表 {len(table.values)} 条，"
        f"已写入 {paths['table'].as_posix()}"
    )
    return table


if __name__ == "__main__":
    train_q_learning(use_aux_reward=True)
