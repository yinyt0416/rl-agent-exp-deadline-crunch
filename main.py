"""公共评测入口。运行：uv run main.py

策略写成函数 policy(obs) -> action，再放进 main() 里的 policies 字典。
正式比较时不要打开辅助奖励，evaluate_policy 里已经固定关掉。
"""

from pathlib import Path
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ddl_env import DEFAULT_CONFIG, DDLEnv, derive_claims, load_scenarios
from dqn import train_dqn, dqn_policy
from q_learning import train_q_learning, q_policy
from fixed_policy import fixed_order_policy
from uncertainty_policy import uncertainty_policy

SEED = 42  # 全组固定种子，换种子会导致 README 里的数字对不上


def random_policy(obs):
    """随机基线：只从 obs["valid_actions"] 里抽，不看隐藏真值。"""
    action = str(np.random.choice(obs["valid_actions"]))
    if action == "submit":
        return {"name": "submit", "claims": derive_claims(obs["observed_results"])}
    return action


def demo_policy(obs):
    """示例策略：先有模型，每条赛道只测 1 次，然后整理、写报告、提交。

    这个策略容易被单次噪声带偏，用来说明“少跑几次就下结论”的风险。
    """
    legal = obs["valid_actions"]
    p = obs["progress"]
    if not p["model_ready"] and "train" in legal:
        return "train"
    if p["tests_run"]["normal"] < 1 and "run_normal" in legal:
        return "run_normal"
    if p["tests_run"]["hard"] < 1 and "run_hard" in legal:
        return "run_hard"
    if not p["results_organized"] and "organize" in legal:
        return "organize"
    if not p["report_written"] and "write_report" in legal:
        return "write_report"
    return {"name": "submit", "claims": derive_claims(obs["observed_results"])}


def run_demo_episode(scenario):
    """把一局的每一步打印出来，方便核对环境和策略是否接上。"""
    env = DDLEnv(scenario, use_aux_reward=False)
    obs = env.reset()
    print(f"--- 单局演示 ({scenario['scenario_id']}) ---")
    while not obs["done"]:
        action = demo_policy(obs)
        obs, reward, done, info = env.step(action)
        act_name = action if isinstance(action, str) else action["name"]
        print(f"step={env.steps} | action={act_name:<12} | event={info['event']:<18} "
              f"| time_left={obs['remaining_time']:>3}m | compute_left={obs['remaining_compute']:>2}")
    print("终局评分:", info["final_result"], "\n")


def evaluate_policy(policy, scenarios):
    """在同一批场景上评测。返回各项平均值，供 main() 汇总成表。"""
    rows = []
    for s in scenarios:
        env = DDLEnv(s, use_aux_reward=False)
        obs = env.reset()
        info = {}
        while not obs["done"]:
            obs, _, _, info = env.step(policy(obs))
        res = info["final_result"]
        progress = obs["progress"]
        tasks_completed = sum((
            progress["model_ready"],
            progress["tests_run"]["normal"] > 0,
            progress["tests_run"]["hard"] > 0,
            progress["results_organized"],
            progress["report_written"],
        ))
        rows.append({
            "effective_delivery": int(res["effective_delivery"]),
            "quality": res["quality"],
            "claim_accuracy": res["claim_accuracy"],
            "tasks_completed": tasks_completed,
            "time_used": DEFAULT_CONFIG["total_time"] - obs["remaining_time"],
            "compute_used": DEFAULT_CONFIG["total_compute"] - obs["remaining_compute"],
        })
    df = pd.DataFrame(rows)
    return df.mean().round(4).to_dict()


def save_results(summary_df):
    """结果只写到 output/，使用相对路径。"""
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    summary_df.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    metrics = ["effective_delivery", "quality", "claim_accuracy"]
    x = np.arange(len(metrics))
    width = 0.8 / len(summary_df)

    for i, (_, row) in enumerate(summary_df.iterrows()):
        vals = [row[m] for m in metrics]
        axes[0].bar(x + (i - (len(summary_df) - 1) / 2) * width, vals, width=width, label=row["policy"])
    axes[0].set_xticks(x, ["Effective\nDelivery", "Submission\nQuality", "Claim\nAccuracy"])
    axes[0].set(ylim=(0, 1.05), ylabel="Score / Rate", title="Test Metrics (12 Scenarios)")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(summary_df["policy"], summary_df["time_used"], width=0.45, color="#4C78A8")
    axes[1].axhline(DEFAULT_CONFIG["total_time"], color="#D62728", linestyle="--", label="Deadline (120m)")
    axes[1].set(ylim=(0, 135), ylabel="Minutes", title="Avg Simulated Time Used")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].tick_params(axis="x", labelrotation=35, labelsize=8)
    for label in axes[1].get_xticklabels():
        label.set_horizontalalignment("right")

    fig.tight_layout()
    fig.savefig(out_dir / "figure1.png", dpi=150)
    plt.close(fig)


def main():
    t0 = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)

    test_scenarios = load_scenarios("test")
    run_demo_episode(load_scenarios("val")[0])

    # 组员在这里登记策略。函数签名与 random_policy 相同：传入 obs，返回动作。
    training_seconds = {}
    train_start = time.perf_counter()
    dqn_net = train_dqn()
    training_seconds["DQN (fy)"] = time.perf_counter() - train_start
    # 主方案打开辅助奖励。消融实验复用 train_q_learning(use_aux_reward=False)。
    train_start = time.perf_counter()
    q_table = train_q_learning(use_aux_reward=True)
    training_seconds["Q-learning (ych)"] = time.perf_counter() - train_start
    train_start = time.perf_counter()
    q_table_noaux = train_q_learning(use_aux_reward=False)  # sty(07) 消融：无中间辅助奖励
    training_seconds["Q-learning no-aux (sty)"] = time.perf_counter() - train_start
    policies = {
        "Random": random_policy,
        "Starter Demo": demo_policy,
        "DQN (fy)": lambda obs: dqn_policy(obs, dqn_net),
        "Q-learning (ych)": lambda obs: q_policy(obs, q_table),
        "Fixed Order (tsm)": fixed_order_policy,
        "Q-learning no-aux (sty)": lambda obs: q_policy(obs, q_table_noaux),
        "Uncertainty (wxk)": uncertainty_policy,
    }

    rows = []
    for name, fn in policies.items():
        random.seed(SEED)  # 每个策略都从同一个种子开始，随机基线才可复现
        np.random.seed(SEED)
        rows.append({
            "policy": name,
            **evaluate_policy(fn, test_scenarios),
            "training_seconds": round(training_seconds.get(name, 0.0), 4),
        })

    summary_df = pd.DataFrame(rows)
    save_results(summary_df)
    print("=== 测试集批量评测汇总 ===")
    print(summary_df.to_string(index=False))
    print(f"\n运行完成 ({time.perf_counter() - t0:.2f}s)，结果已保存至 output/summary.csv 和 output/figure1.png")


if __name__ == "__main__":
    main()
