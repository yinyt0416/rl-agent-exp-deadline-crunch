from math import sqrt
from ddl_env import DEFAULT_CONFIG, derive_claims

ACTION_COSTS = DEFAULT_CONFIG["action_costs"]
MAX_RUNS =2

def uncertainty_score(results):
    """根据实验次数、结果波动和结论模糊程度计算不确定性。"""
    n = len(results)

    if n==0:
        return 1.0

    diffs = [item["a"] - item["b"] for item in results]
    mean = sum(diffs) / n
    ambiguity=0.8/(1.0+abs(mean))

    if n==1:
        return 0.7 + ambiguity
    variance = sum((x-mean)**2 for x in diffs)/(n-1)
    standard_error = sqrt(variance)/sqrt(n)

    return 1.5*standard_error+ambiguity+1.0/sqrt(n+1)


def uncertainty_policy(obs):
    """优先完成实验覆盖，再按不确定性分配剩余实验预算。"""
    legal = obs["valid_actions"]
    progress = obs["progress"]
    remaining_time = obs["remaining_time"]
    remaining_compute = obs["remaining_compute"]

    # 第一阶段：先排错，再训练模型。
    if not progress["debug_done"] and "debug" in legal:
        return "debug"
    if not progress["model_ready"] and "train" in legal:
        return "train"

    runs = progress["tests_run"]
    observed = obs["observed_results"]
    reserve_time = 0

    if not progress["results_organized"]:
        reserve_time += ACTION_COSTS["organize"]["time"]
    if not progress["report_written"]:
        reserve_time += ACTION_COSTS["write_report"]["time"]

    candidates = []

    for track in ("normal", "hard"):
        action = f"run_{track}"

        if action not in legal or runs[track] >= MAX_RUNS:
            continue

        action_time = ACTION_COSTS[action]["time"]
        action_compute = ACTION_COSTS[action]["compute"]

        # 实验后交付所需的时间和算力
        if remaining_time < action_time + reserve_time:
            continue
        if remaining_compute < action_compute:
            continue

        # 第二阶段：优先完成两条赛道的首次实验覆盖
        if runs["normal"] == 0 or runs["hard"] == 0:
            score = 100.0 if runs[track] == 0 else 0.0
        else:
            # 两条赛道都有结果后，比较不确定性
            score = uncertainty_score(observed[track])

        candidates.append((score, -runs[track], track, action))

    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][3]

    if "organize" in legal:
        return "organize"
    if "write_report" in legal:
        return "write_report"
    return {
        "name": "submit",
        "claims": derive_claims(observed),
    }
