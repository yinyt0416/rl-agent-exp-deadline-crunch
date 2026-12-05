from math import sqrt
from ddl_env import DEFAULT_CONFIG, derive_claims

ACTION_COSTS = DEFAULT_CONFIG["action_costs"]
MAX_RUNS = 2

VARIANCE_WEIGHT = 1.5
AMBIGUITY_WEIGHT = 0.8
SAMPLE_WEIGHT = 1.0

# 实验次数相同时的固定优先级：normal 优先于 hard。
TRACK_PRIORITY = {
    "normal": 1,
    "hard": 0,
}

def uncertainty_score(results):
    n = len(results)

    # 尚无实验结果时，保持较高的不确定性。
    if n == 0:
        return 1.0

    # 只使用已经观察到的实验结果。
    diffs = [item["a"] - item["b"] for item in results]
    mean = sum(diffs) / n

    # 平均差值越接近 0，结论越模糊。
    ambiguity = AMBIGUITY_WEIGHT / (1.0 + abs(mean))

    # 只有一次实验时，无法估计样本方差。
    if n == 1:
        return 0.7 + ambiguity

    # 使用样本方差计算标准误差。
    variance = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    standard_error = sqrt(variance) / sqrt(n)

    # 实验波动越大、有效实验次数越少，不确定性越高。
    return (
        VARIANCE_WEIGHT * standard_error
        + ambiguity
        + SAMPLE_WEIGHT / sqrt(n + 1)
    )


def uncertainty_policy(obs):
    """根据当前可观察状态选择不确定性最高的合法实验任务。"""

    legal = obs["valid_actions"]
    progress = obs["progress"]

    remaining_time = obs["remaining_time"]
    remaining_compute = obs["remaining_compute"]

    runs = progress["tests_run"]
    observed = obs["observed_results"]

    # 第一阶段：优先排错，再训练模型。
    if not progress["debug_done"] and "debug" in legal:
        return "debug"

    if not progress["model_ready"] and "train" in legal:
        return "train"

    # 为结果整理和报告撰写预留时间。
    reserve_time = 0

    if not progress["results_organized"]:
        reserve_time += ACTION_COSTS["organize"]["time"]

    if not progress["report_written"]:
        reserve_time += ACTION_COSTS["write_report"]["time"]

    candidates = []

    # 第二阶段：选择合法且预算允许的实验任务。
    for track in ("normal", "hard"):
        action = f"run_{track}"

        # 检查动作合法性和实验次数上限。
        if action not in legal:
            continue

        if runs[track] >= MAX_RUNS:
            continue

        action_time = ACTION_COSTS[action]["time"]
        action_compute = ACTION_COSTS[action]["compute"]

        # 实验后必须仍有足够时间完成交付。
        if remaining_time <= action_time + reserve_time:
            continue

        # 检查剩余算力。
        if remaining_compute < action_compute:
            continue

        # 优先保证两条赛道都至少有一次成功实验。
        if runs["normal"] == 0 or runs["hard"] == 0:
            score = 100.0 if runs[track] == 0 else 0.0
        else:
            # 两条赛道均完成首次覆盖后，比较实际不确定性。
            score = uncertainty_score(observed[track])

        candidates.append(
            (
                score,
                -runs[track],
                TRACK_PRIORITY[track],
                action,
            )
        )

    # 按照以下顺序确定实验任务：
    # 1. 不确定性分数更高；
    # 2. 成功实验次数更少；
    # 3. 分数和次数都相同时，normal 优先。
    if candidates:
        return max(candidates)[3]

    # 第三阶段：没有可继续执行的实验时，完成结果整理。
    if "organize" in legal:
        return "organize"

    if "write_report" in legal:
        return "write_report"

    # 最终提交：必须完成整理、报告，并且环境允许提交。
    if (
        progress["results_organized"]
        and progress["report_written"]
        and "submit" in legal
    ):
        return {
            "name": "submit",
            "claims": derive_claims(observed),
        }

    # 如果环境没有提供合法的后续动作，明确暴露状态异常。
    raise RuntimeError(
        "No valid action available for uncertainty_policy. "
        "Please check the environment state and remaining budget."
    )
