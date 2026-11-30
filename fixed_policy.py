from ddl_env import DEFAULT_CONFIG, derive_claims


# 复用环境的时间成本，策略和环境才能按同一份预算计算。
ACTION_COSTS = DEFAULT_CONFIG["action_costs"]


def has_time(remaining_time, action, reserved_time=0):
    """判断执行动作并预留必要时间后，是否还能按时提交。"""
    action_time = ACTION_COSTS[action]["time"]
    # 环境在剩余时间为 0 时立即结束，所以必须严格大于。
    return remaining_time > action_time + reserved_time


def fixed_order_policy(obs):
    """按预设规则选出下一步合法动作，或提交观察到的结论。"""
    # obs 是智能体能看到的状态。合法动作已经过前置条件和预算检查。
    legal = obs["valid_actions"]
    progress = obs["progress"]
    remaining_time = obs["remaining_time"]
    normal_runs = progress["tests_run"]["normal"]
    hard_runs = progress["tests_run"]["hard"]

    # 先排错能降低训练失败率。训练失败后，模型仍未就绪，可以按原规则重试。
    if not progress["debug_done"] and "debug" in legal and has_time(remaining_time, "debug"):
        return "debug"
    if not progress["model_ready"] and "train" in legal and has_time(remaining_time, "train"):
        return "train"

    # 实验之前预留未完成的整理和写报告时间，避免跑完实验却交不出材料。
    reserved_time = 0
    if not progress["results_organized"]:
        reserved_time += ACTION_COSTS["organize"]["time"]
    if not progress["report_written"]:
        reserved_time += ACTION_COSTS["write_report"]["time"]

    can_run_normal = "run_normal" in legal and has_time(remaining_time, "run_normal", reserved_time)
    can_run_hard = "run_hard" in legal and has_time(remaining_time, "run_hard", reserved_time)

    # 先给两条赛道各拿一个成功结果。失败不增加计数，下次仍按同一顺序判断。
    if normal_runs == 0 and can_run_normal:
        return "run_normal"
    if hard_runs == 0 and can_run_hard:
        return "run_hard"

    # 两条赛道有基本结果，或剩余预算跑不了缺少的实验时，先完成可交付的材料。
    if "organize" in legal and has_time(remaining_time, "organize"):
        return "organize"
    if progress["results_organized"] and "write_report" in legal and has_time(remaining_time, "write_report"):
        return "write_report"

    # 基本交付齐全后才补跑。优先补成功次数较少的一边，平手选 normal。
    basic_delivery_ready = (
        progress["model_ready"]
        and normal_runs > 0
        and hard_runs > 0
        and progress["results_organized"]
        and progress["report_written"]
    )
    if basic_delivery_ready:
        if can_run_normal and (normal_runs <= hard_runs or not can_run_hard):
            return "run_normal"
        if can_run_hard:
            return "run_hard"

    # 用公共规则从已观察结果推断结论。提交时环境才揭晓真值。
    claims = derive_claims(obs["observed_results"])
    return {"name": "submit", "claims": claims}
