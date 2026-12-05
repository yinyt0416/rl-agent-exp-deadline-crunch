from copy import deepcopy

from ddl_env import DEFAULT_CONFIG, DDLEnv, load_scenarios
from fixed_policy import fixed_order_policy


def check_auxiliary_reward(scenario):
    """用相同动作比较奖励开关两侧的反馈和状态。"""
    # 两个环境共享同一场景和种子，因此同样的动作会遇到同样的成功或失败。
    test_budget = DEFAULT_CONFIG.copy()
    test_budget["total_time"] = 160  # 给同一条测试轨迹留出容纳失败重试的时间。
    test_budget["total_compute"] = 15
    env_on = DDLEnv(scenario, use_aux_reward=True, config=test_budget)
    env_off = DDLEnv(scenario, use_aux_reward=False, config=test_budget)

    # 每行是动作、预期事件、开启时是否应拿到辅助奖励。
    steps = [
        ("debug", "debug_done", True),
        ("debug", "illegal", False),
        ("train", "train_failed", False),
        ("train", "train_success", True),
        ("train", "illegal", False),
        ("run_normal", "experiment_failed", False),
        ("run_normal", "first_result_normal", True),
        ("run_normal", "result_added", False),
        ("run_hard", "first_result_hard", True),
        ("organize", "results_organized", True),
        ("organize", "illegal", False),
        ("write_report", "report_written", True),
        ("write_report", "illegal", False),
        ("submit", "submit", False),
    ]

    for action, event, earns_bonus in steps:
        obs_on, reward_on, done_on, info_on = env_on.step(action)
        obs_off, reward_off, done_off, info_off = env_off.step(action)
        # 相同观察包含任务进度、时间、算力和结果。相同终局信息包含质量与正确率。
        assert obs_on == obs_off and done_on == done_off and info_on == info_off, action
        assert info_on["event"] == event, (action, info_on)
        if done_on:
            assert "aux_reward" not in info_on
            assert reward_on == reward_off == info_on["final_result"]["quality"]
        elif event == "illegal":
            assert "aux_reward" not in info_on
            assert reward_on == reward_off == -DEFAULT_CONFIG["illegal_penalty"]
        else:
            expected = 0.05 if earns_bonus else 0.0
            assert info_on["aux_reward"] == reward_on == expected, event
            assert reward_off == 0.0, event

    # 用测试专用预算触发恰好归零。终局只发质量分，即使最后一步是新进展。
    short_budget = DEFAULT_CONFIG.copy()
    short_budget["total_time"] = DEFAULT_CONFIG["action_costs"]["debug"]["time"]
    timeout_results = []
    for enabled in (True, False):
        env = DDLEnv(scenario, use_aux_reward=enabled, config=short_budget)
        obs, reward, done, info = env.step("debug")
        assert obs["remaining_time"] == 0 and done and info["event"] == "timeout"
        assert obs["progress"]["debug_done"] and "aux_reward" not in info
        assert reward == info["final_result"]["quality"]
        timeout_results.append((obs, reward, done, info))
    assert timeout_results[0] == timeout_results[1]


def check_fixed_order_boundaries(scenario):
    """检查保留材料时间、赛道选择和恰好归零的边界。"""
    obs = DDLEnv(scenario).reset()
    obs["progress"]["model_ready"] = True
    obs["progress"]["debug_done"] = True
    obs["valid_actions"] = ["run_normal", "run_hard", "organize", "write_report", "submit"]

    # normal 花 15，材料还要 25。40 分钟时只能先做材料，41 分钟时能先实验。
    obs["remaining_time"] = 40
    assert fixed_order_policy(obs) == "organize"
    obs["remaining_time"] = 41
    assert fixed_order_policy(obs) == "run_normal"

    obs["progress"]["results_organized"] = True
    obs["progress"]["report_written"] = True
    obs["progress"]["tests_run"] = {"normal": 1, "hard": 1}
    obs["valid_actions"] = ["run_normal", "run_hard", "submit"]
    obs["remaining_time"] = 21
    assert fixed_order_policy(obs) == "run_normal"
    obs["progress"]["tests_run"]["normal"] = 2
    assert fixed_order_policy(obs) == "run_hard"
    obs["remaining_time"] = 20
    assert fixed_order_policy(obs) == "run_normal"  # hard 会耗尽时间，改选 normal
    obs["remaining_time"] = 15
    assert fixed_order_policy(obs)["name"] == "submit"


def run_fixed_order(scenario, show_trace=False):
    """运行一局并返回轨迹，用于检查固定策略能否复现。"""
    env = DDLEnv(scenario)
    obs = env.reset()
    trace = []
    for step in range(1, 122):
        action = fixed_order_policy(obs)
        name = action if isinstance(action, str) else action["name"]
        assert name in obs["valid_actions"], (scenario["scenario_id"], action)
        obs, reward, done, info = env.step(action)
        runs = obs["progress"]["tests_run"]
        row = (name, info["event"], reward, obs["remaining_time"],
               obs["remaining_compute"], runs["normal"], runs["hard"])
        trace.append(row)
        if show_trace:
            print(f"Step {step}: action={name:<12} event={info['event']:<20} "
                  f"reward={reward:.4f} time={obs['remaining_time']:>3} "
                  f"compute={obs['remaining_compute']:>2} normal={runs['normal']} hard={runs['hard']}")
        if done:
            assert info["event"] == "submit", (scenario["scenario_id"], info)
            return trace, info["final_result"]
    raise AssertionError("步数超出上限，策略可能没有结束。")


def main():
    """先检查辅助奖励和边界，再打印一局并验证整批场景。"""
    validation = load_scenarios("val")
    # 奖励检查要从所有任务未完成开始。复制后调整初始状态，保留原始数据。
    scenario = deepcopy(validation[0])
    # 这个种子让轨迹遇到一次训练失败和一次实验失败，便于检查这两种情况。
    scenario["seed"] = 212
    for key in scenario["initial_progress"]:
        scenario["initial_progress"][key] = False
    check_auxiliary_reward(scenario)
    check_fixed_order_boundaries(scenario)

    print(f"Fixed Order 单局轨迹：{validation[0]['scenario_id']}")
    _, final_result = run_fixed_order(validation[0], show_trace=True)
    print("终局结果：", final_result)
    for split in ("val", "test"):
        scenarios = load_scenarios(split)
        for item in scenarios:
            assert run_fixed_order(item) == run_fixed_order(item)
        print(f"{split}: {len(scenarios)} 局，全部主动提交，0 非法动作，0 超时，轨迹可复现。")
    print("辅助奖励开关、一次性奖励和截止时间检查通过。")


if __name__ == "__main__":
    main()
