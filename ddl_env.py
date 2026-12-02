"""公共模拟环境：赶 DDL 时怎么分配实验。

五种策略都调用这个文件，规则以这里为准，请不要在自己的策略里另写一套。
智能体只能看到 observe() 返回的内容，看不到 scenario["truth"]。
"""

import json
from pathlib import Path
import random

TRACKS = ("normal", "hard")  # 两条实验赛道，各自有隐藏真值

# 全组共用的数值。要改预算、成本或概率，只改这里。
DEFAULT_CONFIG = {
    "total_time": 120,
    "total_compute": 10,
    "action_costs": {
        "debug": {"time": 10, "compute": 1},
        "train": {"time": 25, "compute": 3},
        "run_normal": {"time": 15, "compute": 2},
        "run_hard": {"time": 20, "compute": 2},
        "organize": {"time": 10, "compute": 0},
        "write_report": {"time": 15, "compute": 0},
        "submit": {"time": 0, "compute": 0},
    },
    "train_fail_no_debug": 0.35,
    "train_fail_with_debug": 0.05,
    "exp_fail_prob": 0.10,
    "coverage_target": 2,
    "aux_reward": 0.05,
    "illegal_penalty": 0.10,
    "weights": {"truth": 0.60, "model": 0.15, "report": 0.10, "organize": 0.05, "coverage": 0.10},
}

# 这些事件才算“有进展”，训练时可以给一次辅助奖励；重复做同一件事不会再给。
PROGRESS_EVENTS = {
    "debug_done", "train_success", "first_result_normal",
    "first_result_hard", "results_organized", "report_written",
}


def load_scenarios(split="test"):
    """读取 data/{split}.jsonl。split 取 train(24) / val(8) / test(12)。"""
    path = Path("data") / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def derive_claims(observed):
    """根据已经看到的结果下结论：mean(A-B) > 0 才说 A 更好。一组都没看过则判 False。"""
    claims = {}
    for track in TRACKS:
        items = observed.get(track, [])
        if not items:
            claims[track] = False
        else:
            diff = sum(x["a"] - x["b"] for x in items) / len(items)
            claims[track] = diff > 0
    return claims


def score_episode(progress, claims, truth, submitted=True, on_time=True, config=None):
    """终局评分。quality 是加权分；有效交付还要求交齐材料且两条赛道都判对。"""
    cfg = config or DEFAULT_CONFIG
    correct = sum(1 for t in TRACKS if claims[t] == truth[t]) / len(TRACKS)
    coverage = sum(
        min(progress["tests_run"][t], cfg["coverage_target"]) / cfg["coverage_target"]
        for t in TRACKS
    ) / len(TRACKS)

    w = cfg["weights"]
    quality = (
        w["truth"] * correct
        + w["model"] * float(progress["model_ready"])
        + w["report"] * float(progress["report_written"])
        + w["organize"] * float(progress["results_organized"])
        + w["coverage"] * coverage
    )
    artifacts_ok = progress["model_ready"] and progress["report_written"] and progress["results_organized"]
    effective = bool(submitted and on_time and artifacts_ok and correct == 1.0)
    return {
        "quality": round(quality, 4),
        "effective_delivery": effective,
        "claim_accuracy": round(correct, 4),
        "claims": dict(claims),
        "truth": dict(truth),
    }


class DDLEnv:
    """一局 DDL。用法：reset() 开局，valid_actions() 看能做什么，step(action) 执行一步。"""

    def __init__(self, scenario, use_aux_reward=False, config=None):
        # use_aux_reward 只在训练时打开。正式评测必须是 False，否则分数不可比。
        self.scenario = scenario
        self.use_aux_reward = use_aux_reward
        self.cfg = config or DEFAULT_CONFIG
        self.reset()

    def reset(self):
        init = self.scenario["initial_progress"]
        self.time_left = self.cfg["total_time"]
        self.compute_left = self.cfg["total_compute"]
        self.progress = {
            "debug_done": bool(init["debug_done"]),
            "model_ready": bool(init["model_ready"]),
            "results_organized": bool(init["results_organized"]),
            "report_written": bool(init["report_written"]),
            "tests_run": {"normal": 0, "hard": 0},
        }
        self.observed = {"normal": [], "hard": []}
        self.done = False
        self.steps = 0
        # 随机事件（训练失败、实验失败）用场景种子，同一局每次 reset 结果相同。
        self.rng = random.Random(self.scenario["seed"] + 7777)
        return self.observe()

    def _affordable(self, name):
        cost = self.cfg["action_costs"][name]
        return self.time_left >= cost["time"] and self.compute_left >= cost["compute"]

    def valid_actions(self):
        """当前合法动作。实验要先有模型；时间或算力不够的动作不会出现。submit 结束前始终合法。"""
        if self.done:
            return []
        actions = []
        if not self.progress["debug_done"] and self._affordable("debug"):
            actions.append("debug")
        if not self.progress["model_ready"] and self._affordable("train"):
            actions.append("train")
        for t in TRACKS:
            n_seen = self.progress["tests_run"][t]
            if self.progress["model_ready"] and n_seen < len(self.scenario["results"][t]) and self._affordable(f"run_{t}"):
                actions.append(f"run_{t}")
        if not self.progress["results_organized"] and self._affordable("organize"):
            actions.append("organize")
        if not self.progress["report_written"] and self._affordable("write_report"):
            actions.append("write_report")
        actions.append("submit")
        return actions

    def observe(self):
        """智能体能看到的状态。这里故意不包含 truth 和还没跑到的实验结果。"""
        return {
            "remaining_time": self.time_left,
            "remaining_compute": self.compute_left,
            "progress": {**self.progress, "tests_run": dict(self.progress["tests_run"])},
            "observed_results": {t: list(self.observed[t]) for t in TRACKS},
            "valid_actions": self.valid_actions(),
            "done": self.done,
        }

    def step(self, action):
        """执行一步。action 是字符串，或 {"name": "submit", "claims": {"normal": bool, "hard": bool}}。

        返回 (obs, reward, done, info)。非法动作只扣分，不改状态。
        算力用完后仍可做 organize / write_report / submit；只有时间耗尽才算超时未交。
        """
        name = action if isinstance(action, str) else action.get("name")
        if name not in self.valid_actions():
            return self.observe(), -self.cfg["illegal_penalty"], False, {"event": "illegal"}

        cost = self.cfg["action_costs"][name]
        self.time_left -= cost["time"]
        self.compute_left -= cost["compute"]
        self.steps += 1
        event = name

        if name == "debug":
            self.progress["debug_done"] = True
            event = "debug_done"
        elif name == "train":
            # 先 debug 再训练，失败率从 0.35 降到 0.05。失败也已经扣过时间和算力。
            p_fail = self.cfg["train_fail_with_debug"] if self.progress["debug_done"] else self.cfg["train_fail_no_debug"]
            if self.rng.random() < p_fail:
                event = "train_failed"
            else:
                self.progress["model_ready"] = True
                event = "train_success"
        elif name in ("run_normal", "run_hard"):
            t = name[4:]  # "run_normal" -> "normal"
            if self.rng.random() < self.cfg["exp_fail_prob"]:
                event = "experiment_failed"  # 白扣资源，不揭示新结果
            else:
                idx = self.progress["tests_run"][t]
                self.observed[t].append(dict(self.scenario["results"][t][idx]))
                self.progress["tests_run"][t] += 1
                event = f"first_result_{t}" if idx == 0 else "result_added"
        elif name == "organize":
            self.progress["results_organized"] = True
            event = "results_organized"
        elif name == "write_report":
            self.progress["report_written"] = True
            event = "report_written"
        elif name == "submit":
            # 没传 claims 时，用已观察到的均值自动下结论。
            claims = action.get("claims") if isinstance(action, dict) else None
            claims = claims or derive_claims(self.observed)
            self.done = True
            res = score_episode(self.progress, claims, self.scenario["truth"], True, True, self.cfg)
            return self.observe(), res["quality"], True, {"event": "submit", "final_result": res}

        # 截止时间到了还没提交：强制结束，不算有效交付。
        if self.time_left <= 0:
            self.done = True
            res = score_episode(self.progress, derive_claims(self.observed), self.scenario["truth"], False, False, self.cfg)
            return self.observe(), res["quality"], True, {"event": "timeout", "final_result": res}

        aux = self.cfg["aux_reward"] if event in PROGRESS_EVENTS else 0.0
        reward = aux if self.use_aux_reward else 0.0
        return self.observe(), reward, False, {"event": event, "aux_reward": aux}
