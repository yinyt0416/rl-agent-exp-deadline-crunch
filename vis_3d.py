"""3D 交互可视化本地服务（运行命令：uv run vis_3d.py）

独立调用 ddl_env.py 与 main.py 中的策略，不修改核心评测代码与依赖。
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import socket
import webbrowser

import numpy as np

from ddl_env import DEFAULT_CONFIG, DDLEnv, derive_claims, load_scenarios
from main import SEED, demo_policy, random_policy
from dqn import dqn_policy, train_dqn
from q_learning import q_policy, train_q_learning
from fixed_policy import fixed_order_policy
from uncertainty_policy import uncertainty_policy

POLICIES = {
    "Starter Demo": demo_policy,
    "Random": random_policy,
    "Fixed Order (tsm)": fixed_order_policy,
    "Uncertainty (wxk)": uncertainty_policy,
}


def load_trained_policies():
    """启动服务时训练一次，后续交互复用同一批模型。"""
    dqn_net = train_dqn()
    q_table = train_q_learning(use_aux_reward=True)
    q_table_noaux = train_q_learning(use_aux_reward=False)
    POLICIES.update({
        "DQN (fy)": lambda obs: dqn_policy(obs, dqn_net),
        "Q-learning (ych)": lambda obs: q_policy(obs, q_table),
        "Q-learning no-aux (sty)": lambda obs: q_policy(obs, q_table_noaux),
    })


class LabSession:
    def __init__(self):
        self.splits = {s: load_scenarios(s) for s in ("val", "train")}
        self.split = "val"
        self.index = 0
        self.env = None
        self.history = []
        self.last_info = {"event": "reset"}
        self.reset(self.split, self.index)

    def reset(self, split="val", index=0):
        self.split = split if split in self.splits else "val"
        scenarios = self.splits[self.split]
        self.index = max(0, min(int(index), len(scenarios) - 1))
        random.seed(SEED)
        np.random.seed(SEED)
        self.env = DDLEnv(scenarios[self.index], use_aux_reward=False)
        self.env.reset()
        self.history = []
        self.last_info = {"event": "reset"}
        return self.state_payload()

    def step(self, action):
        if self.env.done:
            return self.state_payload()
        prev_claims = derive_claims(self.env.observed)
        obs, reward, done, info = self.env.step(action)
        curr_claims = info["final_result"]["claims"] if done else derive_claims(obs["observed_results"])
        flipped = [t for t in ("normal", "hard") if curr_claims[t] != prev_claims[t]]
        act_name = action if isinstance(action, str) else action.get("name", "submit")
        entry = {
            "step": self.env.steps,
            "action": act_name,
            "event": info.get("event", act_name),
            "reward": round(float(reward), 4),
            "flipped": flipped,
            "remaining_time": obs["remaining_time"],
            "remaining_compute": obs["remaining_compute"],
        }
        if info.get("event") != "illegal":
            self.history.append(entry)
        self.last_info = {**info, "action": act_name, "flipped": flipped}
        return self.state_payload()

    def ai_step(self, policy_name="Starter Demo"):
        if self.env.done:
            return self.state_payload()
        fn = POLICIES.get(policy_name, demo_policy)
        action = fn(self.env.observe())
        return self.step(action)

    def state_payload(self):
        obs = self.env.observe()
        sc = self.env.scenario
        payload = {
            "scenario_id": sc["scenario_id"],
            "split": self.split,
            "index": self.index,
            "obs": obs,
            "auto_claims": derive_claims(obs["observed_results"]),
            "last_info": self.last_info,
            "history": self.history,
            "config": DEFAULT_CONFIG,
        }
        if obs["done"]:
            payload["truth"] = sc["truth"]
            payload["full_results"] = sc["results"]
        return payload


SESSION = LabSession()


class VisHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send_json(self, data, status=200):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            html = Path("vis_3d.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/api/init":
            catalog = {
                sp: [{"index": i, "id": s["scenario_id"]} for i, s in enumerate(items)]
                for sp, items in SESSION.splits.items()
            }
            self._send_json({
                "catalog": catalog,
                "policies": list(POLICIES.keys()),
                "state": SESSION.state_payload(),
            })
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        if self.path == "/api/reset":
            self._send_json(SESSION.reset(body.get("split", "val"), body.get("index", 0)))
        elif self.path == "/api/step":
            self._send_json(SESSION.step(body.get("action")))
        elif self.path == "/api/ai_step":
            self._send_json(SESSION.ai_step(body.get("policy", "Starter Demo")))
        else:
            self.send_error(404)


def pick_port(start=8765):
    for port in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return 0


def main():
    load_trained_policies()
    port = pick_port(8765)
    server = ThreadingHTTPServer(("127.0.0.1", port), VisHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"=== Deadline Crunch 3D 可视化已启动: {url} ===")
    print("按 Ctrl+C 停止服务。")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已关闭 3D 可视化服务。")
        server.server_close()


if __name__ == "__main__":
    main()
