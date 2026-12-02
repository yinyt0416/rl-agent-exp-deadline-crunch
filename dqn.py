"""DQN (Deep Q-Network) 策略 —— fy (编号 06)

两层全连接小网络代替手写 Q 表：输入状态向量，输出 7 个动作的 Q 值。
纯 numpy 实现；训练在 train 24 局上做，评测由 main.py 在 test 12 局上跑。
"""

import random
import numpy as np

from ddl_env import DDLEnv, derive_claims, load_scenarios

ACTIONS = ["debug", "train", "run_normal", "run_hard",
           "organize", "write_report", "submit"]
A2I = {a: i for i, a in enumerate(ACTIONS)}

# ---- 超参 ----
GAMMA = 0.90
LR = 3e-3
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 0.99
EPISODES = 400
BUFFER_SIZE = 4000
BATCH = 64
HIDDEN = 64
STATE_DIM = 14
TARGET_SYNC = 200
AUX_SCALE = 1.0


def _track_stats(items):
    if not items:
        return 0.0, 0.0, 0.0
    diffs = np.array([x["a"] - x["b"] for x in items], dtype=float)
    return len(items) / 12.0, float(diffs.mean()), float(diffs.var())


def encode_obs(obs):
    p = obs["progress"]
    n_norm, mean_norm, var_norm = _track_stats(obs["observed_results"]["normal"])
    n_hard, mean_hard, var_hard = _track_stats(obs["observed_results"]["hard"])
    vec = [
        obs["remaining_time"] / 120.0,
        obs["remaining_compute"] / 10.0,
        float(p["debug_done"]),
        float(p["model_ready"]),
        float(p["results_organized"]),
        float(p["report_written"]),
        p["tests_run"]["normal"] / 12.0,
        p["tests_run"]["hard"] / 12.0,
        n_norm, mean_norm, var_norm,
        n_hard, mean_hard, var_hard,
    ]
    return np.array(vec, dtype=float)


class QNet:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, 0.1, (STATE_DIM, HIDDEN))
        self.b1 = np.zeros(HIDDEN)
        self.w2 = rng.normal(0, 0.1, (HIDDEN, len(ACTIONS)))
        self.b2 = np.zeros(len(ACTIONS))

    def forward(self, x):
        x = np.atleast_2d(x)
        z1 = x @ self.w1 + self.b1
        h = np.maximum(z1, 0.0)
        q = h @ self.w2 + self.b2
        return q, (x, z1, h)

    def update(self, x, target_q, mask, lr):
        q, (x, z1, h) = self.forward(x)
        x = np.atleast_2d(x)
        err = (q - target_q) * mask
        dq2 = err / max(len(x), 1)
        dw2 = h.T @ dq2
        db2 = dq2.sum(axis=0)
        dh = dq2 @ self.w2.T
        dh[z1 <= 0] = 0.0
        dw1 = x.T @ dh
        db1 = dh.sum(axis=0)
        self.w2 -= lr * dw2
        self.b2 -= lr * db2
        self.w1 -= lr * dw1
        self.b1 -= lr * db1

    def copy_from(self, other):
        self.w1, self.b1 = other.w1.copy(), other.b1.copy()
        self.w2, self.b2 = other.w2.copy(), other.b2.copy()


class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = []

    def push(self, s, a, r, s_next, done, legal_next):
        if len(self.data) >= self.capacity:
            self.data.pop(0)
        self.data.append((s, a, r, s_next, done, legal_next))

    def sample(self, n):
        batch = random.sample(self.data, min(n, len(self.data)))
        s, a, r, s_next, d, ln = zip(*batch)
        return (np.array(s), np.array(a), np.array(r), np.array(s_next),
                np.array(d), list(ln))

    def __len__(self):
        return len(self.data)


def _legal_mask(legal_actions):
    mask = np.full(len(ACTIONS), -1e9)
    for a in legal_actions:
        mask[A2I[a]] = 0.0
    return mask


def _epsilon_greedy(net, obs, epsilon):
    legal = obs["valid_actions"]
    if random.random() < epsilon:
        return random.choice(legal)
    q, _ = net.forward(encode_obs(obs))
    q = q[0] + _legal_mask(legal)
    scores = {a: q[A2I[a]] for a in legal}
    return max(scores, key=scores.get)


def train_dqn():
    random.seed(42)
    np.random.seed(42)

    scenarios = load_scenarios("train")
    net = QNet(seed=42)
    target = QNet(seed=42)
    target.copy_from(net)
    buffer = ReplayBuffer(BUFFER_SIZE)
    epsilon = EPS_START
    steps = 0

    for ep in range(EPISODES):
        for sc in scenarios:
            env = DDLEnv(sc, use_aux_reward=True)
            obs = env.reset()
            s = encode_obs(obs)
            while not obs["done"]:
                action = _epsilon_greedy(net, obs, epsilon)
                obs_next, reward, done, _ = env.step(action)
                reward = reward * AUX_SCALE if reward < 0.2 else reward
                s_next = encode_obs(obs_next)
                legal_next = obs_next["valid_actions"]
                buffer.push(s, A2I[action], reward, s_next, done, legal_next)
                s, obs = s_next, obs_next
                steps += 1

                if len(buffer) >= BATCH:
                    bs, ba, br, bs_next, bd, bln = buffer.sample(BATCH)
                    q_next, _ = target.forward(bs_next)
                    for i, ln in enumerate(bln):
                        q_next[i] += _legal_mask(ln)
                    max_q_next = q_next.max(axis=1)
                    target_y = br + GAMMA * max_q_next * (1 - bd)
                    q_pred, _ = net.forward(bs)
                    mask = np.zeros_like(q_pred)
                    mask[np.arange(len(ba)), ba] = 1.0
                    target_q = q_pred.copy()
                    target_q[np.arange(len(ba)), ba] = target_y
                    net.update(bs, target_q, mask, LR)

                if steps % TARGET_SYNC == 0:
                    target.copy_from(net)

        epsilon = max(EPS_END, epsilon * EPS_DECAY)
        if ep % 40 == 0:
            print(f"[DQN] episode {ep}/{EPISODES}, epsilon={epsilon:.3f}, buffer={len(buffer)}")
    return net


def dqn_policy(obs, net):
    legal = obs["valid_actions"]
    q, _ = net.forward(encode_obs(obs))
    q = q[0] + _legal_mask(legal)
    best = max(legal, key=lambda a: q[A2I[a]])
    if best == "submit":
        return {"name": "submit", "claims": derive_claims(obs["observed_results"])}
    return best
