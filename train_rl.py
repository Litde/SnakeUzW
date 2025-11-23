import random
import math
import pickle
import os
import csv
from snake_env import SnakeEnvironment
from snake import DIRECTIONS
from tqdm import tqdm

ACTIONS = [DIRECTIONS['UP'], DIRECTIONS['RIGHT'], DIRECTIONS['DOWN'], DIRECTIONS['LEFT']]

class QAgent:
    def __init__(self, alpha=0.5, gamma=0.9, epsilon=0.2):
        self.q = {}
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def get_qs(self, state):
        if state not in self.q:
            self.q[state] = [0.0 for _ in ACTIONS]
        return self.q[state]

    def policy(self, state):
        qs = self.get_qs(state)
        if random.random() < self.epsilon:
            return random.randrange(len(ACTIONS))
        return max(range(len(qs)), key=lambda i: qs[i])

    def choose(self, state):
        return self.policy(state)

    def update(self, state, action, reward, next_state, next_action, done):
        qs = self.get_qs(state)
        q = qs[action]
        if done or next_action is None:
            target = reward
        else:
            next_qs = self.get_qs(next_state)
            target = reward + self.gamma * next_qs[next_action]
        qs[action] = q + self.alpha * (target - q)

    def save(self, path: str):
        data = {'q': self.q, 'alpha': self.alpha, 'gamma': self.gamma, 'epsilon': self.epsilon}
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, path: str):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        obj = cls(alpha=data.get('alpha', 0.5), gamma=data.get('gamma', 0.9), epsilon=data.get('epsilon', 0.2))
        obj.q = data.get('q', {})
        return obj


def state_repr(env: SnakeEnvironment, snake_index: int, clip=3, view_dist=5):
    s = env.snakes[snake_index]
    if not s.alive:
        return ('DEAD', snake_index)
    hx, hy = s.head
    # find nearest food
    if env.food:
        fx, fy = min(list(env.food), key=lambda p: abs(p[0]-hx)+abs(p[1]-hy))
        fdx = fx - hx
        fdy = fy - hy
    else:
        fdx, fdy = 0, 0
    # other snake head
    other = None
    for i, o in enumerate(env.snakes):
        if i != snake_index:
            other = o
            break
    ox, oy = other.head if other is not None else (-100, -100)
    edx = ox - hx
    edy = oy - hy
    # clip values to reduce state space
    def clipv(v):
        return max(-clip, min(clip, v))
    fdx = clipv(fdx)
    fdy = clipv(fdy)
    edx = clipv(edx)
    edy = clipv(edy)
    # encode direction as index 0..3
    dir_map = {ACTIONS[0]: 0, ACTIONS[1]: 1, ACTIONS[2]: 2, ACTIONS[3]: 3}
    dir_idx = dir_map.get(s.direction, 0)
    return (fdx, fdy, edx, edy, dir_idx)

def train(episodes=50, max_steps=200, save_path_prefix='qagent', checkpoint_interval: int = 10,
          checkpoint_dir: str = 'checkpoints', reward_scale: float = 2.0, death_penalty: float = -200.0,
          step_reward: float = 1, food_bonus: float = 100.0, kill_bonus: float = 100.0):
    ag1 = QAgent(alpha=0.5, gamma=0.99, epsilon=0.3)
    ag2 = QAgent(alpha=0.5, gamma=0.99, epsilon=0.3)
    os.makedirs(checkpoint_dir, exist_ok=True)
    csv_path = os.path.join(checkpoint_dir, 'training_log.csv')
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['episode', 'reward1', 'reward2', 'food1', 'food2'])
        pbar = tqdm(range(episodes), desc='Training', unit='ep')
        for ep in pbar:
            env = SnakeEnvironment(width=16, height=16, max_food=2, wrap=False, seed=random.randint(0, 100000))
            cx, cy = env.width//2, env.height//2
            env.add_spawn_point((cx-2, cy))
            env.add_spawn_point((cx+2, cy))
            from snake import Snake
            s1 = Snake(id=1, initial_position=(cx-2, cy))
            s2 = Snake(id=2, initial_position=(cx+2, cy))
            env.add_snake(s1, prefer_spawn=True)
            env.add_snake(s2, prefer_spawn=True)
            env.place_food(2)
            total = [0.0, 0.0]
            food_count = [0, 0]
            for t in range(max_steps):
                st1 = state_repr(env, 0)
                st2 = state_repr(env, 1)
                a1 = ag1.choose(st1)
                a2 = ag2.choose(st2)
                act_list = [ACTIONS[a1], ACTIONS[a2]]
                obs, rewards, dones, info = env.step(act_list)

                # compute next states
                nst1 = state_repr(env, 0)
                nst2 = state_repr(env, 1)

                # choose next actions according to current (possibly exploratory) policy for SARSA
                na1 = None if dones[0] else ag1.choose(nst1)
                na2 = None if dones[1] else ag2.choose(nst2)

                # prepare modified rewards: scale positives (food/kill), add per-step reward, apply terminal death_penalty
                modified = [0.0, 0.0]
                for i in range(2):
                    r = rewards[i]
                    # detect events
                    is_food = (r >= 10.0)
                    is_kill = (r >= 15.0)
                    if is_food:
                        food_count[i] += 1
                    # scale positive rewards
                    if r > 0:
                        r = r * reward_scale
                        if is_kill:
                            r += kill_bonus
                        elif is_food:
                            r += food_bonus
                    # add per-step small reward/penalty
                    if not dones[i]:
                        r += step_reward
                    # if died, apply death penalty (terminal)
                    if dones[i]:
                        r += death_penalty
                    modified[i] = r

                # accumulate totals for logging
                total[0] += modified[0]
                total[1] += modified[1]

                # perform SARSA updates with modified rewards
                ag1.update(st1, a1, modified[0], nst1, na1, dones[0])
                ag2.update(st2, a2, modified[1], nst2, na2, dones[1])

                if all(dones):
                    break
            writer.writerow([ep+1, total[0], total[1], food_count[0], food_count[1]])
            # update progress bar postfix with recent rewards
            try:
                pbar.set_postfix({'R1': f"{total[0]:.2f}", 'R2': f"{total[1]:.2f}", 'F1': food_count[0], 'F2': food_count[1]})
            except Exception:
                pass
            if checkpoint_interval > 0 and (ep+1) % checkpoint_interval == 0:
                p1 = os.path.join(checkpoint_dir, f"{save_path_prefix}1_ep{ep+1}.pkl")
                p2 = os.path.join(checkpoint_dir, f"{save_path_prefix}2_ep{ep+1}.pkl")
                ag1.save(p1)
                ag2.save(p2)
                tqdm.write(f"Checkpoint saved: {p1}, {p2}")
            ag1.epsilon = max(0.05, ag1.epsilon * 0.99)
            ag2.epsilon = max(0.05, ag2.epsilon * 0.99)
        pbar.close()
    tqdm.write("Training finished")
    p1 = f"{save_path_prefix}1.pkl"
    p2 = f"{save_path_prefix}2.pkl"
    ag1.save(p1)
    ag2.save(p2)
    tqdm.write(f"Saved agents to: {p1}, {p2}")

    # try to plot training log
    try:
        plot_path = os.path.join(checkpoint_dir, 'training_plot.png')
        plot_training_log(csv_path, out_png=plot_path)
        tqdm.write(f"Training plot saved to: {plot_path}")
    except Exception as e:
        tqdm.write(f"Could not create training plot: {e}")
    return ag1, ag2


# plotting helper
def plot_training_log(csv_path: str, out_png: str | None = None, smooth_window: int = 5):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        raise RuntimeError('matplotlib not installed. Install with: pip install matplotlib')
    episodes = []
    r1 = []
    r2 = []
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV log not found: {csv_path}")
    with open(csv_path, 'r', newline='') as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) < 3:
                continue
            try:
                ep = int(row[0])
                v1 = float(row[1])
                v2 = float(row[2])
            except Exception:
                continue
            episodes.append(ep)
            r1.append(v1)
            r2.append(v2)
    if not episodes:
        raise RuntimeError('No data in training log')
    def smooth(vals, w):
        if w <= 1:
            return vals
        import numpy as _np
        arr = _np.array(vals, dtype=float)
        kernel = _np.ones(w) / w
        return _np.convolve(arr, kernel, mode='valid')
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(episodes, r1, label='Agent1 reward', alpha=0.4)
    ax.plot(episodes, r2, label='Agent2 reward', alpha=0.4)
    try:
        sr1 = smooth(r1, smooth_window)
        sr2 = smooth(r2, smooth_window)
        ax.plot(episodes[:len(sr1)], sr1, label=f'Agent1 smoothed({smooth_window})')
        ax.plot(episodes[:len(sr2)], sr2, label=f'Agent2 smoothed({smooth_window})')
    except Exception:
        pass
    ax.set_xlabel('Episode')
    ax.set_ylabel('Total reward')
    ax.set_title('Training learning curve')
    ax.legend()
    ax.grid(True)
    if out_png:
        plt.savefig(out_png)
        plt.close(fig)
    else:
        plt.show()


if __name__ == '__main__':
    train(episodes=10000, max_steps=50000, save_path_prefix='qagent', checkpoint_interval=10000, checkpoint_dir='checkpoints')
