from typing import Dict, Tuple, List, Optional

import pygame

import pickle
import os
from snake import Snake
from snake_env import SnakeEnvironment
cell_size = 8
width, height = 16, 16
from snake_env import ACTIONS
import numpy as np
FPS = 40

def value_iteration(env, gamma, theta, max_iters: int = 10000):
    V = dict()
    policy = dict()
    actions = list(range(len(ACTIONS)))
    # init with a policy with first avail action for each state
    for current_state in env.get_all_states():
        V[current_state] = 0
        policy[current_state] = actions[0]

    delta = [float('inf')]
    it = 0
    while max(delta) > theta and it < max_iters:
        it += 1
        delta = []
        for s in env.get_all_states():
            a_vals = []
            possible_actions = actions
            for a in possible_actions:
                next_states = env.get_next_states(s, a)
                vns = 0
                for ns in next_states:
                    vns += next_states[ns] * (env.get_reward(s, a, ns) + (gamma * V[ns]))
                a_vals.append(vns)
            policy[s] = possible_actions[np.argmax(a_vals)]
            a = policy[s]
            next_states = env.get_next_states(s, a)
            vs = 0
            for ns in next_states:
                vs += next_states[ns] * (env.get_reward(s, a, ns) + (gamma * V[ns]))
            delta.append(abs(vs - V[s]))
            V[s] = vs
        if it % 10 == 0:
            print(f"VI iteration {it}, max delta = {max(delta):.6f}")

    if it >= max_iters:
        print(f"Value iteration stopped after reaching max_iters={max_iters}. max delta={max(delta):.6f}")
    else:
        print(f"Value iteration converged in {it} iterations. final max delta={max(delta):.6f}")

    return policy, V

def save(policy, value, path: str):
    data = {
        'optimal_policy': policy,
        'optimal_value': value
    }
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(data, f)

def load(path: str):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data['optimal_policy'], data['optimal_value']


if __name__ == '__main__':
    env = SnakeEnvironment(width=width, height=height, max_food=1, wrap=False)
    env.seed(0)

    optimal_policy, optimal_value = value_iteration(env, gamma=0.95, theta=1e-6, max_iters=2000)

    save(optimal_policy, optimal_value, path='model/vi.pkl')
