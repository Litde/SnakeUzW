import random
from collections import defaultdict
import pickle


ACTIONS = [0, 1, 2, 3]


class SarsaLambdaAgent:
    def __init__(self, alpha=0.2, gamma=0.95, lamb=0.7, epsilon=0.9):
        self.alpha = alpha
        self.gamma = gamma
        self.lamb = lamb
        self.epsilon = epsilon

        self.Q = defaultdict(lambda: [0.0] * 4)
        self.E = defaultdict(lambda: [0.0] * 4)

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice(ACTIONS)
        qvals = self.Q[state]
        return int(max(range(4), key=lambda a: qvals[a]))

    def update(self, s, a, r, s_next, a_next):
        q_sa = self.Q[s][a]
        q_s_next_a_next = self.Q[s_next][a_next]

        td_error = r + self.gamma * q_s_next_a_next - q_sa

        self.E[s][a] += 1

        for state in list(self.E.keys()):
            for act in range(4):
                self.Q[state][act] += self.alpha * td_error * self.E[state][act]
                self.E[state][act] *= self.gamma * self.lamb

    def reset_traces(self):
        self.E.clear()

    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.Q), f)

    def load(self, filename):
        with open(filename, 'rb') as f:
            q_dict = pickle.load(f)
            self.Q = defaultdict(lambda: [0.0] * 4, q_dict)

    def inspect_q(self, state, top_n=4):
        if state not in self.Q:
            return "State not visited."
        qvals = self.Q[state]
        actions_q = sorted([(a, q) for a, q in enumerate(qvals)], key=lambda x: x[1], reverse=True)
        return f"Top actions for state {state}: {actions_q[:top_n]}"
