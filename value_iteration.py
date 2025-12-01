from collections import defaultdict
import pickle


class ValueIteration:
    def __init__(self, env, gamma=0.95):
        self.env = env
        self.gamma = gamma
        self.Q = defaultdict(lambda: [0.0] * 16)
        self.transitions = {}

    def update_model(self, state, action, next_state, reward, done):
        self.transitions[(state, action)] = (next_state, reward, done)

    def value_iteration(self, theta=1e-4):
        while True:
            delta = 0.0
            for (state, action), (next_state, reward, done) in self.transitions.items():
                r_total = reward[0] + reward[1]
                if done:
                    target = r_total
                else:
                    target = r_total + self.gamma * max(self.Q[next_state])
                delta = max(delta, abs(self.Q[state][action] - target))
                self.Q[state][action] = target
            if delta < theta:
                break

    def choose_action(self, state):
        qvals = self.Q[state]
        action = max(range(16), key=lambda a: qvals[a])
        a1 = action // 4
        a2 = action % 4
        return a1, a2

    def save(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.Q), f)

    def load(self, filename):
        with open(filename, 'rb') as f:
            q_dict = pickle.load(f)
            self.Q = defaultdict(lambda: [0.0] * 16, q_dict)
