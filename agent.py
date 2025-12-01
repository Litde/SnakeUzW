import random
import numpy as np
import pickle

ACTIONS = [0, 1, 2, 3]


class SarsaLambdaAgentFA:
    """
    SARSA(λ) agent using a *linear function approximator*
    Q(s,a) = w_a · phi(s)
    """

    def __init__(self, alpha=0.05, gamma=0.95, lamb=0.7, epsilon=0.1, l2=0.0):
        # slightly larger alpha, higher gamma/lambda to favor long survival
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.lamb = float(lamb)
        self.epsilon = float(epsilon)
        self.l2 = float(l2)

        self.feature_dim = 12  # Reduced from 24
        self.w = np.zeros((4, self.feature_dim), dtype=np.float32)
        self.e = np.zeros((4, self.feature_dim), dtype=np.float32)
        self.learning_enabled = True

    # -------------------------------------------------------

    def _phi(self, state):
        """Convert tuple state → vector of floats."""
        # Guard against None or wrong shape
        if state is None:
            return np.zeros(self.feature_dim, dtype=np.float32)
        phi = np.array(state, dtype=np.float32)
        if phi.shape[0] != self.feature_dim:
            phi = np.resize(phi, (self.feature_dim,))
        return phi

    def q_value(self, state, action):
        phi = self._phi(state)
        return float(np.dot(self.w[action], phi))

    def all_q(self, state):
        phi = self._phi(state)
        return self.w @ phi

    # -------------------------------------------------------

    def choose_action(self, state):
        """ε-greedy policy using function approximator."""
        if random.random() < self.epsilon:
            action = random.choice(ACTIONS)
        else:
            qvals = self.all_q(state)
            # argmax with random tie-breaking
            max_q = np.max(qvals)
            best_actions = np.flatnonzero(qvals == max_q)
            action = int(random.choice(best_actions))
        return action

    # -------------------------------------------------------

    def update(self, s, a, r, s_next, a_next):
        """
        SARSA(λ) weight update:
            δ = r + γ Q(s',a') - Q(s,a)
            e = γλ e + φ(s)
            w += α δ e - α * l2 * w
        """
        phi_s = self._phi(s)
        phi_s_next = self._phi(s_next)

        q_sa = self.q_value(s, a)
        q_s_next = self.q_value(s_next, a_next)

        td_error = float(r) + self.gamma * q_s_next - q_sa

        self.e *= self.gamma * self.lamb
        self.e[a] += phi_s

        if self.l2 > 0.0:
            self.w *= (1.0 - self.alpha * self.l2)

        self.w += self.alpha * td_error * self.e

    # -------------------------------------------------------

    def reset_traces(self):
        self.e.fill(0.0)

    # -------------------------------------------------------

    def save(self, filename):
        with open(filename, "wb") as f:
            pickle.dump(
                {
                    "w": self.w,
                    "alpha": self.alpha,
                    "gamma": self.gamma,
                    "lamb": self.lamb,
                    "epsilon": self.epsilon,
                    "l2": self.l2,
                },
                f,
            )

    def load(self, filename):
        with open(filename, "rb") as f:
            data = pickle.load(f)
        # Backward compatible: old format was (self.w,)
        if isinstance(data, tuple):
            self.w = np.array(data[0], dtype=np.float32)
        elif isinstance(data, dict):
            self.w = np.array(data.get("w", self.w), dtype=np.float32)
            self.alpha = float(data.get("alpha", self.alpha))
            self.gamma = float(data.get("gamma", self.gamma))
            self.lamb = float(data.get("lamb", self.lamb))
            self.epsilon = float(data.get("epsilon", self.epsilon))
            self.l2 = float(data.get("l2", self.l2))

    # -------------------------------------------------------

    def inspect_q(self, state):
        qvals = self.all_q(state)
        return {a: float(qvals[a]) for a in ACTIONS}

    def set_eval_mode(self):
        """Convenience for turning off exploration."""
        self.epsilon = 0.0
        self.learning_enabled = False

    def set_train_mode(self, epsilon):
        self.epsilon = float(epsilon)
        self.learning_enabled = True

    def update_if_enabled(self, s, a, r, s_next, a_next):
        """Update only if learning is enabled."""
        if self.learning_enabled:
            self.update(s, a, r, s_next, a_next)
