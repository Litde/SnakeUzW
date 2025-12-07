import random
import math
import copy
import numpy as np
import pickle
from typing import Optional, List, Tuple

ACTIONS = [0, 1, 2, 3]


class MCTSNode:
    """Node in the Monte Carlo Tree Search."""

    def __init__(self, state, parent=None, action=None):
        self.state = state
        self.parent = parent
        self.action = action
        self.children = {}
        self.visits = 0
        self.value = 0.0
        self.untried_actions = ACTIONS.copy()

    def is_fully_expanded(self):
        return len(self.untried_actions) == 0

    def best_child(self, c_param=1.41):
        """Select best child using UCB1 formula."""
        if not self.children:
            return None
        choices_weights = [
            (child.value / (child.visits + 1e-8)) + c_param * math.sqrt((2 * math.log(self.visits + 1) / (child.visits + 1e-8)))
            for child in self.children.values()
        ]
        return list(self.children.values())[choices_weights.index(max(choices_weights))]

    def expand(self, action, next_state):
        """Add a new child node for the given action."""
        if action in self.untried_actions:
            self.untried_actions.remove(action)
        child = MCTSNode(next_state, parent=self, action=action)
        self.children[action] = child
        return child

    def update(self, reward):
        """Update node statistics."""
        self.visits += 1
        self.value += reward


class MCTSAgent:
    """
    Improved Monte Carlo Tree Search agent for Snake game.
    Uses simulation-based planning with better heuristics.
    """

    def __init__(self, simulations=100, max_depth=50, c_param=1.41, gamma=0.95, env=None, snake_id=1):
        """
        Args:
            simulations: Number of MCTS simulations per action selection
            max_depth: Maximum depth of simulation rollouts
            c_param: Exploration parameter for UCB1
            gamma: Discount factor for future rewards
            env: Optional environment reference (can be set later)
            snake_id: Which snake this agent controls (1 or 2)
        """
        self.simulations = simulations
        self.max_depth = max_depth
        self.c_param = c_param
        self.gamma = gamma
        self.epsilon = 0.0
        self.learning_enabled = False
        self._action_cache = {}
        self._env = env
        self.snake_id = snake_id  # Track which snake we control

    def set_env(self, env):
        """Set the environment reference for simulations."""
        self._env = env

    def choose_action(self, state, env=None):
        """
        Choose action using MCTS with immediate safety check.
        Can use either provided env or stored env reference.
        """
        # Use provided env or fall back to stored env
        active_env = env if env is not None else self._env

        if active_env is None:
            return random.choice(ACTIONS)

        if random.random() < self.epsilon:
            safe = self._get_safe_actions(active_env)
            return random.choice(safe if safe else ACTIONS)

        # Always filter dangerous actions first
        safe_actions = self._get_safe_actions(active_env)
        if not safe_actions:
            safe_actions = ACTIONS

        # If only one safe action, use it immediately
        if len(safe_actions) == 1:
            return safe_actions[0]

        # Use MCTS only for safe actions
        root = MCTSNode(state)

        # Fewer simulations for faster decision-making
        actual_sims = min(self.simulations, 20)

        for sim in range(actual_sims):
            node = root
            sim_env = self._copy_env(active_env)

            # Selection phase - very shallow
            depth = 0
            while node.is_fully_expanded() and node.children and depth < 3:
                node = node.best_child(self.c_param)
                if node is None:
                    break
                depth += 1

            if node is None:
                continue

            # Expansion - only expand safe actions
            reward = 0.0
            if not node.is_fully_expanded() and not sim_env.done:
                # Only try safe actions
                safe_untried = [a for a in node.untried_actions if a in safe_actions]
                if safe_untried:
                    action = random.choice(safe_untried)
                    next_state, reward = self._simulate_action(sim_env, action)
                    node = node.expand(action, next_state)

            # Very short rollout
            rollout_reward = self._fast_rollout(sim_env, depth)

            # Backpropagation
            total_reward = reward + self.gamma * rollout_reward
            while node is not None:
                node.update(total_reward)
                node = node.parent

        # Choose best safe action
        if not root.children:
            return random.choice(safe_actions)

        best_action = None
        best_score = -float('inf')

        for action in safe_actions:
            if action in root.children:
                child = root.children[action]
                # Combine visit count and average value
                score = child.visits + (child.value / max(child.visits, 1))
                if score > best_score:
                    best_score = score
                    best_action = action

        if best_action is None:
            # Fallback to safe action towards food
            best_action = self._greedy_safe_action(active_env, safe_actions)

        return best_action

    def _greedy_safe_action(self, env, safe_actions):
        """Choose safe action that moves towards food."""
        snake = env.snake1 if self.snake_id == 1 else env.snake2
        food = env.food
        head = snake.head

        fx, fy = food
        hx, hy = head

        # Calculate which direction brings us closer to food
        best_action = None
        best_dist = float('inf')

        for action in safe_actions:
            direction = self._action_to_dir(action)
            dx, dy = direction
            new_head = (hx + dx, hy + dy)
            dist = abs(new_head[0] - fx) + abs(new_head[1] - fy)
            if dist < best_dist:
                best_dist = dist
                best_action = action

        return best_action if best_action is not None else random.choice(safe_actions)

    def _get_safe_actions(self, env):
        """Get actions that don't immediately kill the snake."""
        snake = env.snake1 if self.snake_id == 1 else env.snake2
        other = env.snake2 if self.snake_id == 1 else env.snake1

        safe_actions = []
        occupied = snake.occupies() | other.occupies()

        for action in ACTIONS:
            direction = self._action_to_dir(action)
            hx, hy = snake.head
            dx, dy = direction
            new_head = (hx + dx, hy + dy)
            nx, ny = new_head

            # Check bounds and collisions
            is_in_bounds = 0 <= nx < env.width and 0 <= ny < env.height
            is_not_occupied = new_head not in occupied

            if is_in_bounds and is_not_occupied:
                safe_actions.append(action)

        return safe_actions

    def _action_to_dir(self, action):
        """Convert action to direction tuple."""
        from snake import DIRECTIONS
        if action == 0: return DIRECTIONS["UP"]
        if action == 1: return DIRECTIONS["RIGHT"]
        if action == 2: return DIRECTIONS["DOWN"]
        if action == 3: return DIRECTIONS["LEFT"]

    def _copy_env(self, env):
        """Create a lightweight copy of environment for simulation."""
        from snake_env import SnakeEnvironment
        from snake import Snake

        new_env = SnakeEnvironment(
            width=env.width,
            height=env.height,
            render=False,
            cell_size=env.cell_size,
            fps=env.fps
        )

        new_env.snake1 = Snake(id=1, initial_position=env.snake1.head, initial_length=1)
        new_env.snake1.body = list(env.snake1.body)
        new_env.snake1.direction = env.snake1.direction
        new_env.snake1.alive = env.snake1.alive

        new_env.snake2 = Snake(id=2, initial_position=env.snake2.head, initial_length=1)
        new_env.snake2.body = list(env.snake2.body)
        new_env.snake2.direction = env.snake2.direction
        new_env.snake2.alive = env.snake2.alive

        new_env.food = env.food
        new_env.done = env.done
        new_env.prev_dist1 = env.prev_dist1
        new_env.prev_dist2 = env.prev_dist2

        return new_env

    def _simulate_action(self, env, action):
        """Simulate taking an action with smarter opponent modeling."""
        opponent_action = self._fast_opponent_action(env)

        try:
            (next_state1, next_state2), (r1, r2), done = env.step(action, opponent_action)
            # Return appropriate state and reward based on which snake we control
            if self.snake_id == 1:
                return next_state1, r1
            else:
                return next_state2, r2
        except Exception as e:
            # Return current state with large penalty on error
            states = env.get_state()
            return states[self.snake_id - 1], -10.0

    def _fast_opponent_action(self, env):
        """Fast opponent action selection."""
        # Determine which snake is the opponent
        opponent = env.snake2 if self.snake_id == 1 else env.snake1
        me = env.snake1 if self.snake_id == 1 else env.snake2

        if not opponent.alive:
            return random.choice(ACTIONS)

        food = env.food
        head = opponent.head
        occupied = me.occupies() | opponent.occupies()

        fx, fy = food
        hx, hy = head

        # Find safe actions for opponent
        safe_opponent_actions = []
        for action in ACTIONS:
            direction = self._action_to_dir(action)
            dx, dy = direction
            new_head = (hx + dx, hy + dy)
            nx, ny = new_head

            if (0 <= nx < env.width and 0 <= ny < env.height and
                new_head not in occupied):
                safe_opponent_actions.append(action)

        if not safe_opponent_actions:
            return random.choice(ACTIONS)

        # Choose action towards food
        dx = 1 if fx > hx else (-1 if fx < hx else 0)
        dy = 1 if fy > hy else (-1 if fy < hy else 0)

        # Try horizontal
        if dx != 0:
            target_action = 1 if dx > 0 else 3
            if target_action in safe_opponent_actions:
                return target_action

        # Try vertical
        if dy != 0:
            target_action = 2 if dy > 0 else 0
            if target_action in safe_opponent_actions:
                return target_action

        # Return any safe action
        return random.choice(safe_opponent_actions)

    def _fast_rollout(self, env, start_depth=0):
        """Fast rollout with limited depth."""
        total_reward = 0.0
        discount = 1.0
        depth = start_depth

        # Very short rollout for speed
        max_rollout = min(self.max_depth - start_depth, 5)  # Max 5 steps

        while depth < start_depth + max_rollout and not env.done:
            # Get safe actions for both snakes
            action1 = self._safe_greedy_action(env, is_snake1=True)
            action2 = self._safe_greedy_action(env, is_snake1=False)

            try:
                (next_state1, next_state2), (r1, r2), done = env.step(action1, action2)
                reward = r1 if self.snake_id == 1 else r2
                total_reward += discount * reward
                discount *= self.gamma
                depth += 1

                if done:
                    break
            except:
                break

        return total_reward

    def _safe_greedy_action(self, env, is_snake1=True):
        """Choose a safe action that moves towards food."""
        snake = env.snake1 if is_snake1 else env.snake2
        other = env.snake2 if is_snake1 else env.snake1

        if not snake.alive:
            return random.choice(ACTIONS)

        food = env.food
        head = snake.head
        occupied = snake.occupies() | other.occupies()

        fx, fy = food
        hx, hy = head

        # Find all safe actions
        safe_actions = []
        for action in ACTIONS:
            direction = self._action_to_dir(action)
            dx, dy = direction
            new_head = (hx + dx, hy + dy)
            nx, ny = new_head

            if (0 <= nx < env.width and 0 <= ny < env.height and
                new_head not in occupied):
                safe_actions.append(action)

        if not safe_actions:
            return random.choice(ACTIONS)

        # Among safe actions, choose one towards food
        best_action = None
        best_dist = float('inf')

        for action in safe_actions:
            direction = self._action_to_dir(action)
            dx, dy = direction
            new_head = (hx + dx, hy + dy)
            dist = abs(new_head[0] - fx) + abs(new_head[1] - fy)
            if dist < best_dist:
                best_dist = dist
                best_action = action

        return best_action if best_action else random.choice(safe_actions)

    def _fast_heuristic_action(self, env, is_snake1=True):
        """Fast heuristic action selection."""
        return self._safe_greedy_action(env, is_snake1)

    def _smart_rollout(self, env, start_depth=0):
        """Improved rollout with heuristic guidance."""
        return self._fast_rollout(env, start_depth)

    def _heuristic_action(self, env, is_snake1=True):
        """Choose action based on simple heuristics."""
        return self._fast_heuristic_action(env, is_snake1)

    def _smart_opponent_action(self, env):
        """Model opponent as moving towards food while avoiding danger."""
        return self._fast_opponent_action(env)

    def _count_reachable_space(self, env, start_pos, occupied, max_count=20):
        """Count reachable empty cells using BFS."""
        from collections import deque

        visited = set([start_pos])
        queue = deque([start_pos])
        count = 0

        # Limit iterations for speed
        while queue and count < max_count:
            x, y = queue.popleft()
            count += 1

            for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                nx, ny = x + dx, y + dy
                if (0 <= nx < env.width and 0 <= ny < env.height and
                    (nx, ny) not in visited and (nx, ny) not in occupied):
                    visited.add((nx, ny))
                    if len(visited) <= max_count:
                        queue.append((nx, ny))

        return count

    def _evaluate_state(self, env, is_snake1=True):
        """Evaluate how good a state is."""
        snake = env.snake1 if is_snake1 else env.snake2

        if not snake.alive:
            return -100.0

        head = snake.head
        food = env.food
        dist_to_food = abs(head[0] - food[0]) + abs(head[1] - food[1])

        return -0.5 * dist_to_food + 0.2 * len(snake.body)

    def set_eval_mode(self):
        """Turn off exploration."""
        self.epsilon = 0.0
        self.learning_enabled = False

    def set_train_mode(self, epsilon=0.1):
        """Enable exploration."""
        self.epsilon = epsilon
        self.learning_enabled = True

    def save(self, filename):
        """Save agent parameters."""
        with open(filename, "wb") as f:
            pickle.dump({
                "simulations": self.simulations,
                "max_depth": self.max_depth,
                "c_param": self.c_param,
                "gamma": self.gamma,
            }, f)

    def load(self, filename):
        """Load agent parameters."""
        try:
            with open(filename, "rb") as f:
                data = pickle.load(f)
                self.simulations = data.get("simulations", self.simulations)
                self.max_depth = data.get("max_depth", self.max_depth)
                self.c_param = data.get("c_param", self.c_param)
                self.gamma = data.get("gamma", self.gamma)
        except:
            pass

    # Compatibility methods
    def update(self, s, a, r, s_next, a_next):
        """No-op for compatibility with SARSA training loop."""
        pass

    def reset_traces(self):
        """No-op for compatibility with SARSA training loop."""
        pass

    def update_if_enabled(self, s, a, r, s_next, a_next):
        """No-op for compatibility."""
        pass
