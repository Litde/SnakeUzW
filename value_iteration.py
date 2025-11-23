from typing import Dict, Tuple, List, Optional
from snake_env import SnakeEnvironment
from snake import DIRECTIONS

GridPos = Tuple[int, int]


class ValueIteration:
    def __init__(self, env: SnakeEnvironment, gamma: float = 0.9, theta: float = 1e-4,
                 reward_goal: float = 10.0, reward_step: float = -0.1, reward_collision: float = -10.0):
        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.reward_goal = reward_goal
        self.reward_step = reward_step
        self.reward_collision = reward_collision

    def _states(self, obstacles: set) -> List[GridPos]:
        states = []
        for y in range(self.env.height):
            for x in range(self.env.width):
                states.append((x, y))
        return states

    def _is_goal(self, s: GridPos, goals: List[GridPos]) -> bool:
        return s in goals

    def _is_obstacle(self, s: GridPos, obstacles: set) -> bool:
        return s in obstacles

    def _next_state(self, s: GridPos, action: Tuple[int, int]) -> Tuple[str, Optional[GridPos]]:
        nx = (s[0] + action[0], s[1] + action[1])
        if not self.env.in_bounds(nx):
            return ('collision', None)
        if nx in self.env.spawn_points:
            return ('goal', None)
        return ('normal', nx)

    def run(self, snake_index: int) -> Tuple[Dict[GridPos, float], Dict[GridPos, str]]:
        env = self.env
        obstacles = set()
        for i, s in enumerate(env.snakes):
            if i == snake_index:
                for part in s.body[1:]:
                    obstacles.add(part)
            else:
                obstacles |= s.occupies()

        states = self._states(obstacles)
        V: Dict[GridPos, float] = {s: 0.0 for s in states}
        policy: Dict[GridPos, str] = {}
        goals = list(env.spawn_points)

        while True:
            delta = 0.0
            for s in states:
                if self._is_obstacle(s, obstacles):
                    v = self.reward_collision
                    delta = max(delta, abs(V[s] - v))
                    V[s] = v
                    policy[s] = 'NONE'
                    continue
                if self._is_goal(s, goals):
                    v = self.reward_goal
                    delta = max(delta, abs(V[s] - v))
                    V[s] = v
                    policy[s] = 'NONE'
                    continue
                best_a = None
                best_val = float('-inf')
                for name, a in DIRECTIONS.items():
                    typ, nxt = self._next_state(s, a)
                    if typ == 'collision':
                        val = self.reward_collision
                    elif typ == 'goal':
                        val = self.reward_goal
                    else:
                        if nxt in obstacles:
                            val = self.reward_collision
                        else:
                            val = self.reward_step + self.gamma * V[nxt]
                    if val > best_val:
                        best_val = val
                        best_a = name
                delta = max(delta, abs(V[s] - best_val))
                V[s] = best_val
                policy[s] = best_a if best_a is not None else 'NONE'
            if delta < self.theta:
                break
        return V, policy


def next_action_for_snake(env: SnakeEnvironment, snake_index: int) -> Optional[Tuple[int, int]]:
    if snake_index < 0 or snake_index >= len(env.snakes):
        return None
    if not env.spawn_points:
        return None
    vi = ValueIteration(env)
    V, policy = vi.run(snake_index)
    head = env.snakes[snake_index].head
    act_name = policy.get(head)
    if not act_name or act_name == 'NONE':
        for name, a in DIRECTIONS.items():
            nx = (head[0] + a[0], head[1] + a[1])
            if not env.in_bounds(nx):
                continue
            occupied = set()
            for i, s in enumerate(env.snakes):
                if i == snake_index:
                    occupied |= set(s.body[1:])
                else:
                    occupied |= s.occupies()
            if nx not in occupied:
                return a
        return None
    return DIRECTIONS[act_name]
