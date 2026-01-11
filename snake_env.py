import random
from typing import List, Tuple, Optional, Sequence, Dict
from snake import Snake
import copy

GridPos = Tuple[int, int]
from snake import DIRECTIONS
ACTIONS = [DIRECTIONS['UP'], DIRECTIONS['RIGHT'], DIRECTIONS['DOWN'], DIRECTIONS['LEFT']]

rand = random.Random()

SUICIDE_REWARD = -2.0
KILL_REWARD = 0.0
FOOD_REWARD = 1.0
ALIVE_REWARD = 0.0

print_rewards = False

# Number of discrete categories used by `get_state` for distances (0..CATEGORY_SIZE-1)
CATEGORY_SIZE = 8
# A canonical "center" category used in some legacy reward/terminal checks
CENTER_CATEGORY = CATEGORY_SIZE // 2

class SnakeEnvironment:
    def __init__(self, width: int = 64, height: int = 64, max_food: int = 10, wrap: bool = False, fixed_agent = None):
        self.width = width
        self.height = height
        self.snakes: List[Snake] = []
        self.spawn_points: List[GridPos] = []
        self.food: List[GridPos] = []
        self.max_food = max_food
        self.wrap = wrap
        self.step_count = 0
        self.max_steps = 10000
        self.fixed_agent = fixed_agent

    def get_possible_actions(self):
        return list(range(len(ACTIONS)))

    def reset(self):
        self.snakes = []
        self.spawn_points = []
        self.food = []
        self.step_count = 0

    def seed(self, seed: Optional[int] = None):
        """Seed the environment RNG to make random choices deterministic for value iteration experiments."""
        rand.seed(seed)

    def in_bounds(self, pos: GridPos) -> bool:
        x, y = pos
        return 0 < x < self.width - 1 and 0 < y < self.height - 1

    def add_spawn_point(self, pos: GridPos) -> bool:
        if not self.in_bounds(pos):
            return False
        if pos in self.spawn_points:
            return False
        self.spawn_points.append(pos)
        return True

    def remove_spawn_point(self, pos: GridPos) -> bool:
        if pos in self.spawn_points:
            self.spawn_points.remove(pos)
            return True
        return False

    def get_closest_food(self, pos: GridPos) -> Optional[GridPos]:
        if not self.food:
            return 0, 0
        min_dist = float('inf')
        closest_food = None
        for f in self.food:
            dist = abs(f[0] - pos[0]) + abs(f[1] - pos[1])
            if dist < min_dist:
                min_dist = dist
                closest_food = f
        return closest_food

    def random_empty_cell(self) -> Optional[GridPos]:
        attempts = 200
        occupied = []
        for s in self.snakes:
            occupied.extend(s.occupies())
        occupied.extend(self.spawn_points)
        occupied.extend(self.food)
        for _ in range(attempts):
            p = (rand.randrange(1, self.width - 1), rand.randrange(1, self.height - 1))
            if p not in occupied:
                return p
        for y in range(1, self.height - 1):
            for x in range(1, self.width - 1):
                if (x, y) not in occupied:
                    return (x, y)
        return None

    def place_food(self):
        while len(self.food) < self.max_food:
            p = self.random_empty_cell()
            if p is None:
                break
            self.food.append(p)

    def add_snake(self, snake: Snake, prefer_spawn: bool = True) -> bool:
        if len(self.snakes) >= 2:
            return False
        occupied = []
        for s in self.snakes:
            occupied.extend(s.occupies())
        occupied.extend(self.spawn_points)
        occupied.extend(self.food)
        if getattr(snake, 'body', None):
            if self.in_bounds(snake.head) and snake.head not in occupied:
                valid = True
                for part in snake.body:
                    if (not self.in_bounds(part)) or (part in occupied and part != snake.head):
                        valid = False
                        break
                if valid:
                    self.snakes.append(snake)
                    return True
        if prefer_spawn and self.spawn_points:
            pos = self.spawn_points.pop(0)
            snake.body = [pos]
        else:
            pos = self.random_empty_cell()
            if pos is None:
                return False
            snake.body = [pos]
        if not self.in_bounds(snake.head):
            return False
        self.snakes.append(snake)
        return True

    def _apply_wrap(self, pos: GridPos) -> GridPos:
        if self.wrap:
            x = pos[0] % self.width
            y = pos[1] % self.height
            return (x, y)
        return pos

    def get_next_pos(self, head_pos, direction) -> GridPos:
        hx, hy = head_pos
        dx, dy = direction
        nx, ny = hx + dx, hy + dy
        nx, ny = self._apply_wrap((nx, ny))
        return nx, ny

    def categorize_distance(self, d):
        if d <= -5: return 0
        elif -4 <= d <= -2: return 1
        elif d == -1: return 3
        elif d == 0: return 4
        elif d == 1: return 5
        elif 2 <= d <= 4: return 6
        else: return 7

    def is_safe(self, pos, enemy_body):
        return 0 if self.in_bounds(pos) and pos not in enemy_body else 1

    def get_state(self, head, enemy_body, food):
        hx, hy = head
        enemy_head = enemy_body[0]

        dist_enemy_x = self.categorize_distance(enemy_head[0] - hx)
        dist_enemy_y = self.categorize_distance(enemy_head[1] - hy)
        dist_food_x = self.categorize_distance(food[0] - hx)
        dist_food_y = self.categorize_distance(food[1] - hy)

        pos_up = (hx, hy - 1)
        pos_down = (hx, hy + 1)
        pos_left = (hx - 1, hy)
        pos_right = (hx + 1, hy)

        pos_up_left = (hx - 1, hy - 1)
        pos_up_right = (hx + 1, hy - 1)
        pos_down_left = (hx - 1, hy + 1)
        pos_down_right = (hx + 1, hy + 1)

        obs_up = self.is_safe(pos_up, enemy_body) | self.is_safe(pos_up_left, enemy_body) | self.is_safe(pos_up_right, enemy_body)
        obs_down = self.is_safe(pos_down, enemy_body) | self.is_safe(pos_down_left, enemy_body) | self.is_safe(pos_down_right, enemy_body)
        obs_left = self.is_safe(pos_left, enemy_body) | self.is_safe(pos_up_left, enemy_body) | self.is_safe(pos_down_left, enemy_body)
        obs_right = self.is_safe(pos_right, enemy_body) | self.is_safe(pos_up_right, enemy_body) | self.is_safe(pos_down_right, enemy_body)

        obstacles = (obs_up, obs_down, obs_left, obs_right)

        return (
            dist_enemy_x,
            dist_enemy_y,
            dist_food_x,
            dist_food_y,
            obstacles
        )

    def step(self, actions):
        self.step_count += 1
        s1 = self.snakes[0]
        s2 = self.snakes[1]

        if self.fixed_agent is not None:
            actions[1] = ACTIONS[self.fixed_agent[self.get_state(s1.head, s2.body, self.get_closest_food(s1.head))]]

        for i, a in enumerate(actions):
            if self.snakes[i].alive and a is not None:
                self.snakes[i].set_direction(a)
        next_pos: Dict[Snake, GridPos] = {}

        rewards = [0.0 for _ in self.snakes]
        states = [s.head for s in self.snakes]
        dones = [not s.alive for s in self.snakes]

        next_pos[s1] = self._apply_wrap((s1.get_new_pos()))
        next_pos[s2] = self._apply_wrap((s2.get_new_pos()))

        # Wyjście z granic planszy (samobójstwo)
        for s, pos in list(next_pos.items()):
            if not self.in_bounds(pos):
                s.kill()
                idx = self.snakes.index(s)
                rewards[idx] = SUICIDE_REWARD
                if print_rewards:
                    print(f"s{idx+1} suicide")

        # Zabójstwa
        for s in self.snakes:
            for s2 in self.snakes:
                if s == s2: continue
                if next_pos[s] == next_pos[s2]:
                    s.kill()
                    idx = self.snakes.index(s)
                    rewards[idx] += SUICIDE_REWARD
                    if print_rewards:
                        print(f"s{idx+1} suicide")
                    s2.kill()
                    idx = self.snakes.index(s2)
                    rewards[idx] += SUICIDE_REWARD
                    if print_rewards:
                        print(f"s{idx+1} suicide")
                if next_pos[s2] in s.body:
                    s2.kill()
                    idx = self.snakes.index(s)
                    rewards[idx] += KILL_REWARD
                    if print_rewards:
                        print(f"s{idx+1} kill")
                    idx = self.snakes.index(s2)
                    rewards[idx] += SUICIDE_REWARD
                    if print_rewards:
                        print(f"s{idx+1} suicide")

        #Jedzenie
        for s, pos in list(next_pos.items()):
            if pos in self.food:
                self.food.remove(pos)
                idx = self.snakes.index(s)
                rewards[idx] += FOOD_REWARD
                s.grow = True
                if print_rewards:
                    print(f"s{idx+1} food")
            else:
                s.grow = False

        #Step + przeżycie
        for s in self.snakes:
            idx = self.snakes.index(s)
            s.step(next_pos[s])
            if s.alive:
                rewards[idx] += ALIVE_REWARD
                dones[idx] = False
            else:
                dones[idx] = True

        states[self.snakes.index(s1)] = self.get_state(s1.head, s2.body, self.get_closest_food(s1.head))
        states[self.snakes.index(s2)] = self.get_state(s2.head, s1.body, self.get_closest_food(s2.head))
        self.place_food()

        return states, rewards, dones

    def is_terminal(self, state):
        ex, ey, fx, fy, (u, d, l, r) = state
        if ex == CENTER_CATEGORY and ey == CENTER_CATEGORY:
            return True
        if u == 1 or d == 1 or l == 1 or r == 1:
            return True
        return False

    def get_all_states(self):
        states = []
        for i in range(CATEGORY_SIZE):
            for j in range(CATEGORY_SIZE):
                for k in range(CATEGORY_SIZE):
                    for l in range(CATEGORY_SIZE):
                        for ou in range(2):
                            for od in range(2):
                                for ol in range(2):
                                    for orr in range(2):
                                        states.append((i, j, k, l, (ou, od, ol, orr)))
        return states

    def get_next_states(self, state, action):
        ex, ey, fx, fy, (u, d, l, r) = state
        wall_tuples = []

        # action mapping is intended to be: 0=UP,1=LEFT,2=DOWN,3=RIGHT in this transition model
        if action == 0:
            if fy != CATEGORY_SIZE - 1:
                fy += 1
            wall_tuples.append((u, 0, l, r))
            wall_tuples.append((u, 1, l, r))
        elif action == 1:
            if fx != 0:
                fx -= 1
            wall_tuples.append((u, d, 0, r))
            wall_tuples.append((u, d, 1, r))
        elif action == 2:
            if fy != 0:
                fy -= 1
            wall_tuples.append((0, d, l, r))
            wall_tuples.append((1, d, l, r))
        elif action == 3:
            if fx != CATEGORY_SIZE - 1:
                fx += 1
            wall_tuples.append((u, d, l, 0))
            wall_tuples.append((u, d, l, 1))

        new_states = []

        if ex != 0:
            new_states.append((ex - 1, ey, fx, fy, wall_tuples[0] if wall_tuples else (u, d, l, r)))
        if ex != CATEGORY_SIZE - 1:
            new_states.append((ex + 1, ey, fx, fy, wall_tuples[0] if wall_tuples else (u, d, l, r)))
        if ey != 0:
            new_states.append((ex, ey - 1, fx, fy, wall_tuples[0] if wall_tuples else (u, d, l, r)))
        if ey != CATEGORY_SIZE - 1:
            new_states.append((ex, ey + 1, fx, fy, wall_tuples[0] if wall_tuples else (u, d, l, r)))

        if not new_states:
            # if no neighbor states (shouldn't normally happen), return current state with probability 1
            return {state: 1.0}

        prob = 1.0 / len(new_states)

        return {ns: prob for ns in new_states}

    def get_reward(self, state, action, next_state):
        ex, ey, fx, fy, (u, d, l, r) = state
        nex, ney, nfx, nfy, (nu, nd, nl, nr) = next_state
        if nu == 1 or nd == 1 or nl == 1 or nr == 1:
            return SUICIDE_REWARD
        # if u == 1 and action == 2:
        #     return SUICIDE_REWARD
        # if d == 1 and action == 0:
        #     return SUICIDE_REWARD
        # if l == 1 and action == 1:
        #     return SUICIDE_REWARD
        # if r == 1 and action == 3:
        #     return SUICIDE_REWARD
        if nex == CENTER_CATEGORY and ney == CENTER_CATEGORY:
            return SUICIDE_REWARD
        if nfx == CENTER_CATEGORY and nfy == CENTER_CATEGORY:
            return FOOD_REWARD
        return ALIVE_REWARD

    # def deepcopy(self):
    #     new_env = SnakeEnvironment(width=self.width, height=self.height, max_food=self.max_food, wrap=self.wrap, fixed_agent=self.fixed_agent)
    #     new_env.snakes = self.snakes.copy()
    #     new_env.food = self.food.copy()
    #     return new_env

    def render(self, surface, cell_size: int = 8, show_grid: bool = False, colors: Optional[List[Tuple[int, int, int]]] = None):
        try:
            import pygame
        except Exception:
            return
        w_pix = self.width * cell_size
        h_pix = self.height * cell_size
        surface.fill((0, 0, 0))
        if show_grid:
            grid_color = (20, 20, 20)
            for x in range(0, w_pix, cell_size):
                pygame.draw.line(surface, grid_color, (x, 0), (x, h_pix))
            for y in range(0, h_pix, cell_size):
                pygame.draw.line(surface, grid_color, (0, y), (w_pix, y))
        for fx, fy in self.food:
            rect = pygame.Rect(fx * cell_size, fy * cell_size, cell_size, cell_size)
            pygame.draw.rect(surface, (255, 200, 0), rect)
        default_colors = [(50, 220, 50), (50, 150, 220)]
        if colors:
            default_colors = colors
        for si, s in enumerate(self.snakes):
            color = default_colors[si % len(default_colors)]
            if not s.alive:
                color = (120, 120, 120)
            for i, (bx, by) in enumerate(s.body):
                rect = pygame.Rect(bx * cell_size, by * cell_size, cell_size, cell_size)
                if i == 0:
                    pygame.draw.rect(surface, (255, 50, 50), rect)
                else:
                    pygame.draw.rect(surface, color, rect)

    def __repr__(self):
        return f"SnakeEnvironment({self.width}x{self.height}, snakes={len(self.snakes)}, spawns={len(self.spawn_points)}, food={len(self.food)})"

