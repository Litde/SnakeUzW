import random
from typing import List, Tuple, Optional, Sequence, Dict
from snake import Snake

GridPos = Tuple[int, int]


class SnakeEnvironment:
    def __init__(self, width: int = 64, height: int = 64, max_food: int = 10, wrap: bool = False, seed: Optional[int] = None):
        self.width = width
        self.height = height
        self.snakes: List[Snake] = []
        self.spawn_points: List[GridPos] = []
        self.food: set[GridPos] = set()
        self.max_food = max_food
        self.wrap = wrap
        self.suicide_penalty = -10.0
        self.step_count = 0
        self.max_steps = 10000
        self.rng = random.Random(seed)

    def seed(self, s: Optional[int]):
        self.rng.seed(s)

    def in_bounds(self, pos: GridPos) -> bool:
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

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

    def random_empty_cell(self) -> Optional[GridPos]:
        attempts = 200
        occupied = set()
        for s in self.snakes:
            occupied |= s.occupies()
        occupied |= set(self.spawn_points)
        occupied |= self.food
        for _ in range(attempts):
            p = (self.rng.randrange(self.width), self.rng.randrange(self.height))
            if p not in occupied:
                return p
        for y in range(self.height):
            for x in range(self.width):
                if (x, y) not in occupied:
                    return (x, y)
        return None

    def place_food(self, count: int = 1):
        for _ in range(count):
            if len(self.food) >= self.max_food:
                break
            p = self.random_empty_cell()
            if p is None:
                break
            self.food.add(p)

    def add_snake(self, snake: Snake, prefer_spawn: bool = True) -> bool:
        if len(self.snakes) >= 2:
            return False
        occupied = set()
        for s in self.snakes:
            occupied |= s.occupies()
        occupied |= set(self.spawn_points)
        occupied |= self.food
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

    def step(self, actions: Optional[Sequence[Optional[Tuple[int, int]]]] = None) -> Tuple[List[Dict], List[float], List[bool], Dict]:
        self.step_count += 1
        if actions:
            for i, a in enumerate(actions):
                if i < len(self.snakes) and self.snakes[i].alive and a is not None:
                    self.snakes[i].set_direction(a)
        next_pos: Dict[Snake, GridPos] = {}
        for s in self.snakes:
            if not s.alive:
                continue
            hx, hy = s.head
            dx, dy = s.direction
            nx, ny = hx + dx, hy + dy
            nx, ny = self._apply_wrap((nx, ny))
            next_pos[s] = (nx, ny)
        n = len(self.snakes)
        rewards = [0.0 for _ in self.snakes]
        dones = [not s.alive for s in self.snakes]
        kill_events = [False] * n
        suicide_events = [False] * n
        eat_events = [False] * n
        for s, pos in list(next_pos.items()):
            if not self.wrap and not self.in_bounds(pos):
                s.kill()
                idx = self.snakes.index(s)
                rewards[idx] = 0.0
                dones[idx] = True
                del next_pos[s]
        pos_to_snakes: Dict[GridPos, List[Snake]] = {}
        for s, pos in next_pos.items():
            pos_to_snakes.setdefault(pos, []).append(s)
        for pos, snakes in pos_to_snakes.items():
            if len(snakes) > 1:
                for s in snakes:
                    s.kill()
                    idx = self.snakes.index(s)
                    rewards[idx] = 0.0
                    dones[idx] = True
                    if s in next_pos:
                        del next_pos[s]
        snakes_list = list(next_pos.items())
        for i in range(len(snakes_list)):
            s1, p1 = snakes_list[i]
            for j in range(i + 1, len(snakes_list)):
                s2, p2 = snakes_list[j]
                if p1 == s2.head and p2 == s1.head:
                    s1.kill()
                    s2.kill()
                    idx1 = self.snakes.index(s1)
                    idx2 = self.snakes.index(s2)
                    rewards[idx1] = 0.0
                    rewards[idx2] = 0.0
                    dones[idx1] = True
                    dones[idx2] = True
                    if s1 in next_pos:
                        del next_pos[s1]
                    if s2 in next_pos:
                        del next_pos[s2]
        occupied_cells = set()
        for other in self.snakes:
            occupied_cells |= set(other.body)
        for s, pos in list(next_pos.items()):
            for other in self.snakes:
                if other is s:
                    if pos in other.body[1:]:
                        s.kill()
                        idx = self.snakes.index(s)
                        rewards[idx] = self.suicide_penalty
                        suicide_events[idx] = True
                        dones[idx] = True
                        if s in next_pos:
                            del next_pos[s]
                        break
                else:
                    if pos in other.occupies():
                        s.kill()
                        idx = self.snakes.index(s)
                        rewards[idx] = 0.0
                        dones[idx] = True
                        try:
                            owner_idx = self.snakes.index(other)
                            # only award kill if owner is alive and did not commit suicide
                            if other.alive and not suicide_events[owner_idx]:
                                rewards[owner_idx] += 15.0
                                kill_events[owner_idx] = True
                        except ValueError:
                            pass
                        if s in next_pos:
                            del next_pos[s]
                        break
        eaters: List[Snake] = []
        for s, pos in list(next_pos.items()):
            if pos in self.food:
                eaters.append(s)
                self.food.remove(pos)
                idx = self.snakes.index(s)
                rewards[idx] += 10.0
                eat_events[idx] = True
        for s in self.snakes:
            if s.alive:
                grow = (s in eaters)
                s.step(grow=grow)
                idx = self.snakes.index(s)
                rewards[idx] += 0.1
                dones[idx] = not s.alive
        self.place_food(self.max_food - len(self.food))
        observations = [{'head': s.head, 'body': list(s.body), 'alive': s.alive} for s in self.snakes]
        info = {'step': self.step_count, 'food': list(self.food), 'kill_events': kill_events, 'suicide_events': suicide_events, 'eat_events': eat_events}
        return observations, rewards, dones, info

    def get_state(self):
        return {
            'snakes': [s.body for s in self.snakes],
            'spawn_points': list(self.spawn_points),
            'food': list(self.food),
            'size': (self.width, self.height),
        }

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
