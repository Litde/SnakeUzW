import pygame
import random
from snake import Snake, DIRECTIONS
from typing import Tuple, List


class SnakeEnvironment:
    def __init__(self, width=20, height=20, render=True, cell_size=8, fps=60):
        self.width = width
        self.height = height
        self.render_enabled = render
        self.cell_size = cell_size
        self.fps = fps

        if render:
            pygame.init()
            self.screen = pygame.display.set_mode((width * cell_size, height * cell_size))
            self.clock = pygame.time.Clock()
            pygame.display.set_caption("Two-Snake SARSA Environment")

        self.reset()

    def enable_render(self):
        if not self.render_enabled:
            pygame.init()
            self.screen = pygame.display.set_mode((self.width * self.cell_size, self.height * self.cell_size))
            self.clock = pygame.time.Clock()
            pygame.display.set_caption("Two-Snake SARSA Environment")
            self.render_enabled = True

    def reset(self):
        margin = 8
        min_sep = 6
        while True:
            s1_pos = (random.randint(margin, self.width - margin - 1), random.randint(margin, self.height - margin - 1))
            s2_pos = (random.randint(margin, self.width - margin - 1), random.randint(margin, self.height - margin - 1))
            if s1_pos != s2_pos and (abs(s1_pos[0] - s2_pos[0]) + abs(s1_pos[1] - s2_pos[1])) >= min_sep:
                break
        self.snake1 = Snake(id=1, initial_position=s1_pos, initial_length=3, direction=DIRECTIONS["RIGHT"])
        self.snake2 = Snake(id=2, initial_position=s2_pos, initial_length=3, direction=DIRECTIONS["LEFT"])
        self.food = self._random_empty_cell()
        self.done = False
        return self.get_state()

    def _random_empty_cell(self):
        occupied = self.snake1.occupies() | self.snake2.occupies()
        while True:
            p = (random.randint(0, self.width - 1), random.randint(0, self.height - 1))
            if p not in occupied:
                return p

    def _action_to_dir(self, action):
        if action == 0: return DIRECTIONS["UP"]
        if action == 1: return DIRECTIONS["RIGHT"]
        if action == 2: return DIRECTIONS["DOWN"]
        if action == 3: return DIRECTIONS["LEFT"]

    def _danger(self, head, direction):
        x, y = head
        dx, dy = direction

        front = (x + dx, y + dy)
        left  = (x + dy, y - dx)
        right = (x - dy, y + dx)

        def blocked(pos):
            px, py = pos
            if px < 0 or px >= self.width: return 1
            if py < 0 or py >= self.height: return 1
            if pos in self.snake1.occupies(): return 1
            if pos in self.snake2.occupies(): return 1
            return 0

        return blocked(front), blocked(left), blocked(right)

    def _state_for(self, me, other):
        ax, ay = me.head
        bx, by = other.head
        fx, fy = self.food

        dx_food = fx - ax
        dy_food = fy - ay

        dx_enemy = bx - ax
        dy_enemy = by - ay

        def bin(v):
            if v < -5: return -2
            if v < 0: return -1
            if v == 0: return 0
            if v <= 5: return 1
            return 2

        front, left, right = self._danger(me.head, me.direction)

        return (
            bin(dx_food),
            bin(dy_food),
            bin(dx_enemy),
            bin(dy_enemy),
            front,
            left,
            right,
        )

    def get_state(self):
        return self._state_for(self.snake1, self.snake2), self._state_for(self.snake2, self.snake1)

    def step(self, action1, action2) -> Tuple[Tuple, Tuple[int, int], bool]:
        if self.done:
            return self.get_state(), (0, 0), True

        self.snake1.set_direction(self._action_to_dir(action1))
        self.snake2.set_direction(self._action_to_dir(action2))

        hx1, hy1 = self.snake1.head
        dx1, dy1 = self.snake1.direction
        new_head1 = (hx1 + dx1, hy1 + dy1)

        hx2, hy2 = self.snake2.head
        dx2, dy2 = self.snake2.direction
        new_head2 = (hx2 + dx2, hy2 + dy2)

        r1 = 0
        r2 = 0

        if not self._in_bounds(new_head1):
            self.snake1.kill()
            r1 = -1
            self.done = True

        if not self._in_bounds(new_head2):
            self.snake2.kill()
            r2 = -1
            self.done = True

        if new_head1 == new_head2:
            self.snake1.kill()
            self.snake2.kill()
            r1 = r2 = -1
            self.done = True
        else:
            if new_head1 in self.snake2.occupies():
                self.snake1.kill()
                r1 = -2
                self.done = True
            if new_head2 in self.snake1.occupies():
                self.snake2.kill()
                r2 = -2
                self.done = True

        grow1 = (new_head1 == self.food) and self.snake1.alive
        grow2 = (new_head2 == self.food) and self.snake2.alive and not grow1

        if grow1:
            r1 += 1
        if grow2:
            r2 += 1

        if self.snake1.alive:
            self.snake1.step(grow=grow1)
        if self.snake2.alive:
            self.snake2.step(grow=grow2)

        if grow1 or grow2:
            self.food = self._random_empty_cell()

        if not self.done:
            r1 -= 0.005
            r2 -= 0.005

        if self.render_enabled:
            self.render()

        return self.get_state(), (r1, r2), self.done

    def peek_step(self, action1, action2) -> Tuple[Tuple, Tuple[int, int], bool]:
        if self.done:
            return self.get_state(), (0, 0), True

        # Save current state
        saved_snake1_body = self.snake1.body.copy()
        saved_snake1_direction = self.snake1.direction
        saved_snake1_alive = self.snake1.alive
        saved_snake2_body = self.snake2.body.copy()
        saved_snake2_direction = self.snake2.direction
        saved_snake2_alive = self.snake2.alive
        saved_food = self.food
        saved_done = self.done
        render_was = self.render_enabled

        # Perform step without rendering
        self.render_enabled = False
        next_state, r, done = self.step(action1, action2)
        self.render_enabled = render_was

        # Restore state
        self.snake1.body = saved_snake1_body
        self.snake1.direction = saved_snake1_direction
        self.snake1.alive = saved_snake1_alive
        self.snake2.body = saved_snake2_body
        self.snake2.direction = saved_snake2_direction
        self.snake2.alive = saved_snake2_alive
        self.food = saved_food
        self.done = saved_done

        return next_state, r, done

    def _in_bounds(self, pos):
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

    def render(self):
        if not self.render_enabled:
            return

        self.screen.fill((30, 30, 30))

        fx, fy = self.food
        pygame.draw.rect(
            self.screen, (255, 50, 50),
            (fx * self.cell_size, fy * self.cell_size, self.cell_size, self.cell_size)
        )

        for i, (x, y) in enumerate(self.snake1.body):
            color = (50, 200, 255) if i > 0 else (255, 255, 255)
            pygame.draw.rect(
                self.screen, color,
                (x * self.cell_size, y * self.cell_size, self.cell_size, self.cell_size)
            )

        for i, (x, y) in enumerate(self.snake2.body):
            color = (255, 200, 50) if i > 0 else (255, 255, 255)
            pygame.draw.rect(
                self.screen, color,
                (x * self.cell_size, y * self.cell_size, self.cell_size, self.cell_size)
            )

        pygame.display.flip()
        self.clock.tick(self.fps)
