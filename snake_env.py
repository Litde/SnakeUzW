import pygame
import random
from snake import Snake, DIRECTIONS
from typing import Tuple, List


class SnakeEnvironment:
    def __init__(self, width=16, height=16, render=True, cell_size=8, fps=60):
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

        # track previous distance to food for each snake
        self.prev_dist1 = None
        self.prev_dist2 = None

        self.reset()

    def reset(self):
        margin = 4
        min_sep = 8
        while True:
            s1_pos = (random.randint(margin, self.width - margin - 1), random.randint(margin, self.height - margin - 1))
            s2_pos = (random.randint(margin, self.width - margin - 1), random.randint(margin, self.height - margin - 1))
            if s1_pos != s2_pos and (abs(s1_pos[0] - s2_pos[0]) + abs(s1_pos[1] - s2_pos[1])) >= min_sep:
                break
        self.snake1 = Snake(id=1, initial_position=s1_pos, initial_length=3, direction=DIRECTIONS["RIGHT"])
        self.snake2 = Snake(id=2, initial_position=s2_pos, initial_length=3, direction=DIRECTIONS["LEFT"])
        self.food = self._random_empty_cell()
        self.done = False
        # initialize distances for shaped reward using current heads
        self.prev_dist1 = self._manhattan(self.snake1.head, self.food)
        self.prev_dist2 = self._manhattan(self.snake2.head, self.food)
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

        # Precompute occupied set once
        occupied = self.snake1.occupies() | self.snake2.occupies()

        def dist_in_dir(start_x, start_y, dir_dx, dir_dy):
            d = 0
            cx, cy = start_x, start_y
            while 0 <= cx < self.width and 0 <= cy < self.height:
                cx += dir_dx
                cy += dir_dy
                d += 1
                if (cx, cy) in occupied:
                    return d
            return d  # distance to wall if no obstacle

        front_dist = dist_in_dir(x, y, dx, dy)
        left_dist = dist_in_dir(x, y, dy, -dx)
        right_dist = dist_in_dir(x, y, -dy, dx)
        # back_dist = dist_in_dir(x, y, -dx, -dy)  # Removed back distance

        # Normalize by grid size
        norm = self.width + self.height
        return front_dist / norm, left_dist / norm, right_dist / norm  # Removed back_dist / norm

    def _state_for(self, me, other):
        ax, ay = me.head
        bx, by = other.head
        fx, fy = self.food

        dx_food = fx - ax
        dy_food = fy - ay

        dx_enemy = bx - ax
        dy_enemy = by - ay

        def bin(v):
            if v < -20: return -2
            if v < 0: return -1
            if v == 0: return 0
            if v <= 20: return 1
            return 2

        front, left, right = self._danger(me.head, me.direction)  # Removed back danger

        normalized_dist_food = self._manhattan(me.head, self.food) / (self.width + self.height)

        # Encode direction as one-hot
        dir_map = {DIRECTIONS['UP']: 0, DIRECTIONS['RIGHT']: 1, DIRECTIONS['DOWN']: 2, DIRECTIONS['LEFT']: 3}
        dir_index = dir_map.get(me.direction, 0)
        one_hot_dir = [1 if i == dir_index else 0 for i in range(4)]

        return (
            bin(dx_food),
            bin(dy_food),
            bin(dx_enemy),
            bin(dy_enemy),
            front,
            left,
            right,
        ) + (
            normalized_dist_food,
        ) + tuple(one_hot_dir)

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

        r1 = 0.0
        r2 = 0.0

        # collisions with walls
        if not self._in_bounds(new_head1):
            self.snake1.kill()
            r1 -= 3.0
            self.done = True

        if not self._in_bounds(new_head2):
            self.snake2.kill()
            r2 -= 3.0
            self.done = True

        # head-on collision
        if new_head1 == new_head2:
            self.snake1.kill()
            self.snake2.kill()
            r1 -= 3.0
            r2 -= 3.0
            self.done = True
        else:
            # collisions with other snake's body
            if new_head1 in self.snake2.occupies():
                self.snake1.kill()
                r1 -= 3.0
                self.done = True
            if new_head2 in self.snake1.occupies():
                self.snake2.kill()
                r2 -= 3.0
                self.done = True

        grow1 = (new_head1 == self.food) and self.snake1.alive
        grow2 = (new_head2 == self.food) and self.snake2.alive and not grow1

        if grow1:
            r1 += 10.0
        if grow2:
            r2 += 10.0

        if self.snake1.alive:
            self.snake1.step(grow=grow1)
        if self.snake2.alive:
            self.snake2.step(grow=grow2)

        if grow1 or grow2:
            self.food = self._random_empty_cell()

        # small step penalty + distance-based shaping using *new* heads
        if not self.done:
            new_dist1 = self._manhattan(self.snake1.head, self.food)
            new_dist2 = self._manhattan(self.snake2.head, self.food)

            # living bonus
            r1 += 0.2
            r2 += 0.2

            # reward moving closer to food, punish moving away
            if self.prev_dist1 is not None:
                r1 += 0.2 * (self.prev_dist1 - new_dist1)
            if self.prev_dist2 is not None:
                r2 += 0.2 * (self.prev_dist2 - new_dist2)

            self.prev_dist1 = new_dist1
            self.prev_dist2 = new_dist2
        else:
            # on terminal step, reset distance trackers for next episode
            self.prev_dist1 = None
            self.prev_dist2 = None

        if self.render_enabled:
            self.render()

        return self.get_state(), (r1, r2), self.done

    def _manhattan(self, a, b):
        ax, ay = a
        bx, by = b
        return abs(ax - bx) + abs(ay - by)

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

    def copy_state_to(self, target_env):
        """Helper method to copy state to another environment instance."""
        from snake import Snake

        target_env.snake1 = Snake(id=1, initial_position=self.snake1.head, initial_length=1)
        target_env.snake1.body = list(self.snake1.body)
        target_env.snake1.direction = self.snake1.direction
        target_env.snake1.alive = self.snake1.alive

        target_env.snake2 = Snake(id=2, initial_position=self.snake2.head, initial_length=1)
        target_env.snake2.body = list(self.snake2.body)
        target_env.snake2.direction = self.snake2.direction
        target_env.snake2.alive = self.snake2.alive

        target_env.food = self.food
        target_env.done = self.done
        target_env.prev_dist1 = self.prev_dist1
        target_env.prev_dist2 = self.prev_dist2

    # Optional helper to query a transition without changing env (useful for planning)
    def peek_step(self, action1, action2):
        if self.done:
            return self.get_state(), (0, 0), True

        snake1_body = list(self.snake1.body)
        snake2_body = list(self.snake2.body)
        snake1_dir = self.snake1.direction
        snake2_dir = self.snake2.direction
        snake1_alive = self.snake1.alive
        snake2_alive = self.snake2.alive
        food = self.food
        done = self.done

        state, reward, done_flag = self.step(action1, action2)

        self.snake1.body = snake1_body
        self.snake2.body = snake2_body
        self.snake1.direction = snake1_dir
        self.snake2.direction = snake2_dir
        self.snake1.alive = snake1_alive
        self.snake2.alive = snake2_alive
        self.food = food
        self.done = done

        return state, reward, done_flag
