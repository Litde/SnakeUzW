from typing import List, Tuple

Direction = Tuple[int, int]

DIRECTIONS = {
    'UP': (0, -1),
    'DOWN': (0, 1),
    'LEFT': (-1, 0),
    'RIGHT': (1, 0),
}

class Snake:
    def __init__(self, id: int = 0, initial_position=(0, 0), initial_length: int = 3, direction: Direction = DIRECTIONS['RIGHT']):
        self.id = id
        self.direction = direction
        self.alive = True
        dx, dy = direction
        self.body: List[Tuple[int, int]] = []
        x0, y0 = initial_position
        self.grow = False
        for i in range(initial_length):
            self.body.append((x0 - i * dx, y0 - i * dy))

    @property
    def head(self):
        return self.body[0]

    def occupies(self):
        return self.body

    def get_new_pos(self):
        if not self.alive:
            return self.head
        dx, dy = self.direction
        hx, hy = self.head
        return hx + dx, hy + dy

    def set_direction(self, new_dir: Direction):
        ndx, ndy = new_dir
        dx, dy = self.direction
        if (ndx == -dx and ndy == -dy) and len(self.body) > 1:
            return
        self.direction = new_dir

    def step(self, new_pos):
        # if not self.alive:
        #     return self.head
        # dx, dy = self.direction
        # hx, hy = self.head
        moved = True
        if new_pos == self.head:
            moved = False
        new_head = new_pos
        self.body.insert(0, new_head)
        if not self.grow and moved:
            self.body.pop()
        return new_head

    def kill(self):
        self.alive = False

    def __repr__(self):
        return f"Snake(id={self.id}, head={self.head}, len={len(self.body)}, alive={self.alive})"