try:
    import pygame
except Exception:
    pygame = None

FPS = 40


def main():
    from snake_env import SnakeEnvironment
    from snake import Snake, DIRECTIONS

    if pygame is None:
        print("pygame is not installed. Install with: pip install pygame")
        return

    cell_size = 8
    width, height = 64, 64
    env = SnakeEnvironment(width=width, height=height, max_food=20, wrap=False, seed=1)

    center_x, center_y = width // 2, height // 2
    env.add_spawn_point((center_x - 3, center_y))
    env.add_spawn_point((center_x + 3, center_y))

    s1 = Snake(id=1, initial_position=(center_x - 3, center_y))
    s2 = Snake(id=2, initial_position=(center_x + 3, center_y))
    env.add_snake(s1, prefer_spawn=True)
    env.add_snake(s2, prefer_spawn=True)

    env.place_food(10)

    pygame.init()
    screen = pygame.display.set_mode((width * cell_size, height * cell_size))
    clock = pygame.time.Clock()

    running = True
    total_rewards = [0.0, 0.0]
    kills_count = [0, 0]
    deaths_count = [0, 0]
    font = pygame.font.SysFont(None, 24)

    actions = [None, None]

    death_message = ""
    death_timer = 0
    prev_alive = [s.alive for s in env.snakes]
    both_dead = False

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                if not both_dead:
                    if event.key == pygame.K_UP:
                        s1.set_direction(DIRECTIONS['UP'])
                    elif event.key == pygame.K_DOWN:
                        s1.set_direction(DIRECTIONS['DOWN'])
                    elif event.key == pygame.K_LEFT:
                        s1.set_direction(DIRECTIONS['LEFT'])
                    elif event.key == pygame.K_RIGHT:
                        s1.set_direction(DIRECTIONS['RIGHT'])

        if not both_dead:
            for i, s in enumerate(env.snakes):
                if not s.alive:
                    actions[i] = None
                    continue
                choices = list(DIRECTIONS.values())
                dx, dy = s.direction
                rev = (-dx, -dy)
                if rev in choices and len(s.body) > 1:
                    choices.remove(rev)
                actions[i] = env.rng.choice(choices)

            obs, rewards, dones, info = env.step(actions)
            for i, r in enumerate(rewards):
                total_rewards[i] += r
                if r >= 15.0:
                    kills_count[i] += 1
                if r <= -10.0:
                    deaths_count[i] += 1

            for i, s in enumerate(env.snakes):
                if prev_alive[i] and not s.alive:
                    death_message = f"Snake {s.id} died"
                    death_timer = 50
            prev_alive = [s.alive for s in env.snakes]

            if all(not s.alive for s in env.snakes):
                both_dead = True
                death_message = 'Both snakes died. Press ESC to exit'
                death_timer = -1

        if death_timer > 0:
            death_timer -= 1

        env.render(screen, cell_size=cell_size, show_grid=False)

        t_surface = font.render(f"Step: {env.step_count}  R1: {total_rewards[0]:.1f}  R2: {total_rewards[1]:.1f}", True, (255, 255, 255))
        screen.blit(t_surface, (5, 5))

        if death_timer != 0 and death_message:
            dm = font.render(death_message, True, (255, 200, 50))
            screen.blit(dm, (5, 30))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()

    print("=== Final statistics ===")
    for i, s in enumerate(env.snakes):
        print(f"Snake {s.id}: alive={s.alive}, length={len(s.body)}, total_reward={total_rewards[i]:.2f}, kills={kills_count[i]}, deaths={deaths_count[i]}")


if __name__ == '__main__':
    main()