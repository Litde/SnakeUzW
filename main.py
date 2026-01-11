import pygame
from snake import Snake
from snake_env import ACTIONS, SnakeEnvironment
from value_iteration import load

FPS = 40
cell_size = 8
width, height = 16, 16


optimal_policy, optimal_value = load('model/vi.pkl')

env = SnakeEnvironment(width=width, height=height, max_food=1, wrap=False)

pygame.init()
screen = pygame.display.set_mode((width * cell_size, height * cell_size))
clock = pygame.time.Clock()

death_message = ""
lengths = [0, 0]
scores = [0.0, 0.0]
for i in range(10):
    center_x, center_y = width // 2, height // 2
    env.reset()
    p1 = env.random_empty_cell()
    p2 = env.random_empty_cell()
    env.add_spawn_point(p1)
    env.add_spawn_point(p2)
    s1 = Snake(id=1, initial_position=p1)
    s2 = Snake(id=2, initial_position=p2)
    env.add_snake(s1, prefer_spawn=True)
    env.add_snake(s2, prefer_spawn=True)
    env.place_food()

    running = True
    both_dead = False
    episode_rewards = [0.0, 0.0]
    font = pygame.font.SysFont(None, 24)
    death_timer = 0
    prev_alive = [s.alive for s in env.snakes]

    states = [env.get_state(s1.head, s2.body, env.get_closest_food(s1.head)),
              env.get_state(s2.head, s1.body, env.get_closest_food(s2.head))]
    step = 0
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False

        if not both_dead:
            step += 1
            a1 = optimal_policy[states[0]]
            a2 = optimal_policy[states[1]]
            acts = [ACTIONS[a1], ACTIONS[a2]]
            next_states, rewards, dones = env.step(acts)

            for i, r in enumerate(rewards):
                episode_rewards[i] += r

            for i, s in enumerate(env.snakes):
                if prev_alive[i] and not s.alive:
                    death_message = f"Snake {s.id} died"
                    idx = env.snakes.index(s)
                    lengths[idx] += len(s.body)
                    scores[idx] += episode_rewards[idx]
                    death_timer = 50
            prev_alive = [s.alive for s in env.snakes]
            states = next_states.copy()
            if all(not s.alive for s in env.snakes):
                both_dead = True
                death_message = 'Both snakes died. Press ESC to exit'
                death_timer = -1
                # print(step)
                # running = False

        if death_timer > 0:
            death_timer -= 1

        env.render(screen, cell_size=cell_size, show_grid=False)

        t_surface = font.render(
            f"Step: {env.step_count}  R1: {episode_rewards[0]:.1f}  R2: {episode_rewards[1]:.1f}",
            True, (255, 255, 255))
        screen.blit(t_surface, (5, 5))

        if death_timer != 0 and death_message:
            dm = font.render(death_message, True, (255, 200, 50))
            screen.blit(dm, (5, 30))

        pygame.display.flip()
        clock.tick(FPS)

pygame.quit()