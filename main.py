import sys
import time

MODEL1_PATH = 'model/snake1.pkl'
MODEL2_PATH = 'model/snake2.pkl'
RENDER = True
WIDTH = 32
HEIGHT = 32
CELL_SIZE = 8
FPS = 20
NUM_GAMES = 10

try:
    from agent import SarsaLambdaAgentFA
except Exception as e:
    print("Cannot import SarsaLambdaAgentFA from `agent.py`:", e)
    sys.exit(1)

try:
    from snake_env import SnakeEnvironment
except Exception as e:
    print("Cannot import SnakeEnvironment from `snake_env.py`:", e)
    sys.exit(1)

ag1 = SarsaLambdaAgentFA()
ag2 = SarsaLambdaAgentFA()

try:
    ag1.load(MODEL1_PATH)
    ag2.load(MODEL2_PATH)
except Exception as e:
    print("Error loading models:", e)
    sys.exit(1)

ag1.set_eval_mode()
ag2.set_eval_mode()

env = SnakeEnvironment(width=WIDTH, height=HEIGHT, render=RENDER, cell_size=CELL_SIZE, fps=FPS)

all_steps = []
all_r1 = []
all_r2 = []
all_len1 = []
all_len2 = []

for game in range(NUM_GAMES):
    print(f"\n=== Game {game+1} ===")
    state1, state2 = env.reset()

    action1 = ag1.choose_action(state1)
    action2 = ag2.choose_action(state2)

    done = False
    total_r1 = 0.0
    total_r2 = 0.0
    step = 0

    while not done:
        (next_state1, next_state2), (r1, r2), done = env.step(action1, action2)
        total_r1 += r1
        total_r2 += r2
        step += 1
        next_a1 = ag1.choose_action(next_state1)
        next_a2 = ag2.choose_action(next_state2)
        # Update agents online during testing
        ag1.update_if_enabled(state1, action1, r1, next_state1, next_a1)
        ag2.update_if_enabled(state2, action2, r2, next_state2, next_a2)
        action1, action2 = next_a1, next_a2
        state1, state2 = next_state1, next_state2
        if RENDER:
            time.sleep(0.01)

    ag1.reset_traces()
    ag2.reset_traces()

    s1 = getattr(env, 'snake1', None)
    s2 = getattr(env, 'snake2', None)

    len1 = len(s1.body) if s1 else 0
    len2 = len(s2.body) if s2 else 0

    print(f"Steps: {step}")
    print(f"Total reward snake 1: {total_r1:.2f}")
    print(f"Total reward snake 2: {total_r2:.2f}")
    print(f"Snake 1: alive={s1.alive if s1 else False}, length={len1}")
    print(f"Snake 2: alive={s2.alive if s2 else False}, length={len2}")

    all_steps.append(step)
    all_r1.append(total_r1)
    all_r2.append(total_r2)
    all_len1.append(len1)
    all_len2.append(len2)

print("\n=== Overall summary ===")
print(f"Average number of steps: {sum(all_steps)/NUM_GAMES:.1f}")
print(f"Average reward snake 1: {sum(all_r1)/NUM_GAMES:.2f}")
print(f"Average reward snake 2: {sum(all_r2)/NUM_GAMES:.2f}")
print(f"Average length snake 1: {sum(all_len1)/NUM_GAMES:.1f}")
print(f"Average length snake 2: {sum(all_len2)/NUM_GAMES:.1f}")
avg_len_both = (sum(all_len1) + sum(all_len2)) / (2 * NUM_GAMES)
print(f"Average length (both snakes): {avg_len_both:.1f}")
