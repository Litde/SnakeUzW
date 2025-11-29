import sys
import time

MODEL1_PATH = 'model/snake1.pkl'
MODEL2_PATH = 'model/snake2.pkl'
RENDER = True
WIDTH = 32
HEIGHT = 32
CELL_SIZE = 8
FPS = 30
NUM_GAMES = 10

try:
    from agent import SarsaLambdaAgent
except Exception as e:
    print("Nie można zaimportować SarsaLambdaAgent z `agent.py`:", e)
    sys.exit(1)

try:
    from snake_env import SnakeEnvironment
except Exception as e:
    print("Nie można zaimportować SnakeEnvironment z `snake_env.py`:", e)
    sys.exit(1)

ag1 = SarsaLambdaAgent()
ag2 = SarsaLambdaAgent()
try:
    ag1.load(MODEL1_PATH)
    ag2.load(MODEL2_PATH)
except Exception as e:
    print("Błąd wczytywania modeli:", e)
    sys.exit(1)

ag1.epsilon = 0.0
ag2.epsilon = 0.0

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
        action1, action2 = next_a1, next_a2
        if RENDER:
            time.sleep(1.0 / max(1, env.fps))

    ag1.reset_traces()
    ag2.reset_traces()

    s1 = getattr(env, 'snake1', None)
    s2 = getattr(env, 'snake2', None)

    len1 = len(s1.body) if s1 else 0
    len2 = len(s2.body) if s2 else 0

    print(f"Steps: {step}")
    print(f"Total reward snake1: {total_r1:.2f}")
    print(f"Total reward snake2: {total_r2:.2f}")
    print(f"Snake1: alive={s1.alive if s1 else False}, length={len1}")
    print(f"Snake2: alive={s2.alive if s2 else False}, length={len2}")

    all_steps.append(step)
    all_r1.append(total_r1)
    all_r2.append(total_r2)
    all_len1.append(len1)
    all_len2.append(len2)

print("\n=== Overall Summary ===")
print(f"Avg steps: {sum(all_steps)/NUM_GAMES:.1f}")
print(f"Avg reward snake1: {sum(all_r1)/NUM_GAMES:.2f}")
print(f"Avg reward snake2: {sum(all_r2)/NUM_GAMES:.2f}")
print(f"Avg length snake1: {sum(all_len1)/NUM_GAMES:.1f}")
print(f"Avg length snake2: {sum(all_len2)/NUM_GAMES:.1f}")
