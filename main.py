import sys
import time

MODEL1_PATH = 'model/mcts_snake1.pkl'
MODEL2_PATH = 'model/mcts_snake2.pkl'
RENDER = True
WIDTH = 16
HEIGHT = 16
CELL_SIZE = 16
FPS = 10
NUM_GAMES = 5
SIMULATIONS = 100  # Reasonable for evaluation

try:
    from mcts_agent import MCTSAgent
except Exception as e:
    print("Cannot import MCTSAgent from `mcts_agent.py`:", e)
    sys.exit(1)

try:
    from snake_env import SnakeEnvironment
except Exception as e:
    print("Cannot import SnakeEnvironment from `snake_env.py`:", e)
    sys.exit(1)

# Create environment first
env = SnakeEnvironment(width=WIDTH, height=HEIGHT, render=RENDER, cell_size=CELL_SIZE, fps=FPS)

# Create MCTS agents with environment reference and snake IDs
ag1 = MCTSAgent(simulations=SIMULATIONS, max_depth=15, c_param=1.41, gamma=0.95, env=env, snake_id=1)
ag2 = MCTSAgent(simulations=SIMULATIONS, max_depth=15, c_param=1.41, gamma=0.95, env=env, snake_id=2)

try:
    ag1.load(MODEL1_PATH)
    ag2.load(MODEL2_PATH)
    print("Models loaded successfully!")
except Exception as e:
    print(f"Could not load models (will use default parameters): {e}")

ag1.set_eval_mode()
ag2.set_eval_mode()

all_steps = []
all_r1 = []
all_r2 = []
all_len1 = []
all_len2 = []

for game in range(NUM_GAMES):
    print(f"\n=== Game {game+1}/{NUM_GAMES} ===")
    state1, state2 = env.reset()

    done = False
    total_r1 = 0.0
    total_r2 = 0.0
    step = 0

    while not done:
        # MCTS agents now work with just state (like SARSA)
        action1 = ag1.choose_action(state1)
        action2 = ag2.choose_action(state2)

        (next_state1, next_state2), (r1, r2), done = env.step(action1, action2)

        total_r1 += r1
        total_r2 += r2
        step += 1

        state1, state2 = next_state1, next_state2

        if RENDER:
            time.sleep(0.05)

        # Prevent infinite games
        if step > 1000:
            done = True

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

print("\n=== Overall Summary ===")
print(f"Average number of steps: {sum(all_steps)/NUM_GAMES:.1f}")
print(f"Average reward snake 1: {sum(all_r1)/NUM_GAMES:.2f}")
print(f"Average reward snake 2: {sum(all_r2)/NUM_GAMES:.2f}")
print(f"Average length snake 1: {sum(all_len1)/NUM_GAMES:.1f}")
print(f"Average length snake 2: {sum(all_len2)/NUM_GAMES:.1f}")
avg_len_both = (sum(all_len1) + sum(all_len2)) / (2 * NUM_GAMES)
print(f"Average length (both snakes): {avg_len_both:.1f}")
