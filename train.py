import random
import time
from snake_env import SnakeEnvironment
from value_iteration import ValueIteration
from tqdm import tqdm


env = SnakeEnvironment(render=False)
vi = ValueIteration(env)


num_collect_episodes = 100_000
print("Collecting transitions with random actions...")
for ep in tqdm(range(num_collect_episodes)):
    state = env.reset()
    done = False
    while not done:
        a1 = random.randint(0, 3)
        a2 = random.randint(0, 3)
        action = a1 * 4 + a2
        next_state, reward, done = env.step(a1, a2)
        vi.update_model(state, action, next_state, reward, done)
        state = next_state

print("Running value iteration...")
vi.value_iteration()

vi.save('model/vi.pkl')

print("Saved trained Value Iteration model to 'model/vi.pkl'")

