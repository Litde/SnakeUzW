import time
from snake_env import SnakeEnvironment
from value_iteration import ValueIteration

env = SnakeEnvironment()
vi = ValueIteration(env)

vi.load('model/vi.pkl')
print("Loaded trained Value Iteration model from 'model/vi.pkl'")
print(len(vi.Q))


env.enable_render()
num_test_episodes = 20
total_rewards = []
total_lengths = []
print("Evaluating with graphical representation...")
for ep in range(num_test_episodes):
    state = env.reset()
    done = False
    ep_reward = 0
    steps = 0
    while not done:
        a1, a2 = vi.choose_action(state)
        next_state, reward, done = env.step(a1, a2)
        ep_reward += reward[0] + reward[1]
        state = next_state
        steps += 1
        time.sleep(1.0 / max(1, env.fps))
    total_rewards.append(ep_reward)
    avg_length = (len(env.snake1.body) + len(env.snake2.body)) / 2
    total_lengths.append(avg_length)
    print(f"Episode {ep+1}: Reward {ep_reward:.2f}, Steps {steps}")

avg_reward = sum(total_rewards) / num_test_episodes
avg_length = sum(total_lengths) / num_test_episodes
print(f"Average reward over {num_test_episodes} test episodes: {avg_reward:.2f}")
print(f"Average snake length over {num_test_episodes} test episodes: {avg_length:.2f}")
