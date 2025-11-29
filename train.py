from snake_env import SnakeEnvironment
from agent import SarsaLambdaAgent
import time
from tqdm import tqdm


def train_sarsa_lambda(
    episodes=5000,
    render_every=0
):

    env = SnakeEnvironment()
    agent1 = SarsaLambdaAgent()
    agent2 = SarsaLambdaAgent()
    rewards_history = []
    for episode in tqdm(range(episodes), desc="Training Episodes", unit="epizodes"):

        epsilon = max(0.01, 1.0 - episode / episodes)
        agent1.epsilon = epsilon
        agent2.epsilon = epsilon

        if render_every and episode % render_every == 0:
            env.render_enabled = True
        else:
            env.render_enabled = False

        state1, state2 = env.reset()

        action1 = agent1.choose_action(state1)
        action2 = agent2.choose_action(state2)

        done = False
        total_r1 = 0
        total_r2 = 0

        while not done:
            (next_state1, next_state2), (r1, r2), done = env.step(action1, action2)

            next_a1 = agent1.choose_action(next_state1)
            next_a2 = agent2.choose_action(next_state2)

            agent1.update(state1, action1, r1, next_state1, next_a1)
            agent2.update(state2, action2, r2, next_state2, next_a2)

            state1 = next_state1
            state2 = next_state2
            action1 = next_a1
            action2 = next_a2

            total_r1 += r1
            total_r2 += r2

            if env.render_enabled:
                time.sleep(0.05)

        agent1.reset_traces()
        agent2.reset_traces()
        rewards_history.append(total_r1 + total_r2)
        if (episode + 1) % (episodes/10) == 0:
            avg_reward = sum(rewards_history[-1000:]) / len(rewards_history[-1000:])
            print(f"Episode {episode+1}: Avg reward last {episodes/10}: {avg_reward:.2f}")

    print("Training finished!")
    return agent1, agent2


if __name__ == "__main__":
    agent1, agent2 = train_sarsa_lambda(episodes=100000, render_every=0)
    agent1.save('model/snake1.pkl')
    agent2.save('model/snake2.pkl')