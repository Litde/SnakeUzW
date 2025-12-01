from snake_env import SnakeEnvironment
from agent import SarsaLambdaAgentFA
import time
from tqdm import tqdm
import os


def train_sarsa_lambda(
    episodes=100,
    save_every=0,
    model1_path="model/snake1.pkl",
    model2_path="model/snake2.pkl",
):

    env = SnakeEnvironment(render=False)
    agent1 = SarsaLambdaAgentFA()
    agent2 = SarsaLambdaAgentFA()

    # # try warm-start from previous models if they exist
    # if os.path.exists(model1_path) and os.path.exists(model2_path):
    #     try:
    #         agent1.load(model1_path)
    #         agent2.load(model2_path)
    #         print("Loaded existing models for warm start.")
    #     except Exception:
    #         pass

    rewards_history = []
    steps_history = []

    for episode in tqdm(range(episodes), desc="Training Episodes", unit="episodes"):

        # epsilon: high at start, decays to 0.05
        frac = episode / max(1, episodes - 1)
        epsilon = max(0.05, 1.0 - 0.95 * frac)

        # last 10% of episodes without exploration
        if frac > 0.9:
            epsilon = 0.0

        agent1.epsilon = epsilon
        agent2.epsilon = epsilon

        state1, state2 = env.reset()
        action1 = agent1.choose_action(state1)
        action2 = agent2.choose_action(state2)

        done = False
        total_r1 = 0.0
        total_r2 = 0.0
        steps = 0

        while not done:
            (next_state1, next_state2), (r1, r2), done = env.step(action1, action2)
            next_a1 = agent1.choose_action(next_state1)
            next_a2 = agent2.choose_action(next_state2)

            agent1.update(state1, action1, r1, next_state1, next_a1)
            agent2.update(state2, action2, r2, next_state2, next_a2)

            state1, state2 = next_state1, next_state2
            action1, action2 = next_a1, next_a2

            total_r1 += r1
            total_r2 += r2
            steps += 1

            if env.render_enabled:
                time.sleep(0.01)

        agent1.reset_traces()
        agent2.reset_traces()
        rewards_history.append(total_r1 + total_r2)
        steps_history.append(steps)

        log_interval = max(1, episodes // 20)
        if (episode + 1) % log_interval == 0:
            window = min(2000, len(rewards_history))
            avg_reward = sum(rewards_history[-window:]) / window
            avg_steps = sum(steps_history[-window:]) / window
            print(
                f"Ep {episode+1}/{episodes} | ε={epsilon:.3f} | "
                f"Avg reward (last {window}): {avg_reward:.2f} | "
                f"Avg steps: {avg_steps:.1f}"
            )

        if save_every and (episode + 1) % save_every == 0:
            agent1.save(model1_path)
            agent2.save(model2_path)

    print("Training finished!")
    return agent1, agent2


if __name__ == "__main__":
    agent1, agent2 = train_sarsa_lambda(
        episodes=500000,
        save_every=10000,
        model1_path="model/snake1.pkl",
        model2_path="model/snake2.pkl",
    )
    agent1.save("model/snake1.pkl")
    agent2.save("model/snake2.pkl")
