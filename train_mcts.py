from snake_env import SnakeEnvironment
from mcts_agent import MCTSAgent
import time
from tqdm import tqdm
import os


def train_mcts(
    episodes=1000,
    save_every=100,
    model1_path="model/mcts_snake1.pkl",
    model2_path="model/mcts_snake2.pkl",
    simulations=30,
):
    """
    Train MCTS agents through self-play.
    Note: MCTS doesn't learn in the traditional sense, but we can tune parameters.
    """

    env = SnakeEnvironment(render=False, width=16, height=16)

    # Create MCTS agents with snake IDs
    agent1 = MCTSAgent(simulations=simulations, max_depth=10, c_param=1.41, gamma=0.95, env=env, snake_id=1)
    agent2 = MCTSAgent(simulations=simulations, max_depth=10, c_param=1.41, gamma=0.95, env=env, snake_id=2)

    # Try loading existing models
    if os.path.exists(model1_path):
        try:
            agent1.load(model1_path)
            print("Loaded existing model for agent1.")
        except:
            pass

    if os.path.exists(model2_path):
        try:
            agent2.load(model2_path)
            print("Loaded existing model for agent2.")
        except:
            pass

    rewards_history = []
    steps_history = []
    lengths_history = []

    for episode in tqdm(range(episodes), desc="Training Episodes", unit="episodes"):

        # Minimal exploration
        frac = episode / max(1, episodes - 1)
        epsilon = max(0.0, 0.02 - 0.02 * frac)  # Very small epsilon
        agent1.epsilon = epsilon
        agent2.epsilon = epsilon

        state1, state2 = env.reset()

        done = False
        total_r1 = 0.0
        total_r2 = 0.0
        steps = 0

        while not done:
            action1 = agent1.choose_action(state1)
            action2 = agent2.choose_action(state2)

            (next_state1, next_state2), (r1, r2), done = env.step(action1, action2)

            state1, state2 = next_state1, next_state2

            total_r1 += r1
            total_r2 += r2
            steps += 1

            # Shorter episode limit
            if steps > 200:
                done = True

        avg_length = (len(env.snake1.body) + len(env.snake2.body)) / 2
        rewards_history.append(total_r1 + total_r2)
        steps_history.append(steps)
        lengths_history.append(avg_length)

        # Logging
        log_interval = max(1, episodes // 20)
        if (episode + 1) % log_interval == 0:
            window = min(100, len(rewards_history))
            avg_reward = sum(rewards_history[-window:]) / window
            avg_steps = sum(steps_history[-window:]) / window
            avg_len = sum(lengths_history[-window:]) / window
            print(
                f"Ep {episode+1}/{episodes} | ε={epsilon:.3f} | "
                f"Avg reward: {avg_reward:.2f} | "
                f"Avg steps: {avg_steps:.1f} | "
                f"Avg length: {avg_len:.1f}"
            )

        # Save models periodically
        if save_every and (episode + 1) % save_every == 0:
            os.makedirs(os.path.dirname(model1_path), exist_ok=True)
            agent1.save(model1_path)
            agent2.save(model2_path)
            print(f"Models saved at episode {episode + 1}")

    print("Training finished!")
    print(f"Final avg length: {sum(lengths_history[-100:]) / min(100, len(lengths_history)):.1f}")
    return agent1, agent2


if __name__ == "__main__":
    os.makedirs("model", exist_ok=True)

    agent1, agent2 = train_mcts(
        episodes=300,
        save_every=100,
        model1_path="model/mcts_snake1.pkl",
        model2_path="model/mcts_snake2.pkl",
        simulations=20,  # Fewer simulations for speed
    )

    agent1.save("model/mcts_snake1.pkl")
    agent2.save("model/mcts_snake2.pkl")
    print("Final models saved!")
