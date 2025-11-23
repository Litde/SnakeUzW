import os
from train_rl import QAgent, state_repr, ACTIONS
from snake_env import SnakeEnvironment
from snake import Snake


def evaluate(episodes=10, max_steps=200, agent1_path='qagent1.pkl', agent2_path='qagent2.pkl'):
    ag1 = QAgent.load(agent1_path) if os.path.exists(agent1_path) else QAgent()
    ag2 = QAgent.load(agent2_path) if os.path.exists(agent2_path) else QAgent()
    ag1.epsilon = 0.0
    ag2.epsilon = 0.0

    totals = [0.0, 0.0]
    kills = [0, 0]
    deaths = [0, 0]

    for ep in range(episodes):
        env = SnakeEnvironment(width=16, height=16, max_food=2, wrap=False)
        cx, cy = env.width//2, env.height//2
        env.add_spawn_point((cx-2, cy))
        env.add_spawn_point((cx+2, cy))
        s1 = Snake(id=1, initial_position=(cx-2, cy))
        s2 = Snake(id=2, initial_position=(cx+2, cy))
        env.add_snake(s1, prefer_spawn=True)
        env.add_snake(s2, prefer_spawn=True)
        env.place_food(2)

        for t in range(max_steps):
            st1 = state_repr(env, 0)
            st2 = state_repr(env, 1)
            a1 = ag1.choose(st1)
            a2 = ag2.choose(st2)
            acts = [ACTIONS[a1], ACTIONS[a2]]
            obs, rewards, dones, info = env.step(acts)
            totals[0] += rewards[0]
            totals[1] += rewards[1]
            if rewards[0] >= 15.0:
                kills[0] += 1
            if rewards[1] >= 15.0:
                kills[1] += 1
            if rewards[0] <= -10.0:
                deaths[0] += 1
            if rewards[1] <= -10.0:
                deaths[1] += 1
            if all(dones):
                break
    print('Evaluation results:')
    print(f'Total reward agent1: {totals[0]:.2f}, agent2: {totals[1]:.2f}')
    print(f'Kills agent1: {kills[0]}, agent2: {kills[1]}')
    print(f'Deaths agent1: {deaths[0]}, agent2: {deaths[1]}')


if __name__ == '__main__':
    evaluate(episodes=10, max_steps=200)

