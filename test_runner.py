from snake_env import SnakeEnvironment
from snake import Snake, DIRECTIONS


def run_basic_tests():
    env = SnakeEnvironment()
    assert env.width == 64 and env.height == 64

    assert env.add_spawn_point((5, 5))
    assert env.add_spawn_point((10, 10))

    s1 = Snake(id=1, initial_position=(0, 0))
    s2 = Snake(id=2, initial_position=(1, 0))

    assert env.add_snake(s1, prefer_spawn=True)
    assert env.add_snake(s2, prefer_spawn=True)

    state = env.get_state()
    assert len(state['snakes']) == 2
    assert len(state['spawn_points']) == 0

    old_heads = [s.head for s in env.snakes]
    env.step()
    new_heads = [s.head for s in env.snakes]
    assert new_heads[0] != old_heads[0]

    s3 = Snake(id=3, initial_position=(20, 20), direction=DIRECTIONS['RIGHT'])
    s4 = Snake(id=4, initial_position=(21, 20), direction=DIRECTIONS['LEFT'])
    env2 = SnakeEnvironment()
    env2.add_snake(s3, prefer_spawn=False)
    env2.add_snake(s4, prefer_spawn=False)
    env2.step()
    assert not s3.alive and not s4.alive


def test_kill_reward():
    owner = Snake(id=10, initial_position=(10, 10), direction=DIRECTIONS['RIGHT'])
    attacker = Snake(id=11, initial_position=(9, 11), direction=DIRECTIONS['UP'])

    env = SnakeEnvironment()
    assert env.add_snake(owner, prefer_spawn=False)
    assert env.add_snake(attacker, prefer_spawn=False)

    actions = [None, DIRECTIONS['UP']]
    obs, rewards, dones, info = env.step(actions)

    assert not attacker.alive
    assert owner.alive

    owner_idx = env.snakes.index(owner)
    attacker_idx = env.snakes.index(attacker)
    assert rewards[attacker_idx] < 0
    assert rewards[owner_idx] >= 15.0


if __name__ == '__main__':
    run_basic_tests()
    test_kill_reward()
    print('All tests passed')
