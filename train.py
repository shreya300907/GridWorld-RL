from environment import GridWorld
from agent import QLearningAgent
import numpy as np 

env = GridWorld()

agent = QLearningAgent(
    rows = env.rows,
    cols = env.cols,
    alpha = 0.1,
    gamma = 0.9,
    epsilon = 1.0
)

episodes = 1000
steps = 100

epsilon_min = 0.05
decay_rate = 0.995

episode_rewards = []
episode_steps = []

for episode in range(episodes):
    state = env.reset()
    tot_rewards = 0
    tot_steps = 0
    done = False

    while not done and tot_steps < steps:
        action = agent.choose_action(state)
        reward, next_state, done = env.step(action)
        agent.learn(state, action, next_state, reward, done)
        tot_steps += 1
        tot_rewards += reward
        state = next_state

    episode_rewards.append(tot_rewards)
    episode_steps.append(tot_steps)
    agent.epsilon = max(epsilon_min, agent.epsilon*decay_rate)

    if (episode + 1) % 100 == 0:
        avg_reward = sum(episode_rewards[-100:]) / 100

        print(
            f"Episode: {episode + 1}, "
            f"Average Reward: {avg_reward:.2f}, "
            f"Epsilon: {agent.epsilon:.3f}"
        )

print("\nTraining completed!")
print("\nFinal Q-table:")
print(agent.q_table)

np.save("q_table.npy", agent.q_table)
print("Q Table saved successfully!")