"""
Reinforcement Learning Agent for CartPole
Author: Eduardo De Jesus Hernandez Herrera

Purpose:
This application trains a reinforcement learning agent to balance a pole on a
moving cart in the CartPole-v1 simulation environment. The agent uses Q-Learning
to improve its decisions through trial and error over many training episodes.

Project Overview:
- The environment gives the agent information about the cart and pole.
- The agent chooses one of two actions: push the cart left or push it right.
- The agent receives a reward for every time step that the pole remains balanced.
- Over many episodes, the agent learns which actions are best in different states.
"""

# gymnasium provides the CartPole simulation environment.
import gymnasium as gym

# numpy is used for arrays, numerical calculations, random values,
# and converting continuous observations into discrete categories.
import numpy as np

# matplotlib is used to create a graph showing training progress over time.
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION SETTINGS
# ============================================================

# Total number of training episodes.
# An episode is one complete attempt to balance the pole until it falls
# or until the maximum reward is reached.
EPISODES = 5000

# Maximum number of steps allowed in one episode.
# CartPole-v1 has a maximum reward of 500, so 500 steps is the episode limit.
MAX_STEPS = 500

# Learning rate, also called alpha.
# This controls how much new information changes the old Q-value.
# A value of 0.1 means the agent updates its knowledge gradually.
LEARNING_RATE = 0.1

# Discount factor, also called gamma.
# This controls how much the agent values future rewards.
# A value close to 1 means the agent cares strongly about long-term success,
# not just the immediate reward from the current step.
DISCOUNT_FACTOR = 0.99

# Exploration settings for the epsilon-greedy policy.
# At the beginning, the agent explores a lot by choosing random actions.
# Over time, epsilon decreases so the agent relies more on what it has learned.
EPSILON_START = 1.0
EPSILON_MIN = 0.05
EPSILON_DECAY = 0.999

# Number of bins used to convert continuous observations into discrete states.
# CartPole observations are continuous numbers, but a basic Q-table requires
# a finite number of states. These bins make the state space manageable.
#
# The 4 values correspond to:
# 1. Cart position
# 2. Cart velocity
# 3. Pole angle
# 4. Pole angular velocity
NUM_BINS = (6, 6, 12, 12)


def create_bins():
    """
    Creates boundaries used to convert continuous CartPole observations
    into discrete categories for Q-Learning.

    CartPole observations:
    1. Cart position:
       How far the cart is from the center of the track.
    2. Cart velocity:
       How quickly the cart is moving left or right.
    3. Pole angle:
       How far the pole is tilted from upright.
    4. Pole angular velocity:
       How quickly the pole is rotating.

    Q-Learning with a table cannot directly store a value for every possible
    decimal observation, so each continuous value is grouped into a smaller
    number of categories, or bins.

    Returns:
        bins: A list of arrays containing the boundaries for each observation.
    """

    bins = [
        # Cart position bins.
        # CartPole ends when the cart moves too far left or right.
        np.linspace(-2.4, 2.4, NUM_BINS[0] - 1),

        # Cart velocity bins.
        # The environment allows velocity to vary widely, so this project uses
        # a practical range that captures typical motion during training.
        np.linspace(-3.0, 3.0, NUM_BINS[1] - 1),

        # Pole angle bins.
        # The pole must remain near vertical to avoid failure.
        np.linspace(-0.2095, 0.2095, NUM_BINS[2] - 1),

        # Pole angular velocity bins.
        # This measures how quickly the pole is rotating.
        np.linspace(-3.5, 3.5, NUM_BINS[3] - 1),
    ]

    return bins


def discretize_state(observation, bins):
    """
    Converts a continuous CartPole observation into a discrete state.

    CartPole returns decimal values, such as:
        [cart_position, cart_velocity, pole_angle, pole_angular_velocity]

    A Q-table cannot easily store every possible decimal combination, so each
    value is placed into a numbered bin. The resulting tuple is used as the
    state index in the Q-table.

    Example:
        A continuous observation might become a discrete state such as:
        (2, 3, 5, 6)

    Args:
        observation: The continuous state returned by the environment.
        bins: The bin boundaries created by create_bins().

    Returns:
        discrete_state: A tuple representing the categorized state.
    """

    # np.digitize checks which bin each observation value belongs to.
    discrete_state = tuple(
        np.digitize(observation[i], bins[i])
        for i in range(len(observation))
    )

    return discrete_state


def choose_action(q_table, state, epsilon, env):
    """
    Selects an action using an epsilon-greedy policy.

    Epsilon-greedy means the agent sometimes explores and sometimes exploits:
    - Explore: choose a random action to discover new possibilities.
    - Exploit: choose the action currently believed to be best.

    Early in training, epsilon is high, so the agent explores frequently.
    Later in training, epsilon becomes smaller, so the agent relies more on
    the action values stored in the Q-table.

    Args:
        q_table: Table containing learned values for each state-action pair.
        state: Current discrete state.
        epsilon: Current probability of choosing a random exploratory action.
        env: CartPole environment.

    Returns:
        action:
            0 = push the cart left
            1 = push the cart right
    """

    # Generate a random number between 0 and 1.
    # If it is below epsilon, choose a random action for exploration.
    if np.random.random() < epsilon:
        return env.action_space.sample()

    # Otherwise, choose the action with the highest learned Q-value.
    return int(np.argmax(q_table[state]))


def train_agent():
    """
    Trains the Q-Learning agent in the CartPole-v1 environment.

    Training process:
    1. Start a new episode.
    2. Observe the current state.
    3. Choose an action using epsilon-greedy decision-making.
    4. Apply the action and receive a reward plus the next state.
    5. Update the Q-table using the Q-Learning formula.
    6. Repeat until the episode ends.
    7. Lower epsilon slightly so the agent explores less over time.

    The Q-table stores how valuable each action appears to be in each state.
    Higher Q-values mean the agent expects a better long-term reward from
    taking that action in that state.

    Returns:
        q_table: The trained Q-table after all episodes are complete.
        rewards_per_episode: Total reward earned in each training episode.
    """

    # Create the CartPole environment without rendering.
    # Rendering is not used during training because it would slow training down.
    env = gym.make("CartPole-v1")

    # Create the bins used to convert continuous observations into discrete states.
    bins = create_bins()

    # Create the Q-table.
    # The first four dimensions represent the discretized state.
    # The final dimension represents the two possible actions: left or right.
    q_table = np.zeros(NUM_BINS + (env.action_space.n,))

    # This list records how long the agent balanced the pole in each episode.
    rewards_per_episode = []

    # Start with maximum exploration.
    epsilon = EPSILON_START

    # Begin the training loop.
    for episode in range(EPISODES):

        # Reset the environment at the start of every episode.
        # observation contains the initial cart and pole measurements.
        observation, info = env.reset()

        # Convert the continuous starting observation into a discrete state.
        state = discretize_state(observation, bins)

        # Track the reward earned during the current episode.
        total_reward = 0

        # Run one episode until failure or until the maximum step limit is reached.
        for step in range(MAX_STEPS):

            # Choose an action based on exploration/exploitation.
            action = choose_action(q_table, state, epsilon, env)

            # Apply the action to the environment.
            # The environment returns:
            # - next_observation: the new cart/pole values
            # - reward: usually 1 for each successful time step
            # - terminated: True if the pole falls or cart leaves bounds
            # - truncated: True if the maximum episode length is reached
            next_observation, reward, terminated, truncated, info = env.step(action)

            # Convert the next continuous observation into a discrete state.
            next_state = discretize_state(next_observation, bins)

            # Find the best predicted future value available from the next state.
            best_next_q = np.max(q_table[next_state])

            # Look up the old Q-value for the current state and chosen action.
            current_q = q_table[state + (action,)]

            # Apply the Q-Learning update formula:
            #
            # new value = old value + learning rate *
            #             (reward + discounted future reward - old value)
            #
            # This moves the Q-value closer to a better estimate of the
            # long-term value of taking this action in this state.
            new_q = current_q + LEARNING_RATE * (
                reward + DISCOUNT_FACTOR * best_next_q - current_q
            )

            # Store the updated value in the Q-table.
            q_table[state + (action,)] = new_q

            # Move forward to the next state for the following step.
            state = next_state

            # Add the reward earned at this step to the episode total.
            total_reward += reward

            # End the episode if the pole falls or the maximum time is reached.
            if terminated or truncated:
                break

        # Save the total reward earned during this episode.
        rewards_per_episode.append(total_reward)

        # Reduce exploration gradually, but never below EPSILON_MIN.
        # This allows the agent to continue trying occasional new actions.
        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

        # Print a progress summary every 500 episodes.
        if (episode + 1) % 500 == 0:
            average_reward = np.mean(rewards_per_episode[-500:])
            print(
                f"Episode {episode + 1}/{EPISODES} | "
                f"Average Reward (last 500): {average_reward:.2f} | "
                f"Epsilon: {epsilon:.3f}"
            )

    # Close the training environment after learning is complete.
    env.close()

    return q_table, rewards_per_episode


def plot_training_results(rewards_per_episode):
    """
    Creates and saves a chart showing how the agent's performance changes
    throughout training.

    The raw reward line can vary greatly from episode to episode because the
    agent still explores random actions. A moving average is added to show the
    overall learning trend more clearly.

    Args:
        rewards_per_episode: List of total rewards from each training episode.
    """

    # Calculate a 100-episode moving average.
    # This smooths out short-term variation and makes long-term improvement
    # easier to see on the graph.
    moving_average = np.convolve(
        rewards_per_episode,
        np.ones(100) / 100,
        mode="valid"
    )

    # Create the chart.
    plt.figure(figsize=(12, 6))

    # Plot the raw reward from every episode.
    plt.plot(rewards_per_episode, label="Reward per Episode", alpha=0.4)

    # Plot the smoothed moving average beginning at episode 100.
    plt.plot(
        range(99, len(rewards_per_episode)),
        moving_average,
        label="100-Episode Moving Average"
    )

    # Add titles and labels so the graph is easy to interpret.
    plt.title("CartPole Q-Learning Training Progress")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.tight_layout()

    # Save the graph image for use in the written report.
    plt.savefig("cartpole_training_results.png")

    # Show the graph on screen.
    plt.show()


def test_trained_agent(q_table, episodes=5):
    """
    Runs the trained agent for several demonstration episodes.

    Unlike training, this environment uses rendering so the user can visually
    watch the cart and pole move. During testing, epsilon is not used because
    the goal is to evaluate the learned policy, not to explore randomly.

    Args:
        q_table: The trained table of state-action values.
        episodes: Number of visual test episodes to run.
    """

    # Create a rendered CartPole environment so the agent can be observed.
    env = gym.make("CartPole-v1", render_mode="human")

    # Recreate the same bins used during training.
    bins = create_bins()

    print("\nTesting trained agent...")

    # Run several demonstration episodes.
    for episode in range(episodes):

        # Reset the environment and get the starting observation.
        observation, info = env.reset()

        # Convert the observation into a discrete state.
        state = discretize_state(observation, bins)

        # Track the reward earned during this test episode.
        total_reward = 0

        # Run the episode using only the best learned action each step.
        for step in range(MAX_STEPS):

            # Choose the action with the highest Q-value.
            # No random exploration is used during testing.
            action = int(np.argmax(q_table[state]))

            # Apply the action and receive the next observation and reward.
            observation, reward, terminated, truncated, info = env.step(action)

            # Convert the next observation into a discrete state.
            state = discretize_state(observation, bins)

            # Add the reward from this step.
            total_reward += reward

            # End the episode if the pole falls or maximum time is reached.
            if terminated or truncated:
                break

        # Print the final reward for this test episode.
        print(f"Test Episode {episode + 1}: Reward = {total_reward}")

    # Close the rendered environment after testing is complete.
    env.close()


def main():
    """
    Main function that controls the full program workflow.

    Steps:
    1. Train the Q-Learning agent.
    2. Print a performance summary.
    3. Create and save the training progress chart.
    4. Run a visual demonstration of the trained agent.
    """

    # Train the agent and collect the reward history.
    q_table, rewards_per_episode = train_agent()

    # Print a summary of the final training results.
    print("\nTraining Complete")
    print("-----------------")
    print(f"Total training episodes: {EPISODES}")
    print(f"Average reward over final 100 episodes: {np.mean(rewards_per_episode[-100:]):.2f}")
    print(f"Best episode reward: {np.max(rewards_per_episode):.2f}")

    # Create and save the training progress chart.
    plot_training_results(rewards_per_episode)

    # Run a visual demonstration of the trained policy.
    test_trained_agent(q_table)


# This line ensures the program runs only when the file is executed directly,
# rather than when it is imported into another Python file.
if __name__ == "__main__":
    main()