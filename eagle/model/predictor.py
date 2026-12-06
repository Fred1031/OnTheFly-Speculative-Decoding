"""Tabular Q-learning agent used by EaModel.reinforcement_learning (--mode rl)."""
import random


class QLearningAgent:
    def __init__(self, actions, alpha=0.5, gamma=0.99, epsilon=0.1):
        """
        Initialize the Q-Learning Agent.

        Parameters:
        - actions: list of possible actions
        - alpha: learning rate (0 < alpha <= 1)
        - gamma: discount factor (0 <= gamma < 1)
        - epsilon: exploration rate (0 <= epsilon <= 1)
        """
        self.q_table = (
            {}
        )  # Dictionary to store Q-values, format: {state: [values for actions]}
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def get_q_values(self, state):
        """
        Returns the Q-values for all actions in a given state,
        initializing them if the state is not already in the table.
        """
        return self.q_table.setdefault(state, [0.0 for _ in self.actions])

    def get_action(self, state):
        """
        Select an action based on an epsilon-greedy policy.
        """
        if random.random() < self.epsilon:
            # Explore: select a random action
            return random.choice(self.actions)
        else:
            # Exploit: select the action with the highest Q-value
            q_values = self.get_q_values(state)
            max_q_value = max(q_values)
            # In case multiple actions have the same Q-value, choose randomly among them
            return random.choice(
                [
                    action
                    for action, q_value in zip(self.actions, q_values)
                    if q_value == max_q_value
                ]
            )

    def learn(self, state, action, reward, next_state):
        """
        Update the Q-value for the state-action pair based on the observation.
        """
        current_q_values = self.get_q_values(state)
        next_q_values = self.get_q_values(next_state)

        # Q-Learning update rule
        current_q = current_q_values[action]
        # Take the maximum Q-value for the next state
        max_next_q = max(next_q_values)

        # Compute the target Q-value
        target_q = reward + (self.gamma * max_next_q)

        # Update the Q-value for the state-action pair
        current_q_values[action] += self.alpha * (target_q - current_q)

    def update_epsilon(self, decrement=0.01, min_epsilon=0.01):
        """
        Decrease epsilon to reduce the amount of exploration over time.
        """
        self.epsilon = max(min_epsilon, self.epsilon - decrement)
