import gymnasium as gym
from gymnasium import spaces
import numpy as np
class ShelbyTrapGymEnv(gym.Env):

    def __init__(self):
        super(ShelbyTrapGymEnv, self).__init__()
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Discrete(3)
        # Format: P[state][action] = [(probability, next_state, reward, terminated)]
        self.P = {
            0: {
                0: [(0.8, 1, 0.0, False), (0.2, 2, 0.0, False)], # Action A_1
                1: [(0.8, 2, 0.0, False), (0.2, 1, 0.0, False)]  # Action A_2
            },
            1: {
                0: [(0.2, 1, 1.0, True), (0.8, 1, 0.0, True)],   # Any action yields R=1 with 20% prob
                1: [(0.2, 1, 1.0, True), (0.8, 1, 0.0, True)]
            },
            2: {
                0: [(0.8, 2, 1.0, True), (0.2, 2, 0.0, True)],   # Any action yields R=1 with 80% prob
                1: [(0.8, 2, 1.0, True), (0.2, 2, 0.0, True)]
            }
        }
        self.state = 0 # Start state

    def reset(self, seed=None, options=None):
        # We need to handle the seed to ensure reproducibility per Gymnasium spec
        super().reset(seed=seed)
        self.state = 0
        info = {} # Diagnostic information not used in this simple environment according to Gymnasium documentation
        return self.state, info

    def step(self, action):
        # Fetch the possible outcomes for the current state-action pair
        transitions = self.P[self.state][action]
        # Extract probabilities and options
        probabilities = [t[0] for t in transitions]
        # Sample an outcome index based on the probability distribution
        outcome_idx = np.random.choice(len(transitions), p=probabilities)
        # Extract the results of the chosen outcome
        _, next_state, reward, terminated = transitions[outcome_idx]
        # Update internal state
        self.state = next_state
        # - terminated (normal end of episode)
        truncated = False # In this simple environment, we don't have a separate truncation condition
        info = {} # Diagnostic information not used in this simple environment according to Gymnasium documentation
        return self.state, reward, terminated, truncated, info
#------------------------------------------------------------------------------------    
env = ShelbyTrapGymEnv() 
GAMMA = 0.9         
THETA = 1e-9          
n_states  = env.observation_space.n                    
n_actions = env.action_space.n                         
P         = env.P                                      # Grab the full transition model: P[s][a] = [(prob, s', R, done)]

V = [0.0] * 3                                 

iteration = 0                                          # Counter to track how many sweeps value iteration performs

# ── Value Iteration loop ─────────────────────────────────────────────────────
while True:                                            # Keep iterating until convergence
    delta = 0.0                                        # Track the largest value change in this sweep

    for s in range(n_states):                          # Loop over every state s in {0, 1, 2}

        action_values = []                             # Will hold the Bellman sum for each action

        for a in range(n_actions):                     # Loop over every action a in {0, 1}

            q_sa = 0.0                                 # Accumulator for Σ_s' P(s'|s,a)[R + γV(s')]

            for (prob, s_next, reward, done) in P[s][a]:   # Unpack each possible outcome (s', R, done)

                # Apply the Bellman Optimality Equation term by term:
                #   prob   = P(s' | s, a)        — transition probability
                #   reward = R(s', s, a)         — immediate reward
                #   V[s_next] * (not done)       — future value (zero if terminal state)
                future = 0.0 if done else V[s_next]     # Terminal states have no future value
                q_sa += prob * (reward + GAMMA * future)  # Accumulate weighted return for this outcome

            action_values.append(q_sa)                 # Store the Q-value for action a in state s

        v_new = max(action_values)                     # V(s) = max over all actions — the Bellman optimality step

        delta = max(delta, abs(v_new - V[s]))          # Record the largest update across all states this sweep

        V[s] = v_new                                   # Update the value table in-place

    iteration += 1                                     # Increment sweep counter

    if delta < THETA:                                  # If no value changed significantly, we have converged
        break                                          # Exit the loop — V* has been found

# ── Extract Optimal Policy ───────────────────────────────────────────────────
policy = {}                                            # Dictionary to store the best action for each state

for s in range(n_states):                              # Loop over every state again

    action_values = []                                 # Q-values for each action in state s

    for a in range(n_actions):                         # Loop over each action

        q_sa = 0.0                                     # Accumulator for the Bellman sum

        for (prob, s_next, reward, done) in P[s][a]:   # Unpack each transition outcome

            future = 0.0 if done else V[s_next]        # No future value from terminal states
            q_sa += prob * (reward + GAMMA * future)   # Bellman sum for this (s, a) pair

        action_values.append(q_sa)                     # Store Q(s, a)

    policy[s] = action_values.index(max(action_values)) 