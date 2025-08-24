from mdp import Action, MDP
from copy import deepcopy
from simulator import Simulator
from typing import Dict, List, Tuple
import numpy as np

def get_states(mdp):
    return [
        (i, j) 
        for i in range(mdp.num_row) 
        for j in range(mdp.num_col) 
        if mdp.board[i][j] != "WALL"
    ]

actions = ['UP', 'DOWN', 'RIGHT', 'LEFT']

def value_iteration(mdp, U_init, epsilon=1e-3):
    U = np.array(U_init, dtype=np.float64)
    threshold = epsilon * ((1 - mdp.gamma) / mdp.gamma)
    
    for r, c in get_states(mdp):
        if (r, c) in mdp.terminal_states:
            U[r, c] = float(mdp.board[r][c])
    
    while True:
        U_prev = U.copy()
        max_change = 0  

        for r, c in get_states(mdp):
            if (r, c) in mdp.terminal_states:
                continue  

            best_value = max(
                sum(
                    prob * U_prev[next_r, next_c]
                    for prob, (next_r, next_c) in zip(
                        mdp.transition_function[action], (mdp.step((r, c), a) for a in actions)
                    ) if prob > 0 and U_prev[next_r, next_c] is not None
                )
                for action in mdp.actions
            )

            U[r, c] = float(mdp.board[r][c]) + mdp.gamma * best_value
            max_change = max(max_change, abs(U[r, c] - U_prev[r, c]))
        
        if max_change < threshold:
            break
    
    return U.tolist()

def get_policy(mdp, U):
    policy = [[None if mdp.board[r][c] == "WALL" or (r, c) in mdp.terminal_states else "" 
               for c in range(mdp.num_col)] for r in range(mdp.num_row)]
    
    for r, c in get_states(mdp):
        if (r, c) in mdp.terminal_states:
            continue

        best_action = max(
            mdp.actions,
            key=lambda action: sum(
                prob * (float(mdp.board[r][c]) + mdp.gamma * U[next_r][next_c])
                for prob, (next_r, next_c) in zip(
                    mdp.transition_function[action], (mdp.step((r, c), a) for a in actions)
                ) if prob > 0 and U[next_r][next_c] is not None
            ),
            default=None
        )
        policy[r][c] = best_action
    
    return policy

def policy_evaluation(mdp, policy):
    U_curr = [[0 if mdp.board[r][c] != "WALL" else None for c in range(mdp.num_col)] for r in range(mdp.num_row)]
    epsilon = 1e-3
    threshold = epsilon * ((1 - mdp.gamma) / mdp.gamma)
    
    for r, c in mdp.terminal_states:
        U_curr[r][c] = float(mdp.board[r][c])
    
    while True:
        U_prev = deepcopy(U_curr)
        delta = 0
        
        for r, c in get_states(mdp):
            if (r, c) in mdp.terminal_states or U_prev[r][c] is None:
                continue

            action = policy[r][c]
            if isinstance(action, str):
                action = next((a for a in mdp.actions if a.value == action), None)

            if action is None:
                continue
            
            total_value = sum(
                prob * (float(mdp.board[r][c]) + mdp.gamma * U_prev[next_r][next_c])
                for prob, (next_r, next_c) in zip(
                    mdp.transition_function[action], (mdp.step((r, c), a) for a in actions)
                ) if prob > 0 and U_prev[next_r][next_c] is not None
            )
            
            U_curr[r][c] = total_value
            delta = max(delta, abs(U_curr[r][c] - U_prev[r][c]))
        
        if delta < threshold:
            break
    
    return U_curr

def policy_iteration(mdp, policy_init):
    policy = deepcopy(policy_init)
    
    while True:
        utility = policy_evaluation(mdp, policy)
        policy_stable = True
        
        for r, c in get_states(mdp):
            if (r, c) in mdp.terminal_states or mdp.board[r][c] == "WALL":
                policy[r][c] = None
                continue

            best_action = max(
                mdp.actions,
                key=lambda action: sum(
                    prob * utility[next_r][next_c]
                    for prob, (next_r, next_c) in zip(
                        mdp.transition_function[action], (mdp.step((r, c), a) for a in actions)
                    ) if prob > 0 and utility[next_r][next_c] is not None
                ),
                default=None
            )
            
            if best_action != policy[r][c]:
                policy[r][c] = best_action
                policy_stable = False
        
        if policy_stable:
            break
    
    return policy

def mc_algorithm(sim, num_episodes, gamma, num_rows=3, num_cols=4, actions=None, policy=None):
    actions = actions or [Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT]
    utilities = np.zeros((num_rows, num_cols))
    visit_counts = np.zeros((num_rows, num_cols))
    
    for episode in sim.replay(num_episodes):
        visited = set()
        steps = list(episode)

        for index, (state, reward, action, actual_action) in enumerate(steps):
            r, c = state
            if (r, c) not in visited:
                visited.add((r, c))
                G = sum((gamma ** i) * future_reward for i, (_, future_reward, _, _) in enumerate(steps[index:]))
                visit_counts[r, c] += 1
                utilities[r, c] += G
    
    for r in range(num_rows):
        for c in range(num_cols):
            utilities[r, c] = utilities[r, c] / visit_counts[r, c] if visit_counts[r, c] > 0 else None
    
    return utilities.tolist()