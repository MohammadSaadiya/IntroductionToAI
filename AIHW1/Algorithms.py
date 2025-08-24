import numpy as np

from HaifaEnv import HaifaEnv
from typing import List, Tuple
import heapdict


class BFSGAgent():

    def __init__(self) -> None:
        pass
    def animation(self, epochs: int ,state: int, action: List[int], total_cost: int) -> None:
      clear_output(wait=True)
      print(self.env.render())
      print(f"Timestep: {epochs}")
      print(f"State: {state}")
      print(f"Action: {action}")
      print(f"Total Cost: {total_cost}")
      time.sleep(1)
    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        self.env = env
        self.env.reset()

        total_expanded = 0
        OPEN = []
        CLOSE = set()
        initial_state = self.env.get_initial_state()
        OPEN.append(([] , 0 , initial_state)) # actions , cost , state
        if self.env.is_final_state(initial_state) : 
            return ([], 0, 0)
        while OPEN : 
            current_state = OPEN.pop(0)
            if current_state[2] in CLOSE:
                continue
            CLOSE.add(current_state[2])
            if self.env.is_final_state(current_state[2]) :
                return (current_state[0] , current_state[1], total_expanded)
            neighbors = self.env.succ(current_state[2])
            total_expanded += 1
            for key , value in neighbors.items() :
                if value[0] in CLOSE or  value == (None,None,None):
                    continue
                new_state = (current_state[0] + [key], current_state[1] + value[1], value[0])
                if self.env.is_final_state(value[0]) :
                    return (new_state[0] , new_state[1], total_expanded)   
                OPEN.append(new_state)   

        return ([], -1, -1)

class GreedyAgent():
    def __init__(self) -> None:
        pass

    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        w=WeightedAStarAgent()
        return w.search(env,1.0)

class WeightedAStarAgent():
   def __init__(self):
      pass
      
   def hHaifa(self, state, env: HaifaEnv) -> int:
      x_state, y_state = self.env.to_row_col(state)
      return min(
          min(
              abs(y_state - y_goal) + abs(x_state - x_goal)
              for goal in self.env.get_goal_states()
              for x_goal, y_goal in [self.env.to_row_col(goal)]
          ),
          100
      )

   def animation(self, epochs: int ,state: int, action: List[int], total_cost: int) -> None:
      clear_output(wait=True)
      print(self.env.render())
      print(f"Timestep: {epochs}")
      print(f"State: {state}")
      print(f"Action: {action}")
      print(f"Total Cost: {total_cost}")
      time.sleep(1)

   def search(self, env: HaifaEnv, h_weight) -> Tuple[List[int], float, int]:
        self.env = env
        self.env.reset()
        expanded_nodes = 0
        open_nodes = heapdict()
        closed_nodes = set()

        initial_state = self.env.get_initial_state()
        initial_heuristic = self.hHaifa(initial_state, env)

        open_nodes[((), 0, 0, initial_state, 0, initial_heuristic)] = ((1 - h_weight) * 0 + h_weight * initial_heuristic, initial_state)

        if self.env.is_final_state(initial_state):
            return ([], 0, 0)

        while open_nodes:
            current_node = open_nodes.popitem()
            closed_nodes.add(current_node[0])

            if self.env.is_final_state(current_node[0][3]):
                return (list(current_node[0][0]), current_node[0][1], expanded_nodes)

            expanded_nodes += 1

            for action, (neighbor_state, transition_cost, is_terminal) in self.env.succ(current_node[0][3]).items():
                if neighbor_state == current_node[0][3]:
                    continue

                in_open = any(node[3] == neighbor_state for node in open_nodes)
                in_closed = any(node[3] == neighbor_state for node in closed_nodes)

                g_cost = current_node[0][4] + transition_cost
                h_cost = self.hHaifa(neighbor_state, env)

                if not in_open and not in_closed:
                    new_node = (current_node[0][0] + (action,), current_node[0][1] + transition_cost, expanded_nodes, neighbor_state, g_cost, h_cost)
                    if is_terminal and not self.env.is_final_state(neighbor_state):
                        expanded_nodes += 1
                        closed_nodes.add(new_node)
                        continue

                    priority = h_weight * h_cost if h_weight == 1 else (1 - h_weight) * g_cost + h_weight * h_cost
                    open_nodes[new_node] = (priority, neighbor_state)

                elif in_open:
                    for open_node in list(open_nodes):
                        if open_node[3] == neighbor_state and g_cost < open_node[4]:
                            del open_nodes[open_node]
                            updated_node = (open_node[0], open_node[1], open_node[2], open_node[3], g_cost, open_node[5])
                            priority = h_weight * open_node[5] if h_weight == 1 else (1 - h_weight) * g_cost + h_weight * open_node[5]
                            open_nodes[updated_node] = (priority, neighbor_state)
                            break

        return ([], -1, -1)

class AStarAgent():
    
    def __init__(self):
        pass

    def search(self, env: HaifaEnv) -> Tuple[List[int], float, int]:
        w=WeightedAStarAgent()
        return w.search(env,0.5)

