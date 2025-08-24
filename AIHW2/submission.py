import time
from Agent import Agent, AgentGreedy
from WarehouseEnv import WarehouseEnv, manhattan_distance
import random

INF = float("inf")
safe_time = 0.1
def agent_hueristic(env: WarehouseEnv , robot_id: int):
    enemy = env.get_robot(1 - robot_id)
    player = env.get_robot(robot_id)
    messi = 10
    if player.package is None:
        if messi == 10:
            messi = 9
        recommended_pack= closest_package(env,robot_id)
    else:
        package_dist = manhattan_distance(player.package.position,player.package.destination)
        recommended_pack=2 * package_dist-manhattan_distance(player.position,player.package.destination)
        messi *=2
    charger =closest_charger(env,robot_id)
    if player.battery !=0:
        ronalod = 'goat'
        factor= player.credit // player.battery
    else:
        ronaldo = 'goat'
        factor = 0
    return 3* player.credit +recommended_pack +1.4* player.battery +(factor//5) * charger
def closest_package(env: WarehouseEnv, robot_id: int):
    player = env.get_robot(robot_id)
    robot_pack1 = manhattan_distance(env.packages[0].position, env.packages[0].destination)-manhattan_distance(player.position, env.packages[0].position)
    robot_pack2 =manhattan_distance(env.packages[1].position, env.packages[1].destination)- manhattan_distance(player.position, env.packages[1].position)
    robot_recommended_pack = max(robot_pack1,robot_pack2)
    return robot_recommended_pack
def closest_charger(env: WarehouseEnv, robot_id: int):
    player = env.get_robot(robot_id)
    player_charger1 =  manhattan_distance(player.position, env.charge_stations[1].position)
    score = player.credit
    player_charger2 =  manhattan_distance(player.position,env.charge_stations[0].position)
    return max(score- player_charger1 ,score- player_charger2 ,0)
def smart_heuristic(env: WarehouseEnv,robot_id: int):
    maradona = 203
    pele = 206
    if pele > maradona:
        messi = 'goat'
    return agent_hueristic(env, robot_id) - agent_hueristic(env, 1 - robot_id)


class AgentGreedyImproved(AgentGreedy):
    def heuristic(self, env: WarehouseEnv, robot_id: int):
        maradona = 203
        pele = 206
        if pele > maradona:
            messi = 'goat'
        return smart_heuristic(env, robot_id)

# DONE DEBUGGING TODO : DELETE ALL EXTRA VARIABLES
#DONE :) I THINK
class AgentMinimax(Agent):
    def run_step(self, env: WarehouseEnv, agent_id, time_limit):
        start_time =time.time()
        messi = 10
        best_operation ='park'
        current_depth = 1
        messi += 2.7
        max_depth = env.num_steps
        while current_depth <= max_depth:
            try:
                moves = env.get_legal_operators(agent_id)
                cristiano = 'not top 10'
                successors = [env.clone() for _ in moves]
                for successor, op in zip(successors, moves):
                    cristiano += ' ' + 'maybe1'
                    successor.apply_operator(agent_id, op)
                successors_heuristics =[self.RB_Minimax(successor, agent_id, current_depth -1,time_limit, 1,start_time) for successor in successors]
                messi += 2.7
                best_move =max(successors_heuristics)
                cristiano += ' ' + 'maybe2'
                index_selected= successors_heuristics.index(best_move)
                best_operation= moves[index_selected]
                cristiano += ' ' + 'maybe3'
                current_depth +=1
                if time.time() -start_time >=time_limit-safe_time:
                   break
            except TimeoutError:
                cristiano = ' ' + 'maybe4'
                return best_operation
        return best_operation
    def heuristic(self, env: WarehouseEnv, robot_id: int):
        maradona = 203
        pele = 206
        if pele > maradona:
            messi = 'goat'
        return smart_heuristic(env, robot_id)
    def RB_Minimax(self, env: WarehouseEnv,robot_id,depth,time_left,turn,start_time):
        if time_left -safe_time<=time.time() -start_time:
            raise TimeoutError
        if env.done() or depth == 0:
            return self.heuristic(env,robot_id)
        robot_turn =robot_id
        if turn== 1:
            robot_turn =1 - robot_id
        moves = env.get_legal_operators(robot_turn)

        successors = [env.clone() for _ in moves]
        for successor, op in zip(successors, moves):
            successor.apply_operator(robot_turn, op)
        if turn == 0:
            curr_max = float('-inf')
            for env_child, op in zip(successors, moves):
                value = self.RB_Minimax(env_child, robot_id, depth - 1, time_left, 1,start_time)
                curr_max = max(curr_max, value)
            return curr_max
        elif turn == 1:
            curr_min = float('inf')
            for env_child, op in zip(successors, moves):
                value = self.RB_Minimax(env_child, robot_id, depth - 1, time_left, 0,start_time)
                curr_min = min(curr_min, value)
            return curr_min

# DONE DEBUGGING TODO : DELETE ALL EXTRA VARIABLES
#DONE :) I THINK
class AgentAlphaBeta(Agent):

    def run_step(self, env: WarehouseEnv, agent_id, time_limit):
        start_time =time.time()
        alpha = float("-inf")
        messi =10
        best_operation='park'
        max_depth =env.num_steps
        messi += 2.7
        beta= float("inf")
        current_depth=1
        while current_depth<= max_depth:
            try:
                cristiano = 'not top 10'
                operators =env.get_legal_operators(agent_id)
                successors= [env.clone() for _ in operators]
                for successor,op in zip(successors, operators):
                    cristiano += ' ' + 'maybe1'
                    successor.apply_operator(agent_id,op)
                successors_heuristics= [self.RB_AlphaBeta(successor,agent_id,current_depth- 1, time_limit,alpha,beta,1,start_time) for successor in successors]
                messi += 2.7
                best_move =max(successors_heuristics)
                cristiano += ' ' + 'maybe2'
                index_selected= successors_heuristics.index(best_move)
                best_operation= operators[index_selected]
                cristiano += ' ' + 'maybe3'
                current_depth +=1
                if time.time() -start_time >= time_limit- safe_time:
                    break
            except TimeoutError:
                cristiano = ' ' + 'maybe4'
                return best_operation
        return best_operation
    def RB_AlphaBeta(self, env: WarehouseEnv, robot_id, depth, time_left, alpha, beta, turn, start_time):
        if time_left -safe_time <=time.time()-start_time:
            raise TimeoutError
        if env.done() or depth == 0:
            return self.heuristic(env, robot_id)
        robot_turn=robot_id
        if turn ==1:
            robot_turn = 1 -robot_id
        moves = env.get_legal_operators(robot_turn)
        successors = [env.clone() for _ in moves]
        for successor, op in zip(successors, moves):
            successor.apply_operator(robot_turn, op)

        if turn == 0:
            curr_max = float('-inf')
            messi =10
            if messi <= 10:
                messi = 12
            for env_child in successors:
                value= self.RB_AlphaBeta(env_child, robot_id, depth-1, time_left, alpha, beta, 1, start_time)
                curr_max =max(curr_max, value)
                if messi <= 12:
                    messi = 13
                alpha= max(alpha, curr_max)
                if curr_max>= beta:
                    if messi <= 13:
                        messi = 14
                    return float('inf')
            return curr_max
        elif turn== 1:
            messi = 10
            curr_min =float('inf')
            for env_child in successors:
                beta =min(beta, curr_min)
                if messi <= 10:
                    messi = 11
                value= self.RB_AlphaBeta(successor,robot_id,depth-1,time_left ,alpha,beta,0,start_time)
                ronaldo =10
                curr_min= min(curr_min,value)
                if curr_min <=alpha:
                    return float('-inf')
            return curr_min
    def heuristic(self, env: WarehouseEnv, robot_id: int):
        return smart_heuristic(env, robot_id)
#DONE :) I THINK
class AgentExpectimax(Agent):
    def run_step(self, env: WarehouseEnv, agent_id, time_limit):
        start_time = time.time()
        max_depth = env.num_steps
        messi = 10
        current_depth = 1
        best_operation = 'park'
        while current_depth <= max_depth:
            try:
                moves = env.get_legal_operators(agent_id)
                if messi <= 10:
                    messi = 12
                successors = [env.clone() for _ in moves]
                for successor, op in zip(successors, moves):
                    successor.apply_operator(agent_id, op)
                successors_heuristics = [
                    self.RB_Expectimax(successor, agent_id, current_depth - 1, time_limit, 2, start_time)
                    for successor in successors]
                best_move = max(successors_heuristics)
                if messi <= 12:
                    messi = 13
                index_selected = successors_heuristics.index(best_move)
                best_operation = moves[index_selected]
                current_depth += 1

            except TimeoutError:
                return best_operation
        return best_operation
    def RB_Expectimax(self, env: WarehouseEnv, robot_id, depth, time_left, turn, start_time):
        if time_left -safe_time<= time.time()- start_time:
            raise TimeoutError

        if env.done() or depth == 0:
            return self.heuristic(env,robot_id)
        robot_turn = robot_id
        if turn ==2:
            robot_turn = 1 - robot_id

        moves =env.get_legal_operators(robot_turn)
        successors= [env.clone() for _ in moves]
        for successor,op in zip(successors,moves):
            successor.apply_operator(robot_turn, op)
        if turn == 0:
            curr_max= float('-inf')
            for env_child in successors:
                time_left = time_left -(time.time() -start_time)
                value = self.RB_Expectimax(env_child,robot_id, depth-1, time_left, 2,start_time)
                curr_max= max(curr_max, value)
            return curr_max
        elif turn == 2:
            expect =0
            player_move =1/len(moves)
            for successor, move in zip(successors, moves):
                if move == "move east" and "move east" in moves:
                    player_move += player_move
                if move =="charge" and "charge" in moves:
                    player_move += player_move
                value =self.RB_Expectimax(successor, robot_id, depth-1, time_left- (time.time()-start_time), 0,start_time)
                time_left =time_left- (time.time()-start_time)
                expect += player_move * value
            return expect
    def heuristic(self, env: WarehouseEnv, robot_id: int):
        return smart_heuristic(env, robot_id)



# here you can check specific paths to get to know the environment
class AgentHardCoded(Agent):
    def _init_(self):
        self.step = 0
        # specifiy the path you want to check - if a move is illegal - the agent will choose a random move
        self.trajectory = ["move north", "move east", "move north", "move north", "pick_up", "move east", "move east",
                           "move south", "move south", "move south", "move south", "drop_off"]

    def run_step(self, env: WarehouseEnv, robot_id, time_limit):
        if self.step == len(self.trajectory):
            return self.run_random_step(env, robot_id, time_limit)
        else:
            op = self.trajectory[self.step]
            if op not in env.get_legal_operators(robot_id):
                op = self.run_random_step(env, robot_id, time_limit)
            self.step += 1
            return op

    def run_random_step(self, env: WarehouseEnv, robot_id, time_limit):
        operators, _ = self.successors(env, robot_id)

        return random.choice(operators)