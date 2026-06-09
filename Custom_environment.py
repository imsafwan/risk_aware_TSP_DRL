# -*- coding: utf-8 -*-
"""
Created on Mon Oct  2 16:26:52 2023

@author: safwan
"""


'''

v5: stochastic fuel consumption + fails to land on UGV makes the mission fail


'''


import os
import gym
from gym import spaces
import numpy as np
import networkx as nx
import importlib.util
#from ortools.sat.python import cp_model
#import matplotlib.pyplot as plt
import pandas as pd
import time
#from ortools.constraint_solver import routing_enums_pb2
#from ortools.constraint_solver import pywrapcp
import math
import random
import gym
from gym import spaces
from torch.autograd.profiler import profile, record_function
import torch
import csv
from termcolor import cprint
from scipy.optimize import fsolve


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class scenario(): 
    
     
         
         
     def __init__(self, csv):
         
         self.df = pd.read_csv(csv)
         self.ugv_data_points = [(self.df['UGV_X'][i], self.df['UGV_Y'][i]) for i in range(len(self.df['UGV_X']))]
         self.uav_fuel = 150000
         self.batch_size = 256
         
         G = nx.Graph()
         
         for coord in self.ugv_data_points:
                 G.add_node(coord)
         # Add edges with weights
         for i in range(0,6):
                  weight = int(np.sqrt((self.ugv_data_points[i+1][0] - self.ugv_data_points[i][0])**2 + (self.ugv_data_points[i+1][1] - self.ugv_data_points[i][1])**2)*5280)
                  G.add_edge(self.ugv_data_points[i], self.ugv_data_points[i+1], weight=weight)
         for i in range(7,18):
                  weight = int(np.sqrt((self.ugv_data_points[i+1][0] - self.ugv_data_points[i][0])**2 + (self.ugv_data_points[i+1][1] - self.ugv_data_points[i][1])**2)*5280)
                  G.add_edge(self.ugv_data_points[i], self.ugv_data_points[i+1], weight=weight)
         for i in range(19,29):
                  weight = int(np.sqrt((self.ugv_data_points[i+1][0] - self.ugv_data_points[i][0])**2 + (self.ugv_data_points[i+1][1] - self.ugv_data_points[i][1])**2)*5280)
                  G.add_edge(self.ugv_data_points[i], self.ugv_data_points[i+1], weight=weight)
                  
         nodes_list = list(G.nodes())
         dist_matrix = np.zeros((len(nodes_list), len(nodes_list)))

         # Fill the distance matrix
         for i, node1 in enumerate(nodes_list):
             for j, node2 in enumerate(nodes_list):
                 try:
                     dist_matrix[i][j] = nx.shortest_path_length(G, source=node1, target=node2, weight='weight')
                 except nx.NetworkXNoPath:
                     dist_matrix[i][j] = float('inf')  # or some large number
         
         
         self.dist_matrix = dist_matrix
         self.nodes_list = nodes_list
         


     def cu_dis1(self, node1, node2):
            
        cu_dis, A = self.dist_matrix, self.nodes_list
        A_tensor = torch.tensor(A, dtype=torch.float32).unsqueeze(0).repeat(node1.size(0), 1, 1).to(device)  # [B, N, d]
        match1 = (A_tensor == node1.unsqueeze(1)).all(-1)  # [B, N]
        valid1, ix1 = match1.max(1)  # [B]
        match2 = (A_tensor == node2.unsqueeze(1)).all(-1)  # [B, N]
        valid2, ix2 = match2.max(1)  # [B]
        cu_dis_tensor = torch.tensor(cu_dis, dtype=torch.float32).to(device)  # [N, N]
        distances_tensor = torch.zeros(node1.size(0), dtype=torch.float32, device=device)
        valid_indices = valid1 & valid2
        distances_tensor[valid_indices] = cu_dis_tensor[ix1[valid_indices], ix2[valid_indices]]
        #cprint(distances_tensor[0], 'green', attrs = ['bold'])
        return distances_tensor
                       
                        
                  
                        
                       

class UAV_UGV_Env(gym.Env):
    
    
    def __init__(self):
        
        
         '''-------------------------------------------------------------------''' 
        
         self.scene = scenario('ugv_road.csv')
         self.batch_size = self.scene.batch_size
         self.uav_speed = 12*3.28084  #constant
         self.ugv_speed = 15  #constant
         
         
         self.max_planning_horizon = 250*60                                    #constant
         self.prv_action = [None] * self.batch_size                            #initialize
         self.uav_fuel_constant = 150000                                       # to normalize fuel at every step
         
         '''-------------------------------------------------------------------'''
         
         self.uav_mission_points = torch.rand( 100, 2, device = device)                           # tensor [N, d]
         self.ugv_mission_points = torch.rand( 100, 2, device = device)                           # tensor [N, d] 
         self.all_mission_points = torch.cat([self.uav_mission_points, self.ugv_mission_points], dim=0)                    # tensor [N, d] 
         self.unique_mission_points = torch.cat([self.uav_mission_points, self.ugv_mission_points], dim=0)                  # tensor [1, N_unique, d]
         self.encoder_mission_space = torch.rand(self.batch_size, 100, 3, device = device) 
         self.uav_fuel_limit = torch.full((self.batch_size,), 150000.0, dtype=torch.float32, device = device)               # tensor [B]
         self.uav_fuel = torch.full((self.batch_size,), 150000.0, dtype=torch.float32, device = device)                     # tensor [B]
         self.uav_pos_coord = torch.stack([self.uav_mission_points[-1]] * self.batch_size)                                  # tensor [B, d]
         self.ugv_pos_coord = torch.stack([self.ugv_mission_points[0]] * self.batch_size)                                   # tensor [B, d]
         self.refuel_stop = torch.stack([self.ugv_mission_points[0]] * self.batch_size)                                     # [B,d]
         self.depot_index = torch.stack([self.uav_mission_points[-1]] * self.batch_size)   
         self.mission_status = torch.zeros(self.batch_size, len(self.unique_mission_points[0]), device = device)            # tensor [B, N]
         self.mission_time_elapsed = torch.zeros(self.batch_size, device = device)                                          # tensor [B, N] 
         self.infeasibility = torch.zeros(self.batch_size, device = device).bool()                                          # tensor [B]
         self.recharging_location = torch.zeros(self.batch_size, device = device).bool()                                    # tensor [B]
         self.last_score = torch.zeros(self.batch_size, len(self.unique_mission_points[0]), device = device)                # tensor [B, N]
         self.refuel_stop_time = torch.zeros(self.batch_size, device = device)                                              # tensor [B]
         
         ''' although it is initialized here they will get overidden by reset function '''
         
         
         
         
         
         

    def calculate_distances(self, p1, p2):
          # To do: replace with eu_dis1   Compute Euclidean distance between two sets of points
         return torch.norm((p1 - p2), dim=-1) * 5280 
    
    def eu_dis1(self, a, b):
       
       a = a.unsqueeze(1)
       b = b.unsqueeze(1)
       diff = a - b
       distance = torch.norm(diff, dim=2) * 5280
       return distance.permute(1,0)[0]
   
    
        
    def step(self, task_loc_action, step):
        

        
        action_indices = task_loc_action
        self.prv_action = task_loc_action
 
        batch_size = self.batch_size
        assert batch_size == task_loc_action.size(0)
        
        
        

        #------------ action coordinates ---------- #
        
        is_refuel_stop = action_indices < len(self.ugv_mission_points[0])      # action : recharge
        
        is_refuel_stop = is_refuel_stop.unsqueeze(-1)
        is_visit_point = (action_indices >= len(self.ugv_mission_points[0]))   # action: visiting mission points
        is_visit_point = is_visit_point.unsqueeze(-1)


        if self.encoder_mission_space.shape[0] != batch_size:
               self.encoder_mission_space = self.encoder_mission_space.repeat(batch_size, 1, 1)
                  
        temp_refuel_points = self.encoder_mission_space[:, :, :2].clone() 
        refuel_coords = torch.where(is_refuel_stop, temp_refuel_points[torch.arange(batch_size, device = device), action_indices], torch.zeros(action_indices.shape[0], 2, device = device))
        visit_coords = torch.where(is_visit_point, temp_refuel_points[torch.arange(batch_size, device = device), action_indices], torch.zeros(action_indices.shape[0], 2, device = device))
        
        
        action_coords = refuel_coords + visit_coords                            # action coordinates [B, 2]
       
        # ------- unique action indices ------ #
        
        expanded_action_coords = action_coords.unsqueeze(1)
        matches = torch.all(self.unique_mission_points == expanded_action_coords, dim=-1)  # Shape: [B, N]
        matches_int = matches.int()
        unique_action_indices = torch.argmax(matches_int, dim=-1)                          # indices of action shape [B]
        assert batch_size == len(unique_action_indices)
        
        
        
        is_refuel_stop = is_refuel_stop.any(dim=1)
        is_visit_point = is_visit_point.any(dim=1)
        
        
        # ------- effect of actions --------- #
        
        
        
        epsilon = 1e-6
        step_elapsed_times = torch.norm((action_coords - self.uav_pos_coord), dim=1)* 5280 / (self.uav_speed+epsilon )
        
        uav_weight = 2.3  # Example weight in kg
        # Weibull distribution parameters for wind speed
        a = 3.0  # Characteristic wind speed in m/s
        b = 3    # Shape parameter
        # Sample wind speed from Weibull distribution
        wind_speed = torch.from_numpy(np.array([np.random.weibull(b) * a])).to(device)
        # Sample wind direction uniformly from [0, 360) degrees
        wind_direction = torch.from_numpy(np.array([np.random.uniform(0, 360)])).to(device)
        #print('wind spped---->', wind_speed)
        #print('wind direction----->', wind_direction)
        # Convert wind direction to radians
        wind_direction_rad = torch.deg2rad(wind_direction)
        #print('UAV speed ft/sec-->', self.uav_speed[0], '\n')
        # UAV ground speed (assumed constant)
        uav_speed = self.uav_speed*0.3048 # to m/s
        # Calculate airspeed v∞ = |v_g + cos(−ψ) * wind_speed|
        airspeed = torch.abs(uav_speed + torch.cos(-wind_direction_rad) * wind_speed)
        
        
        #print('UAV speed-->', uav_speed[0], '\n')
        #print('air speed --->', airspeed[0])
        b0, b1, b2, b3, b4, b5 = -88.77,3.53,-0.42, 0.043, 107.5,-2.74
        
        
        # Calculate power consumption using the polynomial model
        fuel_consumption_rate = (b0 + b1 * airspeed + b2 * airspeed**2 +
                             b3 * airspeed**3 + b4 * uav_weight + 
                             b5 * airspeed * uav_weight)
        
        
        
        
        
        #print('Fuel consumption rate-->', fuel_consumption_rate[0])
        #print('Fuel consumption rate at fv-->', fuel_consumption_rate_fv[0])
        #print('Step elapsed time --->', step_elapsed_times[0])
        #print('Consumed fuel ---->', (step_elapsed_times * fuel_consumption_rate).int()[0] )
        
        
        

        self.uav_fuel -= (step_elapsed_times * fuel_consumption_rate).int() # fuel depletion
        
        
        fuel_depleted_mask = self.uav_fuel < 0   # Check for fuel levels less than zero for each batch instance
        
        
        
        
        #print(self.uav_fuel[0])
        
        self.failure_cases_fuel = torch.where(fuel_depleted_mask, torch.ones(batch_size, device = device), torch.zeros(batch_size, device = device)).bool()
        
        
        
        recharge_time = torch.where(is_refuel_stop, ((150000 - self.uav_fuel)/311), torch.zeros_like(action_indices).float().to(device))
        
        mask = (is_refuel_stop == True)

        self.refuel_stop_time[mask] =  self.refuel_stop_time[mask] + (self.scene.cu_dis1(self.refuel_stop, action_coords)/self.ugv_speed)[mask]
        
        
        waiting_time = torch.where(is_refuel_stop, ( self.refuel_stop_time - (self.mission_time_elapsed + step_elapsed_times) ) , torch.zeros_like(action_indices, device = device).float())  # waiting time of UAV 
        waiting_time = torch.clamp(waiting_time, min=0)   # if UGV arrives earlier UAV will have no waiting time

        #waiting_time_failure_mask = waiting_time > 0

        # Combine fuel depletion failures and waiting time failures
        #self.failure_cases_1 = torch.logical_or(self.failure_cases_fuel, waiting_time_failure_mask)
        self.failure_cases = torch.logical_or(self.failure_cases, self.failure_cases_fuel)
       
        
        
        step_elapsed_times = step_elapsed_times + recharge_time + waiting_time # accounts for recharging time
        
        
        
        exceeded_indices = torch.where(self.mission_time_elapsed > self.max_planning_horizon)[0]
        if exceeded_indices.numel() > 0:
               step_elapsed_times[exceeded_indices] = 0
               
        
        step_elapsed_times[self.failure_cases] = 0
        
        
        # -------- reward collection -------- #

        reward_collect = step_elapsed_times/60
   
        # ----------- update state --------- #
        
        
        self.mission_status[torch.arange(self.batch_size), unique_action_indices] = 1 # updates age period of visited mission points as 0
        self.mission_time_elapsed = self.mission_time_elapsed + step_elapsed_times  # mission time elapsed
        
        self.uav_pos_indices = task_loc_action.unsqueeze(1) 
        self.uav_pos_coord = action_coords
        self.ugv_pos_coord = action_coords
        
        
        
        is_refuel_stop_corrected = is_refuel_stop & ~self.failure_cases  # Only refuel where fuel is not depleted AND there's no failure
        
        self.uav_fuel[is_refuel_stop_corrected] = torch.full((self.batch_size,), 150000.0, dtype=torch.float32).to(device)[is_refuel_stop_corrected]
        
        self.recharging_location[is_visit_point] = torch.ones(self.batch_size).bool().to(device)[is_visit_point]    #   in those instances where after visiting self.recharging_location becomes false
        self.recharging_location[is_refuel_stop] = torch.zeros(self.batch_size).bool().to(device)[is_refuel_stop]   #   in those instances where after recharging self.recharging_location becomes false
        
        
        
        self.refuel_stop[mask] = action_coords[mask]
        self.refuel_stop_time[mask] = self.mission_time_elapsed.clone()[mask]
        
        

        # --------- reward from step ---------- #
        
        exceeded_indices = torch.where(self.done_completely == 1)[0]
        if exceeded_indices.numel() > 0:
               step_elapsed_times[exceeded_indices] = 0
               reward_collect[exceeded_indices] = 0
               
        
        
        rewards = reward_collect 
        
        
        
        # -------- call state ------- #
        
        states = self.get_observation() 
        exceeded_indices = torch.where(self.done_completely == 1)[0]
        
        if exceeded_indices.numel() > 0:
            shrink = exceeded_indices.shape[0] 
        else :
            shrink = 0
        
        
        step_condition = torch.tensor([step > 50], dtype=torch.bool, device = device)
        shrink_condition = torch.tensor([shrink > int(batch_size*0.90)], dtype=torch.bool, device = device)
        
        mask_Re = (is_refuel_stop == True)
        dones = torch.logical_and(torch.all(self.mission_status == 1, dim=1), mask_Re)
        
        
       
        
        dones = torch.logical_or(dones, self.failure_cases)
        
        
        
        #print('mission status---->', self.mission_status[0])
        #print('done completely-->', self.done_completely[0])
        #print('Failure cases--->', self.failure_cases[0])
        
        self.done_completely = dones.clone().int()
        
        
        
        
        
        if self.done_completely[0] == 1 and self.failure_cases[0].int() == 0 :
            cprint('<------------------Done sucessfully-------------------->', 'yellow', attrs = ['bold'])
            
            
            
        

        dones = torch.logical_or(dones, step_condition)
        dones = torch.logical_or(dones, shrink_condition)
        dones = dones.to(device)
        
        rewards = rewards.to(device)
        
        if dones.all():
           
           for i, time in enumerate(self.mission_time_elapsed):
               if time == 0:
                  cprint(f"Instance {i} has a value of zero", 'cyan', attrs = ['bold'] )
                  assert self.failure_cases[i] == True
                  
        

        
        info = {}  
       

 
        return states, rewards, dones, info





    def reset(self, input):
       
    
         self.uav_mission_points =  input['uav loc']          # tensor [B, N, d]
         self.batch_size = self.uav_mission_points.size(0)
         
         
         self.ugv_mission_points=   input ['ugv loc']           # tensor [B, N, d]
         
         
         
         self.unique_mission_points = input['unique loc']     # tensor [B, N, d]
         
         self.encoder_mission_space = input['encoder space']  # tensor [B, N, d]

         
         depot_ix = input['depot'].clone()              # [B, 1]
         self.depot_index = depot_ix
         self.uav_pos_coord = input['ugv loc'][torch.arange(self.batch_size).unsqueeze(1),depot_ix].squeeze(1)      # tensor [B, d]
         self.ugv_pos_coord = input['ugv loc'][torch.arange(self.batch_size).unsqueeze(1),depot_ix].squeeze(1)      # tensor [B, d]
         self.refuel_stop =   input['ugv loc'][torch.arange(self.batch_size).unsqueeze(1),depot_ix].squeeze(1)      # tensor [B, d]   

         self.uav_pos_indices = depot_ix                 # tensor [B,1] 
         self.uav_fuel_limit = torch.full((self.batch_size,), 150000.0, dtype=torch.float32, device = device)               # tensor [B]
         self.uav_fuel = torch.full((self.batch_size,), 150000.0, dtype=torch.float32, device = device)                     # tensor [B]
         self.refuel_stop_time = torch.zeros(self.batch_size, device = device)      
        
             
  
         self.mission_status = torch.zeros_like(self.unique_mission_points, device = device)[:,:,0]  # tensor [B, N]
         self.mission_time_elapsed = torch.zeros(self.batch_size, device = device)                   # tensor [B] 
         self.infeasibility = torch.zeros(self.batch_size, device = device).bool()                   # tensor [B]
         self.recharging_location = torch.zeros(self.batch_size, device = device).bool()             # tensor [B]
         self.last_score = torch.zeros_like(self.unique_mission_points, device = device)[:,:,0]      # tensor [B, N]
         self.prv_action = [None] * self.batch_size                                                  # initialize
         self.checking1 = [None] * self.batch_size 
         
         self.done_completely = torch.zeros(self.batch_size, device = device)
         state = self.get_observation()
         batch_size = self.batch_size
         self.failure_cases = torch.zeros(batch_size, dtype=torch.bool, device=device)
         
         return state
    
    
    
    
    def get_observation(self):
       return (self.uav_pos_indices, self.uav_fuel, self.mission_status)

            
        
    
    def feasible_task_point_action(self):
        
       batch_size = self.batch_size
       N = self.encoder_mission_space.shape[1]
       assert batch_size == self.uav_pos_coord.size(0)

       if self.ugv_mission_points.dim() == 2:
                 self.ugv_mission_points = self.ugv_mission_points.unsqueeze(0).repeat(batch_size, 1, 1)   # [B, N, d ]
                 
       if self.uav_mission_points.dim() == 2:
              self.uav_mission_points = self.uav_mission_points.unsqueeze(0).repeat(batch_size, 1, 1)  # [B, N, d ]
              
              
              
       # ----- feasible masking 1 -----#
       #------- mission points that are already visited not need to be visited --------#
       
       repeated_feasible_region = (self.mission_status != 1).to(device).int()       
       tensor1 = torch.ones([batch_size, len(self.ugv_mission_points[0])], device=device) # road network points are always available
       repeated_feasible_region = torch.cat((tensor1, repeated_feasible_region), dim=1)  # [ B, N]

       #--------feasible masking 2-----------#
       #----mission points that can fail the uav to reach any refuel stop in next step should be masked out -----#
       
       action_positions = self.encoder_mission_space[:,:,:2]
       expanded_uav_pos = self.uav_pos_coord.unsqueeze(1).expand(-1, N, -1)
       dist_to_uav_nodes = self.calculate_distances(expanded_uav_pos, action_positions)
       action_positions_expanded = action_positions.unsqueeze(2)  # Shape: [B, N, 1, 2]
       ugv_positions_expanded = self.ugv_mission_points.unsqueeze(1)  # Shape: [B, 1, N, 2]
       dist_to_ugv_nodes = self.calculate_distances(action_positions_expanded, ugv_positions_expanded)  # Shape: [B, N, N]
       min_dist_to_ugv,  min_ugv_indices = torch.min(dist_to_ugv_nodes, dim=2) #[0]  # Shape: [B, N]
       total_distance = dist_to_uav_nodes + min_dist_to_ugv
       
       
       best_endurance_speed =  self.uav_speed #ft/s
       uav_weight = 2.3  
       
       uav_speed = torch.tensor(self.uav_speed/3.28084)  # UAV speed as a tensor
       
       wind_speed = torch.tensor(2.70)  # Wind speed as a tensor
       wind_direction_rad = torch.tensor(3.14159)  # Example value in radians (equivalent to 180 degrees)
        
       
       airspeed = torch.abs(uav_speed + torch.cos(-wind_direction_rad) * wind_speed)
       
       

       # Polynomial model coefficients (example values)
       b0, b1, b2, b3, b4, b5 = -88.77,3.53,-0.42, 0.043, 107.5,-2.74
     
       # Calculate power consumption using the polynomial model
       fuel_consumption_rate = (b0 + b1 * airspeed + b2 * airspeed**2 +
                      b3 * airspeed**3 + b4 * uav_weight + 
                      b5 * airspeed * uav_weight)
       
       
       
       
       return_feasible_region = (torch.ceil((total_distance/ best_endurance_speed)*fuel_consumption_rate) <= (self.uav_fuel.unsqueeze(1)).int()).to(device) 
       
       # -------- combine the masks -----------#
       
       
                                                                     
       feasible_mask = torch.zeros(batch_size, self.encoder_mission_space.shape[1], device = device)
       feasible_mask[:,:] = return_feasible_region*repeated_feasible_region
       
       #---------------------------------------#

       
       rows_with_all_zeros = ~torch.any(feasible_mask, dim=1)
       rows_with_all_zeros_indices = torch.where(rows_with_all_zeros)[0]
       if torch.any(rows_with_all_zeros):
           feasible_mask[rows_with_all_zeros_indices, :] = 0
           feasible_mask[rows_with_all_zeros_indices, self.prv_action[rows_with_all_zeros_indices]] = 1
       
         
       a = feasible_mask.clone()
       
       
       assert torch.any(feasible_mask, dim=1).all(), "A row with all zeros (False) found in the mask."
       
       
       
       ugv_indices = torch.where(~self.recharging_location)[0].to(device)
       ugv_slice = slice(0, len(self.ugv_mission_points[0]))
       feasible_mask[ugv_indices, ugv_slice] = torch.zeros(batch_size, len(self.ugv_mission_points[0]), device = device)[ugv_indices]   # makes sure after recharging visiting action is performed
       

       
       rows_with_all_zeros = ~torch.any(feasible_mask, dim=1)
       if torch.any(rows_with_all_zeros):
             rows_with_all_zeros_indices = torch.where(rows_with_all_zeros)[0]
             feasible_mask[rows_with_all_zeros_indices] = a.clone()[rows_with_all_zeros_indices]
             
             
             
       
             
       # when all points are visited UAV needs to return to UGV       
       exceeded_indices = torch.where(torch.all(self.mission_status == 1, dim=1))[0]
       if exceeded_indices.numel() > 0:
         feasible_mask[exceeded_indices, :] = 0 
         feasible_mask[exceeded_indices, ugv_slice] = return_feasible_region.float()[exceeded_indices, ugv_slice]
         
       
       rows_with_all_zeros = ~torch.any(feasible_mask, dim=1)
       rows_with_all_zeros_indices = torch.where(rows_with_all_zeros)[0]
       if torch.any(rows_with_all_zeros):
           feasible_mask[rows_with_all_zeros_indices, :] = 0
           feasible_mask[rows_with_all_zeros_indices, self.prv_action[rows_with_all_zeros_indices]] = 1

       
       
       assert torch.any(feasible_mask, dim=1).all(), "A row with all zeros (False) found in the mask."
       
       
       
       
       if self.prv_action != [None]* self.batch_size :
           feasible_mask[torch.arange(self.batch_size, device=device), self.prv_action] = 0 # same action in avoided
           f_mask = self.prv_action < len(self.ugv_mission_points[0])                       # same refuel action = same visit action is avoided
           indices = torch.arange(self.batch_size, device=device)[f_mask]
           feasible_mask[indices, self.prv_action[indices] + len(self.ugv_mission_points[0])] = 0
           
       rows_with_all_zeros = ~torch.any(feasible_mask, dim=1)
       rows_with_all_zeros_indices = torch.where(rows_with_all_zeros)[0]
       if torch.any(rows_with_all_zeros):
           feasible_mask[rows_with_all_zeros_indices, :] = 0
           feasible_mask[rows_with_all_zeros_indices, self.prv_action[rows_with_all_zeros_indices]] = 1

       
       
       assert torch.any(feasible_mask, dim=1).all(), "A row with all zeros (False) found in the mask." 
       
       
       exceeded_indices = torch.where(self.failure_cases == 1)[0]
       if exceeded_indices.numel() > 0:
          feasible_mask[exceeded_indices, :] = 0
          feasible_mask[exceeded_indices, self.prv_action[exceeded_indices]] = 1
       
       
       
       exceeded_indices = torch.where(self.done_completely == 1)[0]
       if exceeded_indices.numel() > 0:
         feasible_mask[exceeded_indices, :] = 0
         feasible_mask[exceeded_indices, self.prv_action[exceeded_indices]] = 1
    
       assert torch.any(feasible_mask, dim=1).all(), "A row with all zeros (False) found in the mask."
       
       
       

       return feasible_mask
   
    

































