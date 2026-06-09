import numpy as np
import torch
import pandas as pd
import networkx as nx
import random
import pickle


def find_coordinate_index(coordinate_list, target_coordinate):
    
    # Convert both the coordinate list and the target to numpy arrays
    coordinates_np = np.array(coordinate_list)
    target_np = np.array(target_coordinate)

    # Iterate through the list of coordinates to find the target
    for idx, coord in enumerate(coordinates_np):
        if np.allclose(coord, target_np, atol=1e-4):  # Comparing with some tolerance
            return idx
    
    return -1 


# Load UGV road network
df = pd.read_csv('ugv_road.csv')
ugv_data_points = [(df['UGV_X'][i], df['UGV_Y'][i]) for i in range(len(df['UGV_X']))]



G = nx.Graph()
for coord in ugv_data_points:
     G.add_node(coord)
# Add edges with weights
for i in range(0,6):
      weight = int(np.sqrt((ugv_data_points[i+1][0] - ugv_data_points[i][0])**2 + (ugv_data_points[i+1][1] - ugv_data_points[i][1])**2)*1609.34)
      G.add_edge(ugv_data_points[i], ugv_data_points[i+1], weight=weight)
for i in range(7,18):
      weight = int(np.sqrt((ugv_data_points[i+1][0] - ugv_data_points[i][0])**2 + (ugv_data_points[i+1][1] - ugv_data_points[i][1])**2)*1609.34)
      G.add_edge(ugv_data_points[i], ugv_data_points[i+1], weight=weight)
for i in range(19,29):
      weight = int(np.sqrt((ugv_data_points[i+1][0] - ugv_data_points[i][0])**2 + (ugv_data_points[i+1][1] - ugv_data_points[i][1])**2)*1609.34)
      G.add_edge(ugv_data_points[i], ugv_data_points[i+1], weight=weight)
for i in range(30,38):
      weight = int(np.sqrt((ugv_data_points[i+1][0] - ugv_data_points[i][0])**2 + (ugv_data_points[i+1][1] - ugv_data_points[i][1])**2)*1609.34)
      G.add_edge(ugv_data_points[i], ugv_data_points[i+1], weight=weight)


def find_closest_node(node, G, tolerance=0.0000001):
    """
    Finds the closest node in the graph G to the given node within the tolerance.
    """
    rounded_node = (round(node[0], 2), round(node[1], 2))
    for graph_node in G.nodes:
        if np.isclose(rounded_node[0], graph_node[0], atol=tolerance) and np.isclose(rounded_node[1], graph_node[1], atol=tolerance):
            return graph_node
    raise nx.NodeNotFound(f"Node {rounded_node} not found in graph G with tolerance {tolerance}")


# Calculate the shortest path distance between two UGV nodes
def cu_dis1(node1, node2, G):
    """
    Calculates the shortest path distance between two nodes in graph G with tolerance for node matching.
    """
    # Find the closest matching nodes in the graph
    try:
        closest_node1 = find_closest_node(node1, G)
        closest_node2 = find_closest_node(node2, G)
        assert round(closest_node1[0]-node1[0],2) == 0.0
        assert round(closest_node1[1]-node1[1],2) == 0.0
        assert round(closest_node2[0]-node2[0],2) == 0.0
        assert round(closest_node2[1]-node2[1],2) == 0.0
        
    except nx.NodeNotFound as e:
        print(f"Error: {e}")
        print(f"Node1: {node1}, Node2: {node2}")
        return None  # Or handle this case appropriately

    # Once the closest nodes are found, calculate the shortest path distance
    path = nx.shortest_path(G, source=closest_node1, target=closest_node2, weight='weight')
    distance = sum(G[path[i]][path[i + 1]]['weight'] for i in range(len(path) - 1))
    return distance


def calculate_fuel_consumption_fixed(uav_speed, uav_weight):
    wind_speed = 2.70
    wind_direction = 3.14
    wind_direction_rad = np.deg2rad(wind_direction)
    airspeed = np.abs(uav_speed + np.cos(-wind_direction_rad) * wind_speed)
    b0, b1, b2, b3, b4, b5 = -88.77, 3.53, -0.42, 0.043, 107.5, -2.74
    fuel_consumption_rate = (b0 + b1 * airspeed + b2 * airspeed**2 +
                             b3 * airspeed**3 + b4 * uav_weight + 
                             b5 * airspeed * uav_weight)
    return fuel_consumption_rate

# Calculate fuel consumption based on wind conditions
def calculate_fuel_consumption(uav_speed, uav_weight, wind_speed=None, wind_direction=None):
    if wind_speed is None:
        wind_speed = np.random.weibull(3) * 3  # Weibull distribution for wind speed
    if wind_direction is None:
        wind_direction = np.random.uniform(0, 360)  # Uniform distribution for wind direction

    wind_direction_rad = np.deg2rad(wind_direction)
    airspeed = np.abs(uav_speed + np.cos(-wind_direction_rad) * wind_speed)

    # Polynomial model coefficients
    b0, b1, b2, b3, b4, b5 = -88.77, 3.53, -0.42, 0.043, 107.5, -2.74
    fuel_consumption_rate = (b0 + b1 * airspeed + b2 * airspeed**2 + b3 * airspeed**3 + b4 * uav_weight + b5 * airspeed * uav_weight)

    return fuel_consumption_rate, airspeed, wind_speed, wind_direction

# Calculate Euclidean distance between two points
def calculate_distance(point1, point2):
    return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) * 1609.34  # Convert to meters


def nearest_neighbor(uav_position, waypoints):
    nearest_wp = None
    min_distance = float('inf')
    for wp in waypoints:
        dist = calculate_distance(uav_position, wp)
        if dist < min_distance:
            min_distance = dist
            nearest_wp = wp
    return nearest_wp, min_distance

# Risk-aware NN algorithm with UGV rendezvous and mission completion logic
def risk_aware_nn(uav_position, last_rend_pos, last_rend_time, mission_points, fuel_level, ugv_points):
    route = []
    indi = []
    index_route = []
    total_mission_time = 0
    remaining_points = mission_points.tolist()
    last_action_recharging = False  # Track whether the last action was recharging

    while remaining_points:

        if fuel_level < 0:
            print(f"Mission failed! UAV ran out of fuel. Fuel level: {fuel_level:.2f}")
            mission_success = False
            return route, total_mission_time, fuel_level, mission_success

        
        if fuel_level < fuel_threshold:
            nearest_ugv, dist_to_recharge = nearest_neighbor(uav_position, ugv_points)
            fuel_consumption_rate, _, _, _ = calculate_fuel_consumption(uav_speed, uav_weight)
            time_to_recharge = dist_to_recharge / uav_speed
            fuel_level -= (dist_to_recharge / uav_speed) * fuel_consumption_rate

            if fuel_level < 0:
                print(f"Mission failed! UAV ran out of fuel while heading to UGV. Fuel level: {fuel_level:.2f}")
                mission_success = False
                return route, total_mission_time, fuel_level, mission_success

            # Refuel at UGV
            ugv_arrival_time = last_rend_time + cu_dis1(tuple(last_rend_pos), tuple(nearest_ugv), G) / ugv_speed
            uav_arrival_time = total_mission_time + time_to_recharge
            waiting_time = max(0, ugv_arrival_time - uav_arrival_time)

            refuel_time = ((150000 - fuel_level) / recharging_rate)

            total_mission_time = uav_arrival_time + waiting_time + refuel_time
            uav_position = nearest_ugv
            indi.append(True)
            route.append(nearest_ugv)
            index_route.append(find_coordinate_index(mission_points, nearest_ugv))
            fuel_level = 150000  # Reset fuel to full after recharging

            last_rend_pos = nearest_ugv
            last_rend_time = total_mission_time
            last_action_recharging = True  # Mark that the last action was recharging
            continue

        # Mission point selection logic with fixed wind for refuel stop check
        best_wp = None
        best_total_distance = float('inf')
        best_fuel_consumption = None

        # Loop through remaining mission points
        for wp in remaining_points:
            dist_to_wp = calculate_distance(uav_position, wp)
            nearest_ugv_to_wp, dist_to_ugv_from_wp = nearest_neighbor(wp, ugv_points)

            total_distance = dist_to_wp + dist_to_ugv_from_wp

            # Calculate fuel consumption using fixed wind velocity
            fuel_consumption_rate = calculate_fuel_consumption_fixed(uav_speed, uav_weight)
            fuel_consumption_to_wp = (dist_to_wp / uav_speed) * fuel_consumption_rate
            fuel_consumption_to_ugv = (dist_to_ugv_from_wp / uav_speed) * fuel_consumption_rate
            total_fuel_consumption = fuel_consumption_to_wp + fuel_consumption_to_ugv

            # Check if the UAV has enough fuel for the trip to the mission point and then to the refuel stop
            if total_fuel_consumption <= fuel_level:
                if total_distance < best_total_distance:
                    best_wp = wp
                    best_total_distance = total_distance
                    best_fuel_consumption = fuel_consumption_to_wp





        # If no feasible mission point is found, go for recharging at any available refuel stop
        if best_wp is None:
            #print("No feasible mission point with available refuel stop. Searching for any available refuel stop.")
            available_refuel_stops = []
            # Check which UGV stops are reachable based on fuel
            for ugv in ugv_points:
                dist_to_ugv = calculate_distance(uav_position, ugv)
                fuel_consumption_rate, _, _, _ = calculate_fuel_consumption(uav_speed, uav_weight)
                fuel_needed_to_reach_ugv = (dist_to_ugv / uav_speed) * fuel_consumption_rate
                if fuel_needed_to_reach_ugv <= fuel_level:
                    available_refuel_stops.append((ugv, dist_to_ugv))

            if available_refuel_stops:
                # Randomly select an available UGV stop from the list
                selected_ugv, dist_to_recharge = random.choice(available_refuel_stops)
                #print(f"Heading to random available UGV stop: {selected_ugv}")
            else:
                # Fallback to nearest UGV if no other UGV stop is available
                print("No other available UGV stop found, heading to the nearest one.")
                selected_ugv, dist_to_recharge = nearest_neighbor(uav_position, ugv_points)

            # Recalculate fuel consumption and head to the selected UGV stop
            fuel_consumption_rate, _, _, _ = calculate_fuel_consumption(uav_speed, uav_weight)
            time_to_recharge = dist_to_recharge / uav_speed
            fuel_level -= (dist_to_recharge / uav_speed) * fuel_consumption_rate

            if fuel_level < 0:
                print(f"Mission failed! UAV ran out of fuel while heading to UGV. Fuel level: {fuel_level:.2f}")
                mission_success = False
                return route, total_mission_time, fuel_level, mission_success
               

            # Refuel at the selected UGV stop
            refuel_time = ((150000 - fuel_level) / recharging_rate)
            ugv_arrival_time = last_rend_time + cu_dis1(tuple(last_rend_pos), tuple(selected_ugv), G) / ugv_speed
            uav_arrival_time = total_mission_time + time_to_recharge
            waiting_time = max(0, ugv_arrival_time - uav_arrival_time)

            total_mission_time = uav_arrival_time + waiting_time + refuel_time
            uav_position = selected_ugv
            route.append(selected_ugv)
            indi.append(True)


            
            index_route.append(find_coordinate_index(mission_points, nearest_ugv))
            fuel_level = 150000  # Reset fuel to full after recharging

            last_rend_pos = selected_ugv
            last_rend_time = total_mission_time
            last_action_recharging = True  # Mark that the last action was recharging
            continue


        # After selecting best mission point, recalculate using sampled (stochastic) wind velocity
        fuel_consumption_rate, airspeed, wind_speed, wind_direction = calculate_fuel_consumption(uav_speed, uav_weight)  # Now sample wind
        fuel_level -= best_fuel_consumption  # Use the fixed fuel consumption to calculate initial deduction

        if fuel_level < 0:
            print(f"Mission failed! UAV ran out of fuel on the way to the mission point. Fuel level: {fuel_level:.2f}")
            mission_success = False
            return route, total_mission_time, fuel_level, mission_success
            

        # Calculate time to reach the mission point and update total mission time
        #route.append(best_wp)
        indi.append(False)
        index_route.append(ugv_points.shape[0]+ find_coordinate_index(mission_points, best_wp))
        time_to_wp = best_total_distance / uav_speed
        total_mission_time += time_to_wp
        uav_position = best_wp
        remaining_points.remove(best_wp)
        last_action_recharging = False  # The last action was visiting a mission point

    # After visiting all mission points, check if the last action was recharging
    if not last_action_recharging:
        print("All mission points visited. Performing final recharge before mission ends.")
        nearest_ugv, dist_to_recharge = nearest_neighbor(uav_position, ugv_points)
        fuel_consumption_rate, _, _, _ = calculate_fuel_consumption(uav_speed, uav_weight)
        time_to_recharge = dist_to_recharge / uav_speed
        fuel_level -= (dist_to_recharge / uav_speed) * fuel_consumption_rate

        if fuel_level < 0:
            print(f"Mission failed! UAV ran out of fuel while heading to UGV for the final recharge. Fuel level: {fuel_level:.2f}")
            mission_success = False
            return route, total_mission_time, fuel_level, mission_success

        selected_ugv = nearest_ugv

        # Refuel at UGV before ending mission
        refuel_time = ((150000 - fuel_level) / recharging_rate)
        ugv_arrival_time = last_rend_time + cu_dis1(tuple(last_rend_pos), tuple(selected_ugv), G) / ugv_speed
        uav_arrival_time = total_mission_time + time_to_recharge
        waiting_time = max(0, ugv_arrival_time - uav_arrival_time)

        total_mission_time += time_to_recharge + refuel_time + waiting_time
        route.append(nearest_ugv)
        indi.append(True)
        index_route.append(find_coordinate_index(mission_points, nearest_ugv))



        



        print(f"Final recharge completed at {nearest_ugv}. Mission complete.")

    print("All mission points visited and final recharge (if needed) completed.")
    mission_success = True
    print('Index_route-------------->', index_route)
    print('Indication----->', indi)
    return route, total_mission_time, fuel_level, mission_success





# Main function to iterate over scenarios and apply the NN algorithm
def process_scenario(scenario):
    uav_locations = np.round(scenario['uav loc'].numpy(),2)
    ugv_locations = np.round(scenario['ugv loc'].numpy(),2)
    depot = scenario['depot'].item()
    uav_position = uav_locations[depot]
    mission_points = np.round(np.vstack((ugv_locations, uav_locations)),2)

  
    route, total_mission_time, final_fuel_level, mission_success= risk_aware_nn(uav_position, ugv_locations[depot], 0, mission_points, fuel_level, ugv_locations)
    return route, total_mission_time, final_fuel_level, mission_success









# UAV/UGV configuration
uav_speed = 12
ugv_speed = 4.572
fuel_level = 150000  # Start with full fuel (percentage)
fuel_threshold = fuel_level * 0.60  # Refuel when fuel drops below 60%
uav_weight = 2.3  # Weight in kg
recharging_rate= 311
a = 3
b=3


#----------------------------------------------------------------#

# Load the scenario dataset from a pickle file
with open('u15g5.pkl', 'rb') as f:
    scenario_dataset = pickle.load(f)

import csv

# Initialize lists to store the results
results = []
num_failures = 0
total_success_time = 0
num_success_cases = 0

max_scenarios = 1

# Iterate over each scenario and process it
for i, scenario in enumerate(scenario_dataset[:max_scenarios]):
    print(scenario)

    print(f"Processing scenario {i + 1}")
    route, total_mission_time, final_fuel_level, mission_success = process_scenario(scenario)
    
    
    
    # Check mission success and handle accordingly
    if mission_success:
        assert final_fuel_level > 0
        num_success_cases += 1
        total_success_time += total_mission_time
    else:
        assert final_fuel_level < 0
        num_failures += 1

    # Store results
    results.append({
        'Scenario': i + 1,
        'Mission Success': mission_success,
        'Mission Time (minutes)': total_mission_time / 60,  # Convert to minutes
        'Final Fuel Level': final_fuel_level
    })

    # Print scenario results
    print(f"Total mission time for scenario {i + 1}: {total_mission_time / 60:.2f} minutes")
    print(f"Final fuel level for scenario {i + 1}: {final_fuel_level:.2f}")
    print("============================================")

# Compute average mission time for successful cases
avg_success_time = total_success_time / num_success_cases if num_success_cases > 0 else 0


# Save results to a CSV file
with open('mission_results.csv', 'w', newline='') as csvfile:
    fieldnames = ['Scenario', 'Mission Success', 'Mission Time (minutes)', 'Final Fuel Level']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

    writer.writeheader()
    for result in results:
        writer.writerow(result)

# Print summary
print(f"Failure rate: {round((num_failures/max_scenarios),2)}")
print(f"Average mission time for successful cases: {avg_success_time / 60:.2f} minutes")



