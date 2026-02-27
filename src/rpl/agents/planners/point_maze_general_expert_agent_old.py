import numpy as np
import torch
import heapq
import math
from rpl.agents.base_agent import BaseAgent

class PointMazeGeneralExpertAgent(BaseAgent):
    def __init__(self, env, agent_name, version, resolution=0.1):
        super().__init__(env=env, agent_name=agent_name, version=version)
        self.resolution = resolution
        self.maze_array = None
        self.width = None 
        self.height = None
        self.paths = {}
        self.indices = {}
        self.maze_size_scaling = 1.0 
        self.map_center_x_cell = 0.0 
        self.map_center_y_cell = 0.0 
        self.initialized = False
        self.debug_mode = True 

        self.pid_params = {
            'p_gain_far': 10.0,
            'p_gain_near': 9.0, 
            'distance_threshold': 0.1, 
            'max_speed_far': 0.5, 
            'max_speed_near': 0.1, 
            'damping': 0.98,      
            'waypoint_threshold': 0.025, 
            'pivot_dist_threshold': 0.01, 
            'pivot_speed_threshold': 0.01,
            'pivot_approach_dist': 0.15,  
            'settling_ticks': 5, 
        }
        self.agent_states = {} 
        self.settling_counters = {}

    def _initialize_from_env(self):
        env_instance_to_check = None
        if hasattr(self.env, 'env'): # Common wrapper pattern
            env_instance_to_check = self.env.env 
        else: # Could be the direct env
            env_instance_to_check = self.env

        maze_obj = None
        if hasattr(env_instance_to_check, 'maze'): # PointMazeEnv has a 'maze' attribute of type Maze
            maze_obj = env_instance_to_check.maze
        elif hasattr(env_instance_to_check, 'maze_map'): # Maybe it's the Maze object itself
            maze_obj = env_instance_to_check
        
        actual_maze_map = None
        if maze_obj and hasattr(maze_obj, 'maze_map'):
            actual_maze_map = maze_obj.maze_map
            self.height = len(actual_maze_map)
            self.width = len(actual_maze_map[0]) if self.height > 0 else 0
            self.maze_array = np.zeros((self.height, self.width), dtype=int)
            for i_row in range(self.height):
                for j_col in range(self.width):
                    cell_val = actual_maze_map[i_row][j_col]
                    # Handle bytes if map comes from certain sources
                    if isinstance(cell_val, bytes): cell_val = cell_val.decode('utf-8')
                    if isinstance(cell_val, str) and cell_val.isdigit(): cell_val = int(cell_val)
                    self.maze_array[i_row, j_col] = 1 if cell_val == 1 else 0
            
            # Get maze_size_scaling
            # PointMazeEnv uses DEFAULT_MAZE_SIZE_SCALING = 0.1 if not overridden in its own kwargs
            # The Maze object (maze_obj) itself does not store maze_size_scaling, PointMazeEnv does.
            if hasattr(env_instance_to_check, 'maze_size_scaling'):
                 self.maze_size_scaling = env_instance_to_check.maze_size_scaling
            else:
                self.maze_size_scaling = 0.1 # Hardcode to PointMazeEnv default if not found
                if self.debug_mode: print(f"    Warning: env.maze_size_scaling not found on PointMazeEnv instance, agent using hardcoded default {self.maze_size_scaling}")
                                
            # Get map center CELL coordinates from the Maze object
            if hasattr(maze_obj, 'x_map_center') and hasattr(maze_obj, 'y_map_center'):
                self.map_center_x_cell = maze_obj.x_map_center
                self.map_center_y_cell = maze_obj.y_map_center
            else: # Should be calculated by Maze object, this is a fallback
                self.map_center_x_cell = (self.width - 1.0) / 2.0
                self.map_center_y_cell = (self.height - 1.0) / 2.0
                if self.debug_mode: print(f"    Warning: x/y_map_center not found on Maze object, agent calculating defaults.")
        
        else: # Total fallback if maze structure isn't as expected
            if self.debug_mode: print("CRITICAL WARNING: Could not find maze_map or maze object as expected. Using hardcoded 5x5 defaults.")
            self.height, self.width = 5, 5 
            self.maze_array = np.array([ # Defaulting to user's provided map structure for safety
                [1,1,1,1,1],
                [1,0,0,0,1],
                [1,1,1,0,1],
                [1,0,0,0,1],
                [1,1,1,1,1]], dtype=int)
            self.maze_size_scaling = 0.1 # PointMazeEnv default
            self.map_center_x_cell = (self.width - 1.0) / 2.0 # 2.0 for 5x5
            self.map_center_y_cell = (self.height - 1.0) / 2.0 # 2.0 for 5x5
        
        if self.debug_mode:
            print(f"--- AGENT INITIALIZATION PARAMETERS ---")
            print(f"  Grid Dimensions (HxW):      {self.height} x {self.width}")
            print(f"  Maze Size Scaling (world/cell): {self.maze_size_scaling:.4f}")
            print(f"  Map Center X (cell coord):    {self.map_center_x_cell:.4f}")
            print(f"  Map Center Y (cell coord):    {self.map_center_y_cell:.4f}")
            print(f"------------------------------------")
        self.initialized = True
        
    def world_to_grid(self, pos_world):
        if hasattr(pos_world, 'shape') and len(pos_world.shape) > 1: pos_world = pos_world.flatten()
        x_w, y_w = pos_world[0], pos_world[1]

        # Try environment's own method first if available and seems to be the correct Maze instance
        env_maze_obj = getattr(getattr(self.env, 'env', self.env), 'maze', None)
        if env_maze_obj and hasattr(env_maze_obj, 'cell_xy_to_rowcol'):
            try: 
                # print(f"Debug: Using env's cell_xy_to_rowcol for {pos_world}")
                return env_maze_obj.cell_xy_to_rowcol(np.array([x_w, y_w]))
            except Exception as e:
                if self.debug_mode: print(f"    Warning: env.maze.cell_xy_to_rowcol failed: {e}. Using agent's manual conversion.")
        
        grid_c_float = (x_w / self.maze_size_scaling) + self.map_center_x_cell
        grid_r_float = self.map_center_y_cell - (y_w / self.maze_size_scaling)
        grid_c = int(round(grid_c_float - 0.5))
        grid_r = int(round(grid_r_float - 0.5))
        grid_r = max(0, min(grid_r, self.height - 1))
        grid_c = max(0, min(grid_c, self.width - 1))
        # if self.debug_mode: print(f"    world_to_grid: {pos_world} -> (f_r:{grid_r_float:.2f}, f_c:{grid_c_float:.2f}) -> ({grid_r},{grid_c})")
        return np.array([grid_r, grid_c], dtype=int)

    def grid_to_world(self, fractional_grid_idx):
        f_row, f_col = float(fractional_grid_idx[0]), float(fractional_grid_idx[1])
        
        env_maze_obj = getattr(getattr(self.env, 'env', self.env), 'maze', None)
        # Gymnasium-Robotics Maze class does not have a direct fractional_rowcol_to_xy.
        # It has cell_rowcol_to_xy which takes integer row, col and adds 0.5 internally.
        # If our fractional_grid_idx already has the 0.5 (e.g. is 3.5, 2.5), we can adapt.
        if env_maze_obj and hasattr(env_maze_obj, 'cell_rowcol_to_xy') and \
           abs(f_row - round(f_row)) == 0.5 and abs(f_col - round(f_col)) == 0.5: # Check if it's like int+0.5
            try:
                # print(f"Debug: Using env's cell_rowcol_to_xy for int({round(f_row-0.5)}, {round(f_col-0.5)})")
                return env_maze_obj.cell_rowcol_to_xy(int(round(f_row-0.5)), int(round(f_col-0.5)))
            except Exception as e:
                if self.debug_mode: print(f"    Warning: env.maze.cell_rowcol_to_xy (adapted) failed: {e}. Using agent's manual conversion.")

        world_x = (f_col - self.map_center_x_cell) * self.maze_size_scaling
        world_y = (self.map_center_y_cell - f_row) * self.maze_size_scaling 
        # if self.debug_mode: print(f"    grid_to_world: ({f_row:.2f},{f_col:.2f}) -> {np.array([world_x, world_y])}")
        return np.array([world_x, world_y], dtype=np.float32)

    def find_nearest_free_cell(self, idx_tuple_arg):
        idx_tuple = tuple(idx_tuple_arg)
        q = [(0, idx_tuple)] 
        visited = {idx_tuple}
        while q:
            dist, (r, c) = heapq.heappop(q)
            # Check bounds before accessing maze_array
            if not (0 <= r < self.height and 0 <= c < self.width):
                continue
            if self.maze_array[r, c] == 0:
                return np.array([r, c], dtype=int)
            
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if (nr, nc) not in visited and \
                   0 <= nr < self.height and 0 <= nc < self.width: 
                    visited.add((nr, nc))
                    heapq.heappush(q, (dist + 1, (nr, nc)))
        if self.debug_mode: print(f"    Fallback: find_nearest_free_cell for {idx_tuple_arg} failed, returning maze center cell.")
        return np.array([self.height // 2, self.width // 2], dtype=int)


    def astar(self, start_idx_tuple, goal_idx_tuple):
        # ... (No changes needed, uses integer grid cells) ...
        if self.debug_mode: print(f"  A* Planning from {start_idx_tuple} to {goal_idx_tuple}")
        open_set = [(0, 0, start_idx_tuple)] 
        came_from, g_score = {}, {start_idx_tuple: 0}
        move_count = 0
        directions = [(-1,0),(0,1),(1,0),(0,-1),(-1,-1),(-1,1),(1,-1),(1,1)]
        while open_set:
            f_val, mc_ignore, current_cell = heapq.heappop(open_set)
            if current_cell == goal_idx_tuple:
                path = [current_cell]; prev_node = current_cell
                while prev_node in came_from: prev_node = came_from[prev_node]; path.append(prev_node)
                return list(reversed(path))
            for i_d, (dr, dc) in enumerate(directions):
                neighbor = (current_cell[0] + dr, current_cell[1] + dc)
                if not (0 <= neighbor[0] < self.height and 0 <= neighbor[1] < self.width and \
                        self.maze_array[neighbor[0], neighbor[1]] == 0): continue
                cost = 1.41421356237 if i_d >= 4 else 1.0
                new_g = g_score[current_cell] + cost
                if neighbor not in g_score or new_g < g_score[neighbor]:
                    came_from[neighbor] = current_cell; g_score[neighbor] = new_g
                    h = math.sqrt((goal_idx_tuple[0]-neighbor[0])**2 + (goal_idx_tuple[1]-neighbor[1])**2)
                    f_new = new_g + 1.1 * h; move_count +=1
                    heapq.heappush(open_set, (f_new, move_count, neighbor))
        if self.debug_mode: print(f"    No A* path found from {start_idx_tuple} to {goal_idx_tuple}.")
        return [start_idx_tuple, goal_idx_tuple]

    def _calculate_cell_centerline_wp(self, r_idx, c_idx, 
                                   prev_cell_for_orientation=None, 
                                   next_cell_for_orientation=None):
        # ... (No changes from the last version, this calculates fractional grid coords) ...
        base_r, base_c = float(r_idx) + 0.5, float(c_idx) + 0.5
        if prev_cell_for_orientation is None or next_cell_for_orientation is None:
            return base_r, base_c 
        is_prev_same = (r_idx == prev_cell_for_orientation[0] and c_idx == prev_cell_for_orientation[1])
        is_next_same = (r_idx == next_cell_for_orientation[0] and c_idx == next_cell_for_orientation[1])
        P_prev_r, P_prev_c = prev_cell_for_orientation
        P_next_r, P_next_c = next_cell_for_orientation
        dir1_r, dir1_c = r_idx - P_prev_r, c_idx - P_prev_c
        dir2_r, dir2_c = P_next_r - r_idx, P_next_c - c_idx
        effective_dir_r, effective_dir_c = dir1_r, dir1_c
        is_segment_definable = (effective_dir_r != 0 or effective_dir_c != 0)

        if is_prev_same and not is_next_same: 
            effective_dir_r, effective_dir_c = dir2_r, dir2_c
            is_segment_definable = (effective_dir_r != 0 or effective_dir_c != 0)
        elif is_next_same and not is_prev_same: 
            is_segment_definable = (effective_dir_r != 0 or effective_dir_c != 0)
        elif dir1_r == dir2_r and dir1_c == dir2_c: 
             is_segment_definable = (effective_dir_r != 0 or effective_dir_c != 0)
        else: return base_r, base_c
        if not is_segment_definable: return base_r, base_c

        if effective_dir_r == 0: 
            eff_r_top, eff_r_bot = r_idx, r_idx
            for dr_s in range(1, self.height + 1): 
                if r_idx - dr_s < 0 or self.maze_array[r_idx - dr_s, c_idx] == 1: break
                eff_r_top = r_idx - dr_s
            for dr_s in range(1, self.height + 1): 
                if r_idx + dr_s >= self.height or self.maze_array[r_idx + dr_s, c_idx] == 1: break
                eff_r_bot = r_idx + dr_s
            return (eff_r_top + eff_r_bot) / 2.0 + 0.5, base_c
        elif effective_dir_c == 0: 
            eff_c_left, eff_c_right = c_idx, c_idx
            for dc_s in range(1, self.width + 1):
                if c_idx - dc_s < 0 or self.maze_array[r_idx, c_idx - dc_s] == 1: break
                eff_c_left = c_idx - dc_s
            for dc_s in range(1, self.width + 1):
                if c_idx + dc_s >= self.width or self.maze_array[r_idx, c_idx + dc_s] == 1: break
                eff_c_right = c_idx + dc_s
            return base_r, (eff_c_left + eff_c_right) / 2.0 + 0.5
        else: return base_r, base_c

    def _generate_refined_path_from_astar(self, astar_path_cells):
        # ... (Pivot is geometric center of P_curr - this logic from prev response is correct) ...
        if not astar_path_cells: return []
        num_astar_nodes = len(astar_path_cells)
        if num_astar_nodes == 1:
            r, c = astar_path_cells[0]
            return [self._calculate_cell_centerline_wp(r, c, (r,c), (r,c))]
        refined_wps = []
        min_dist_sq_filter = (0.001)**2 

        wp_r0, wp_c0 = self._calculate_cell_centerline_wp(
            astar_path_cells[0][0], astar_path_cells[0][1],
            astar_path_cells[0], astar_path_cells[1]
        )
        refined_wps.append((wp_r0, wp_c0))

        for i in range(1, num_astar_nodes - 1): 
            P_prev_prev = astar_path_cells[i-2] if i > 1 else astar_path_cells[i-1]
            P_prev = astar_path_cells[i-1]
            P_curr = astar_path_cells[i] 
            P_next = astar_path_cells[i+1]
            P_next_next = astar_path_cells[i+2] if i + 2 < num_astar_nodes else P_next
            
            wp_P_prev_r, wp_P_prev_c = self._calculate_cell_centerline_wp(
                P_prev[0], P_prev[1], P_prev_prev, P_curr
            )
            if refined_wps and ((wp_P_prev_r - refined_wps[-1][0])**2 + (wp_P_prev_c - refined_wps[-1][1])**2 < min_dist_sq_filter * 0.25):
                refined_wps[-1] = (wp_P_prev_r, wp_P_prev_c) 
            elif not refined_wps or ((wp_P_prev_r - refined_wps[-1][0])**2 + (wp_P_prev_c - refined_wps[-1][1])**2 > min_dist_sq_filter) :
                 refined_wps.append((wp_P_prev_r, wp_P_prev_c))
            
            W_approach_actual = refined_wps[-1]

            dir_in_r, dir_in_c = P_curr[0] - P_prev[0], P_curr[1] - P_prev[1]
            dir_out_r, dir_out_c = P_next[0] - P_curr[0], P_next[1] - P_curr[1]
            is_turn = (dir_in_r != dir_out_r) or (dir_in_c != dir_out_c)

            if not is_turn:
                wp_r, wp_c = self._calculate_cell_centerline_wp(P_curr[0], P_curr[1], P_prev, P_next)
                if ((wp_r - W_approach_actual[0])**2 + (wp_c - W_approach_actual[1])**2 > min_dist_sq_filter):
                    refined_wps.append((wp_r, wp_c))
            else: 
                pivot_r, pivot_c = float(P_curr[0]) + 0.5, float(P_curr[1]) + 0.5
                if self.debug_mode:
                    print(f"    Turn@P_curr={P_curr}: W_approach=({W_approach_actual[0]:.2f},{W_approach_actual[1]:.2f}), Pivot(P_curr center)=({pivot_r:.2f},{pivot_c:.2f})")
                if ((pivot_r - W_approach_actual[0])**2 + (pivot_c - W_approach_actual[1])**2 > min_dist_sq_filter):
                    refined_wps.append((pivot_r, pivot_c))
                
                wp_departure_r, wp_departure_c = self._calculate_cell_centerline_wp(
                    P_next[0], P_next[1], P_curr, P_next_next
                )
                if ((wp_departure_r - refined_wps[-1][0])**2 + (wp_departure_c - refined_wps[-1][1])**2 > min_dist_sq_filter):
                    refined_wps.append((wp_departure_r, wp_departure_c))
        
        if num_astar_nodes > 0 :
            P_L = astar_path_cells[num_astar_nodes-1]
            P_PL = astar_path_cells[num_astar_nodes-2] if num_astar_nodes > 1 else P_L 
            wp_r_L, wp_c_L = self._calculate_cell_centerline_wp( P_L[0], P_L[1], P_PL, P_L )
            if not refined_wps or \
                ((wp_r_L - refined_wps[-1][0])**2 + (wp_c_L - refined_wps[-1][1])**2 > min_dist_sq_filter):
                 refined_wps.append((wp_r_L, wp_c_L))
            elif refined_wps : refined_wps[-1] = (wp_r_L, wp_c_L)
        
        if len(refined_wps) > 1:
            final_wps = [refined_wps[0]]
            for k_wp in range(1, len(refined_wps)):
                dist_sq = (refined_wps[k_wp][0] - final_wps[-1][0])**2 + (refined_wps[k_wp][1] - final_wps[-1][1])**2
                if dist_sq > (0.05)**2: 
                    final_wps.append(refined_wps[k_wp])
            refined_wps = final_wps
            
        if not refined_wps and astar_path_cells:
             if self.debug_mode: print("    Fallback: Path refinement empty, using A* cell centers.")
             refined_wps = [(float(r)+0.5, float(c)+0.5) for r,c in astar_path_cells]
        
        if self.debug_mode and refined_wps:
            print(f"  Path Refined: {len(refined_wps)} waypoints.")
        return refined_wps


    def reset(self, observations):
        # ... (Identical, ensures agent_states and settling_counters are reset) ...
        if not self.initialized: self._initialize_from_env()
        obs_np = observations.get('observation', observations[0])
        goal_np_obs = observations.get('desired_goal', None)
        if isinstance(observations, (list, tuple)) and len(observations) > 1 and goal_np_obs is None:
            goal_np_obs = observations[1]
        if isinstance(obs_np, torch.Tensor): obs_np = obs_np.cpu().numpy()
        if goal_np_obs is not None and isinstance(goal_np_obs, torch.Tensor): goal_np_obs = goal_np_obs.cpu().numpy()

        batch_size = obs_np.shape[0]
        self.paths, self.indices = {}, {}
        self.agent_states = {} 
        self.settling_counters = {}

        for i in range(batch_size):
            self.agent_states[i] = "moving_to_waypoint" 
            self.settling_counters[i] = 0

            start_pos = obs_np[i, ..., 0:2].reshape(-1,2)[0]
            current_goal_val = goal_np_obs
            if goal_np_obs is not None and goal_np_obs.ndim > 1 and goal_np_obs.shape[0] == batch_size:
                current_goal_val = goal_np_obs[i]
            goal_pos = current_goal_val[..., 0:2].reshape(-1,2)[0] if current_goal_val is not None else start_pos
            
            if self.debug_mode: print(f"[Env {i}] Raw Start {start_pos}, Raw Goal {goal_pos}")
            start_idx = self.world_to_grid(start_pos)
            goal_idx = self.world_to_grid(goal_pos)
            
            try: # Check start_idx validity
                if not (0 <= start_idx[0] < self.height and 0 <= start_idx[1] < self.width) or \
                   self.maze_array[start_idx[0], start_idx[1]] != 0 :
                    if self.debug_mode: print(f"    Start {start_idx} invalid/wall. Finding nearest.")
                    start_idx = self.find_nearest_free_cell(start_idx)
            except IndexError: start_idx = self.find_nearest_free_cell(start_idx)
            try: # Check goal_idx validity
                if not (0 <= goal_idx[0] < self.height and 0 <= goal_idx[1] < self.width) or \
                    self.maze_array[goal_idx[0], goal_idx[1]] != 0:
                    if self.debug_mode: print(f"    Goal {goal_idx} invalid/wall. Finding nearest.")
                    goal_idx = self.find_nearest_free_cell(goal_idx)
            except IndexError: goal_idx = self.find_nearest_free_cell(goal_idx)
            
            if self.debug_mode: print(f"    Grid Start {start_idx}, Grid Goal {goal_idx}")

            try:
                astar_path_cells = self.astar(tuple(start_idx), tuple(goal_idx))
                if not astar_path_cells : raise ValueError("A* returned no path")
                
                refined_frac_grid_wps = self._generate_refined_path_from_astar(astar_path_cells)
                if not refined_frac_grid_wps: 
                    if self.debug_mode: print(f"    Critical fallback: Refined path empty for {start_idx}->{goal_idx}.")
                    refined_frac_grid_wps = [(float(r)+0.5, float(c)+0.5) for r,c in astar_path_cells] if astar_path_cells \
                                           else [(start_idx[0]+0.5, start_idx[1]+0.5)]

                path_world = [self.grid_to_world(np.array(p_frac)) for p_frac in refined_frac_grid_wps]
                
                self.paths[i] = path_world
                self.indices[i] = 0
                if self.debug_mode and path_world:
                    print(f"  Reset Env {i}: Path with {len(path_world)} WPs. First: {path_world[0]}, Last: {path_world[-1]}")
                elif self.debug_mode:
                     print(f"  Reset Env {i}: Path has {len(path_world)} WPs (maybe empty).")
            except Exception as e:
                if self.debug_mode: print(f"  Planning failed for Env {i}: {type(e).__name__} {e}. Fallback.")
                start_cell_center_frac = (float(start_idx[0])+0.5, float(start_idx[1])+0.5)
                goal_cell_center_frac = (float(goal_idx[0])+0.5, float(goal_idx[1])+0.5)
                self.paths[i] = [self.grid_to_world(np.array(start_cell_center_frac)), 
                                 self.grid_to_world(np.array(goal_cell_center_frac))]
                self.indices[i] = 0

    def act(self, observations, eval_mode=False):
        # ... (State machine logic from previous response, with extremely strict thresholds) ...
        obs_np = observations.get('observation', observations[0])
        if isinstance(obs_np, torch.Tensor): obs_np = obs_np.cpu().numpy()
        
        current_pos_all = obs_np[..., 0, :2] if len(obs_np.shape) == 3 else obs_np[..., :2]
        current_vel_all = obs_np[..., 0, 2:4] if len(obs_np.shape) == 3 else obs_np[..., 2:4]
        
        batch_size = current_pos_all.shape[0]
        actions = np.zeros((batch_size, 2), dtype=np.float32)

        for i in range(batch_size):
            pos = current_pos_all[i]
            vel = current_vel_all[i]
            agent_state = self.agent_states.get(i, "moving_to_waypoint")

            if i not in self.paths or not self.paths[i] or self.indices[i] >= len(self.paths[i]):
                actions[i] = -self.pid_params['damping'] * vel 
                self.agent_states[i] = "path_complete"
                continue

            target_waypoint_idx = self.indices[i]
            target_wp = self.paths[i][target_waypoint_idx]
            
            vector_to_target = target_wp - pos
            dist_to_target = np.linalg.norm(vector_to_target)
            speed = np.linalg.norm(vel)
            
            is_final_waypoint = (target_waypoint_idx == len(self.paths[i]) - 1)
            
            current_target_is_a_pivot = False 
            if not is_final_waypoint and target_waypoint_idx > 0:
                if target_waypoint_idx + 1 < len(self.paths[i]): 
                    prev_wp = self.paths[i][target_waypoint_idx - 1]
                    next_wp_after_target = self.paths[i][target_waypoint_idx + 1]
                    vec_approach = target_wp - prev_wp
                    vec_departure = next_wp_after_target - target_wp
                    norm_approach = np.linalg.norm(vec_approach); norm_departure = np.linalg.norm(vec_departure)
                    if norm_approach > 1e-5 and norm_departure > 1e-5:
                        cos_angle = np.dot(vec_approach, vec_departure) / (norm_approach * norm_departure)
                        if cos_angle < 0.75: current_target_is_a_pivot = True
            
            next_agent_state = agent_state 
            desired_vel = np.zeros(2)    

            if agent_state == "at_pivot_settling":
                desired_vel = np.zeros(2) 
                self.settling_counters[i] = self.settling_counters.get(i, 0) + 1
                
                if self.settling_counters[i] >= self.pid_params['settling_ticks']:
                    if dist_to_target < self.pid_params['pivot_dist_threshold'] * 2.5 and \
                       speed < self.pid_params['pivot_speed_threshold'] * 2.5 : # Slightly looser for exit
                        if not is_final_waypoint:
                            self.indices[i] += 1
                            next_agent_state = "moving_to_waypoint"
                            if self.debug_mode: print(f"    [Env {i}] Settled at WP {target_waypoint_idx}. Advanced to {self.indices[i]}. State -> moving.")
                        else: 
                            next_agent_state = "path_complete"
                    else: 
                        next_agent_state = "moving_to_waypoint" 
                        if self.debug_mode: print(f"    [Env {i}] Did not maintain stop during settle at WP {target_waypoint_idx}. Retrying. Dist {dist_to_target:.4f}, Speed {speed:.4f}")
            
            else: # agent_state is "moving_to_waypoint" 
                if current_target_is_a_pivot:
                    k_p = self.pid_params['p_gain_near']
                    max_s = self.pid_params['max_speed_near'] 
                    if dist_to_target < self.pid_params['pivot_approach_dist']:
                        speed_factor = max(0.001, dist_to_target / self.pid_params['pivot_approach_dist'])
                        max_s = self.pid_params['max_speed_near'] * speed_factor
                        max_s = max(max_s, 0.001) 
                    
                    if dist_to_target < self.pid_params['pivot_dist_threshold'] * 2.5:
                         max_s = min(max_s, self.pid_params['pivot_speed_threshold'] * 0.75) 

                    desired_vel_mag = min(dist_to_target * k_p, max_s)
                    desired_vel = (vector_to_target / dist_to_target if dist_to_target > 1e-5 else np.zeros(2)) * desired_vel_mag
                    
                    if dist_to_target < self.pid_params['pivot_dist_threshold'] * 1.1: 
                        desired_vel = np.zeros(2)

                    if dist_to_target < self.pid_params['pivot_dist_threshold'] and speed < self.pid_params['pivot_speed_threshold']:
                        next_agent_state = "at_pivot_settling"
                        self.settling_counters[i] = 0
                        desired_vel = np.zeros(2) 
                        if self.debug_mode: print(f"    [Env {i}] Reached Pivot WP {target_waypoint_idx}. State -> at_pivot_settling. Dist {dist_to_target:.4f}, Speed {speed:.4f}")
                
                else: 
                    next_agent_state = "moving_to_waypoint"
                    k_p = self.pid_params['p_gain_far']
                    max_s = self.pid_params['max_speed_far']
                    if dist_to_target < self.pid_params['distance_threshold']:
                        k_p = self.pid_params['p_gain_near']
                        max_s = self.pid_params['max_speed_near']
                    
                    desired_vel_mag = min(dist_to_target * k_p, max_s)
                    desired_vel = (vector_to_target / dist_to_target if dist_to_target > 1e-5 else np.zeros(2)) * desired_vel_mag

                    if is_final_waypoint and dist_to_target < self.pid_params['waypoint_threshold'] * 0.5:
                        desired_vel = np.zeros(2) 
                    
                    if dist_to_target < self.pid_params['waypoint_threshold']:
                        if not is_final_waypoint:
                            self.indices[i] += 1
                            if self.debug_mode: print(f"    [Env {i}] Straight WP {target_waypoint_idx} achieved. Advanced to {self.indices[i]}.")
                        elif speed < self.pid_params['pivot_speed_threshold']: 
                             next_agent_state = "path_complete"
            
            self.agent_states[i] = next_agent_state

            if self.agent_states.get(i) == "path_complete":
                 actions[i] = -self.pid_params['damping'] * vel 
                 if speed < 0.005 and dist_to_target < self.pid_params['waypoint_threshold'] * 0.05 : actions[i] = np.zeros(2)
            elif dist_to_target > 1e-6 or speed > 0.005: 
                acceleration = desired_vel - self.pid_params['damping'] * vel
                actions[i] = np.clip(acceleration, -1.0, 1.0)
            else: 
                actions[i] = -self.pid_params['damping'] * vel 
            
            if self.debug_mode and i == 0 and np.random.rand() < 0.25: 
                state_str = self.agent_states.get(i, "unknown")
                settle_count = self.settling_counters.get(i,0) if state_str == "at_pivot_settling" else -1
                target_wp_print = self.paths[i][self.indices[i]] if self.indices[i] < len(self.paths[i]) else "None" # Handle index out of bounds for print
                dist_print = np.linalg.norm(target_wp_print - pos) if isinstance(target_wp_print, np.ndarray) else -1.0

                print(f"  [Env {i}] Act: St({state_str}|{settle_count}) Pos({pos[0]:.3f},{pos[1]:.3f}) Vel {speed:.4f} TrgIdx {self.indices[i]} (TrgPivot?{current_target_is_a_pivot}) TrgWP({target_wp_print[0]:.3f},{target_wp_print[1]:.3f} if isinstance(target_wp_print,np.ndarray) else target_wp_print) D {dist_print:.4f} DesVelM {np.linalg.norm(desired_vel):.4f} Act {actions[i]}")
        
        return {'actions': actions}