import numpy as np
import torch
import heapq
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
        self.map_center_x = 0.0
        self.map_center_y = 0.0
        self.initialized = False
        self.debug_mode = True  # Enable debug output
        
        # Dynamically adjust PID controller parameters based on environment
        self.pid_params = {
            'p_gain_far': 10.0,     # Proportional gain when far from target
            'p_gain_near': 3.0,     # Proportional gain when near target
            'distance_threshold': 0.1,  # Distance threshold for switching gains
            'max_speed_far': 1.0,    # Maximum speed when far from target
            'max_speed_near': 0.3,   # Maximum speed when near target
            'damping': 0.8,          # Damping coefficient for velocity
            'waypoint_threshold': 0.05  # Distance to advance to next waypoint
        }

    def _initialize_from_env(self):
        """Initialize maze parameters from the environment."""
        # Extract the maze map from the environment
        if hasattr(self.env.env, 'maze') and hasattr(self.env.env.maze, 'maze_map'):
            raw_maze_map = self.env.env.maze.maze_map
            self.height, self.width = len(raw_maze_map), len(raw_maze_map[0])
            
            # Initialize maze array with the correct shape
            self.maze_array = np.zeros((self.height, self.width), dtype=int)
            
            # Convert string maze elements to integers for easier processing
            # In the gymnasium_robotics environment, maze map can contain strings
            for i in range(self.height):
                for j in range(self.width):
                    if raw_maze_map[i][j] == 1 or raw_maze_map[i][j] == '1':
                        self.maze_array[i, j] = 1  # Wall
                    else:
                        self.maze_array[i, j] = 0  # Free space
            
            # Calculate world boundaries from maze dimensions
            self.origin_x = -1.0  # Point maze typically has boundaries from -1 to 1
            self.origin_y = -1.0
            self.world_width = 2.0  # Total width of 2.0 (from -1 to 1)
            self.world_height = 2.0
            
            # Save maze size scaling for coordinate conversions
            if hasattr(self.env.env.maze, 'maze_size_scaling'):
                self.maze_size_scaling = self.env.env.maze.maze_size_scaling
            else:
                self.maze_size_scaling = 1.0
                
            # Save map center coordinates
            if hasattr(self.env.env.maze, 'x_map_center') and hasattr(self.env.env.maze, 'y_map_center'):
                self.map_center_x = self.env.env.maze.x_map_center
                self.map_center_y = self.env.env.maze.y_map_center
            else:
                self.map_center_x = 0.0
                self.map_center_y = 0.0
        else:
            # Default values if maze information is not available
            self.height = 5
            self.width = 5
            self.maze_array = np.zeros((self.height, self.width), dtype=int)
            self.origin_x = -1.0
            self.origin_y = -1.0
            self.world_width = 2.0
            self.world_height = 2.0
            self.maze_size_scaling = 1.0
            self.map_center_x = 0.0
            self.map_center_y = 0.0
            print("WARNING: Could not extract maze information from environment. Using default values.")
        
        # Debug info
        print(f"Maze dimensions: {self.height}x{self.width}")
        print(f"World boundaries: ({self.origin_x}, {self.origin_y}) to ({self.origin_x + self.world_width}, {self.origin_y + self.world_height})")
        print(f"Maze array:\n{self.maze_array}")
        
        self.initialized = True

    def world_to_grid(self, pos):
        """Convert world coordinates to grid indices using the env's conversion logic."""
        # Handle case where pos is a nested array
        if isinstance(pos, np.ndarray) and pos.shape == (1,):
            pos = pos.item()
            
        # Ensure pos is a flat array
        if hasattr(pos, 'shape') and len(pos.shape) > 1:
            pos = pos.flatten()
            
        # Extract x and y
        x, y = pos[0], pos[1]
        
        # Use the maze's conversion if available
        if hasattr(self.env.env, 'maze') and hasattr(self.env.env.maze, 'cell_xy_to_rowcol'):
            try:
                rowcol = self.env.env.maze.cell_xy_to_rowcol(np.array([x, y]))
                return rowcol
            except Exception as e:
                print(f"Error using maze's conversion function: {e}")
        
        # Fallback to manual conversion
        # Use the maze size scaling from the environment if available
        # This conversion logic is based on the Point Maze environment's implementation
        try:
            i = math.floor((self.map_center_y - y) / self.maze_size_scaling)
            j = math.floor((x + self.map_center_x) / self.maze_size_scaling)
            
            # Clamp to valid grid indices
            i = max(0, min(i, self.height - 1))
            j = max(0, min(j, self.width - 1))
            
            return np.array([i, j], dtype=int)
        except Exception as e:
            print(f"Error in manual world to grid conversion: {e}")
            
            # Last resort fallback - simple linear mapping
            col = int(((x - self.origin_x) / self.world_width) * self.width)
            row = int(((y - self.origin_y) / self.world_height) * self.height)
            
            # Invert row to match maze coordinate system (origin at top-left)
            row = self.height - row - 1
            
            # Clamp to valid grid indices
            row = max(0, min(row, self.height - 1))
            col = max(0, min(col, self.width - 1))
            
            return np.array([row, col], dtype=int)

    def grid_to_world(self, idx):
        """Convert grid indices to world coordinates."""
        # Use the maze's conversion function if available
        if hasattr(self.env.env, 'maze') and hasattr(self.env.env.maze, 'cell_rowcol_to_xy'):
            try:
                xy = self.env.env.maze.cell_rowcol_to_xy(idx)
                return xy
            except Exception as e:
                print(f"Error using maze's conversion function: {e}")
        
        # Fallback to manual conversion
        row, col = idx[0], idx[1]
        
        # Convert based on environment's parameters if available
        try:
            x = (col + 0.5) * self.maze_size_scaling - self.map_center_x
            y = self.map_center_y - (row + 0.5) * self.maze_size_scaling
            return np.array([x, y], dtype=np.float32)
        except Exception as e:
            print(f"Error in manual grid to world conversion: {e}")
            
            # Last resort fallback - simple linear mapping
            cell_width = self.world_width / self.width
            cell_height = self.world_height / self.height
            
            x = self.origin_x + (col + 0.5) * cell_width
            # Invert y to match maze coordinate system (origin at top-left)
            y = self.origin_y + (self.height - row - 0.5) * cell_height
            
            return np.array([x, y], dtype=np.float32)

    def find_nearest_free_cell(self, idx):
        """Find the nearest free cell from the given index."""
        visited = set()
        queue = [(0, tuple(idx))]
        
        while queue:
            dist, current = heapq.heappop(queue)
            row, col = current
            
            # Check if current cell is free
            if 0 <= row < self.height and 0 <= col < self.width and self.maze_array[row, col] == 0:
                return np.array([row, col], dtype=int)
            
            # Add neighbors to queue
            visited.add(current)
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                neighbor = (row + dr, col + dc)
                if neighbor not in visited and 0 <= neighbor[0] < self.height and 0 <= neighbor[1] < self.width:
                    new_dist = dist + 1
                    heapq.heappush(queue, (new_dist, neighbor))
        
        # If no free cell is found, return center of maze (emergency fallback)
        return np.array([self.height // 2, self.width // 2], dtype=int)

    def astar(self, start, goal):
        """A* pathfinding algorithm with improvements for maze navigation."""
        print(f"Planning path from {start} to {goal}")
        
        # For visualization - creating a debug map
        debug_map = np.copy(self.maze_array)
        debug_map[tuple(start)] = 2  # Mark start
        debug_map[tuple(goal)] = 3   # Mark goal
        
        start = tuple(start)
        goal = tuple(goal)
        open_set = [(0, 0, start)]  # (f_score, move_count, position)
        came_from = {}
        g_score = {start: 0}
        visited = set()
        move_count = 0  # To break ties in priority queue

        # Directional moves: straight moves first, then diagonals
        directions = [
            (-1, 0),  # up
            (0, 1),   # right
            (1, 0),   # down
            (0, -1),  # left
            (-1, -1), # up-left
            (-1, 1),  # up-right
            (1, -1),  # down-left
            (1, 1)    # down-right
        ]

        while open_set:
            _, _, current = heapq.heappop(open_set)
            
            if current == goal:
                # Reconstruct path
                path = [current]
                while current in came_from:
                    current = came_from[current]
                    path.append(current)
                
                # Simplify path by removing unnecessary waypoints
                simplified_path = self.simplify_path(list(reversed(path)))
                
                # Debug: show path on the map
                for pos in simplified_path:
                    if pos != start and pos != goal:
                        debug_map[pos] = 4  # Mark path
                
                print("Path planning successful")
                print(f"Raw path length: {len(path)}, Simplified: {len(simplified_path)}")
                print(f"Debug map:\n{debug_map}")
                
                return simplified_path

            if current in visited:
                continue
                
            visited.add(current)
            
            for i, (dx, dy) in enumerate(directions):
                neighbor = (current[0] + dx, current[1] + dy)
                
                # Check if neighbor is valid
                if (0 <= neighbor[0] < self.height and
                    0 <= neighbor[1] < self.width and
                    self.maze_array[neighbor] == 0):
                    
                    # Calculate movement cost (diagonal moves cost more)
                    move_cost = 1.4 if i >= 4 else 1.0  # Higher cost for diagonal moves
                    
                    tentative_g = g_score[current] + move_cost
                    if neighbor not in g_score or tentative_g < g_score[neighbor]:
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        
                        # Use a weighted A* heuristic to favor paths closer to goal
                        # Manhattan distance + Euclidean distance for better routes
                        h_manhattan = abs(goal[0] - neighbor[0]) + abs(goal[1] - neighbor[1])
                        h_euclidean = ((goal[0] - neighbor[0])**2 + (goal[1] - neighbor[1])**2)**0.5
                        h = (h_manhattan + h_euclidean) / 2.0
                        
                        # Weight the heuristic to make it more "greedy" toward the goal
                        f = tentative_g + 1.2 * h
                        
                        # Use move_count to break ties in favor of more recent additions
                        move_count += 1
                        heapq.heappush(open_set, (f, move_count, neighbor))

        # If no path found, return direct path and hope for the best
        print(f"No path found from {start} to {goal}. Returning direct path.")
        return [start, goal]
        
    def simplify_path(self, path):
        """Simplify a path by removing unnecessary waypoints."""
        if len(path) <= 2:
            return path
            
        simplified = [path[0]]  # Start with the first point
        
        # Line-of-sight path simplification
        i = 0
        while i < len(path) - 1:
            # Try to see how far we can go with a straight line
            j = i + 2
            while j < len(path):
                if self.is_clear_path(path[i], path[j]):
                    # We can go directly to this point
                    pass
                else:
                    # Can't go further, use the previous point
                    break
                j += 1
            
            # Add the furthest point we can go to in a straight line
            simplified.append(path[j-1])
            i = j - 1
            
        # Ensure the goal is included
        if simplified[-1] != path[-1]:
            simplified.append(path[-1])
            
        return simplified
        
    def is_clear_path(self, start, end):
        """Check if there's a clear path between two points."""
        start_row, start_col = start
        end_row, end_col = end
        
        # Use Bresenham's line algorithm to check all cells between start and end
        dx = abs(end_col - start_col)
        dy = -abs(end_row - start_row)
        sx = 1 if start_col < end_col else -1
        sy = 1 if start_row < end_row else -1
        err = dx + dy
        
        x, y = start_col, start_row
        
        while not (x == end_col and y == end_row):
            if not (0 <= y < self.height and 0 <= x < self.width):
                return False
                
            if self.maze_array[y, x] == 1:  # Wall
                return False
                
            e2 = 2 * err
            if e2 >= dy:
                if x == end_col:
                    break
                err += dy
                x += sx
            if e2 <= dx:
                if y == end_row:
                    break
                err += dx
                y += sy
                
        return True

    def reset(self, observations):
        """Reset agent state for a new episode."""
        if not self.initialized:
            self._initialize_from_env()

        # Handle different types of observation formats
        if isinstance(observations, dict):
            obs_np = observations.get('observation', None)
            goal_np = observations.get('desired_goal', None)
        else:
            # Assume observations is a tuple with (obs, goal)
            obs_np, goal_np = observations[0], observations[1]
        
        # Convert torch tensors to numpy if needed
        if isinstance(obs_np, torch.Tensor):
            obs_np = obs_np.cpu().numpy()
        if isinstance(goal_np, torch.Tensor):
            goal_np = goal_np.cpu().numpy()

        batch_size = obs_np.shape[0]
        self.paths = {}
        self.indices = {}

        for i in range(batch_size):
            # Extract position from observations - first two elements are position
            # Need to handle different shapes carefully
            if len(obs_np.shape) == 3:  # [batch, 1, dim]
                start_pos = obs_np[i, 0, 0:2]
                if len(goal_np.shape) == 3:
                    goal_pos = goal_np[i, 0, 0:2]
                else:
                    goal_pos = goal_np[i, 0:2]
            elif len(obs_np.shape) == 2:  # [batch, dim]
                start_pos = obs_np[i, 0:2]
                goal_pos = goal_np[i, 0:2]
            
            print(f"[env {i}] Raw start_pos shape: {start_pos.shape}, value: {start_pos}")
            print(f"[env {i}] Raw goal_pos shape: {goal_pos.shape}, value: {goal_pos}")
            
            start_idx = self.world_to_grid(start_pos)
            goal_idx = self.world_to_grid(goal_pos)

            print(f"[env {i}] start_pos={start_pos}, goal_pos={goal_pos}")
            print(f"[env {i}] start_idx={start_idx}, goal_idx={goal_idx}")
            
            # Check if start or goal is in a wall
            start_in_wall = False
            goal_in_wall = False
            
            try:
                if self.maze_array[tuple(start_idx)] != 0:
                    start_in_wall = True
            except (IndexError, TypeError) as e:
                print(f"[env {i}] Error checking if start is in wall: {e}")
                start_in_wall = True
                
            try:
                if self.maze_array[tuple(goal_idx)] != 0:
                    goal_in_wall = True
            except (IndexError, TypeError) as e:
                print(f"[env {i}] Error checking if goal is in wall: {e}")
                goal_in_wall = True
            
            if start_in_wall:
                print(f"[env {i}] Start in wall or invalid, finding nearest free cell")
                start_idx = self.find_nearest_free_cell(start_idx)
                start_pos = self.grid_to_world(start_idx)
                print(f"[env {i}] New start_idx={start_idx}, start_pos={start_pos}")
            
            if goal_in_wall:
                print(f"[env {i}] Goal in wall or invalid, finding nearest free cell")
                goal_idx = self.find_nearest_free_cell(goal_idx)
                goal_pos = self.grid_to_world(goal_idx)
                print(f"[env {i}] New goal_idx={goal_idx}, goal_pos={goal_pos}")
            
            try:
                # Plan path using A*
                path_indices = self.astar(start_idx, goal_idx)
                
                # Convert grid indices to world coordinates
                path_world = [self.grid_to_world(np.array(p)) for p in path_indices]
                
                # Store path and current index
                self.paths[i] = path_world
                self.indices[i] = 0
                
                print(f"[env {i}] Path planned with {len(path_world)} waypoints")
            except Exception as e:
                print(f"[env {i}] Planning failed: {e}")
                # Create a simple path with just the start position as fallback
                self.paths[i] = [start_pos]
                self.indices[i] = 0

    def act(self, observations, eval_mode=False):
        """Generate actions based on current observations."""
        # Handle different observation formats
        if isinstance(observations, dict):
            obs_np = observations.get('observation', None)
        else:
            # Assume first element is observation
            obs_np = observations[0]
            
        if isinstance(obs_np, torch.Tensor):
            obs_np = obs_np.cpu().numpy()
        
        # Extract position and velocity based on observation shape
        if len(obs_np.shape) == 3:  # [batch, 1, dim]
            pos = obs_np[..., 0, :2]  # First 2 dimensions are position
            vel = obs_np[..., 0, 2:4]  # Next 2 dimensions are velocity
        else:  # [batch, dim]
            pos = obs_np[..., :2]  # First 2 dimensions are position
            vel = obs_np[..., 2:4]  # Next 2 dimensions are velocity
        
        batch_size = pos.shape[0]
        actions = np.zeros((batch_size, 2), dtype=np.float32)

        for i in range(batch_size):
            if i not in self.paths or len(self.paths[i]) == 0:
                print(f"Missing path for env {i}. Setting zero action.")
                continue

            # Get current target waypoint
            target = self.paths[i][self.indices[i]]
            
            # If close to target, move to next waypoint
            if self.indices[i] < len(self.paths[i]) - 1:
                distance = np.linalg.norm(pos[i] - target)
                # Use smaller threshold for waypoint advancement
                if distance < 0.05:
                    self.indices[i] += 1
                    print(f"[env {i}] Advanced to waypoint {self.indices[i]}/{len(self.paths[i])-1}")
                    target = self.paths[i][self.indices[i]]
            
            # Calculate vector to target
            direction = target - pos[i]
            distance = np.linalg.norm(direction)
            
            if distance > 1e-6:
                direction = direction / distance
                
                # Calculate desired velocity with a higher gain for more responsive movement
                max_speed = 1.0  # Increased max speed
                
                # Dynamic velocity scaling based on distance
                # Closer to target = slower movement for precision
                if distance < 0.1:
                    k_p = 3.0  # Lower gain close to waypoint
                    max_speed = 0.3
                else:
                    k_p = 10.0  # Higher gain for faster movement
                
                # Apply velocity-based control
                desired_velocity = direction * min(distance * k_p, max_speed)
                current_velocity = vel[i]
                
                # Calculate acceleration with enhanced damping for smoother motion
                k_d = 0.8  # Damping coefficient
                acceleration = desired_velocity - k_d * current_velocity
                
                # Clip force to allowed range [-1, 1]
                actions[i] = np.clip(acceleration, -1.0, 1.0)
                
                # Debug info
                if i == 0 and np.random.random() < 0.02:  # Only print occasionally to avoid spam
                    print(f"[env {i}] pos={pos[i]}, target={target}, dist={distance:.3f}, " 
                         f"vel={current_velocity}, waypoint={self.indices[i]}/{len(self.paths[i])-1}")

        return {'actions': actions}