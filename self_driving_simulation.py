import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
import matplotlib.transforms as transforms
import random

# For reproducibility
random.seed(42)
np.random.seed(42)

# Set premium styling
plt.style.use("dark_background")

# ==========================================
# ROAD PARAMETERS
# ==========================================
ROAD_WIDTH = 14.0
ROAD_AMP = 6.0
ROAD_FREQ = 35.0

def get_road_center(x):
    """Returns the y-coordinate of the road centerline at position x."""
    return ROAD_AMP * np.sin(x / ROAD_FREQ) + 5.0

def get_road_bounds(x):
    """Returns the left and right boundary y-coordinates at position x."""
    yc = get_road_center(x)
    return yc + ROAD_WIDTH / 2.0, yc - ROAD_WIDTH / 2.0

def get_road_yaw(x):
    """Returns the road heading angle (yaw) at position x."""
    dy_dx = (ROAD_AMP / ROAD_FREQ) * np.cos(x / ROAD_FREQ)
    return np.arctan(dy_dx)

# ==========================================
# QUINTIC POLYNOMIAL PATH PLANNER
# ==========================================
class QuinticPolynomial:
    """
    Computes coefficients for a 5th-degree polynomial s(t) = a0 + a1*t + ... + a5*t^5
    given boundary conditions (pos, vel, acc) at start (t=0) and end (t=T).
    """
    def __init__(self, start_pos, start_vel, start_acc, end_pos, end_vel, end_acc, T):
        self.a0 = start_pos
        self.a1 = start_vel
        self.a2 = start_acc / 2.0

        if T <= 0:
            self.a3 = self.a4 = self.a5 = 0.0
            return

        A = np.array([
            [T**3,    T**4,     T**5],
            [3*T**2,  4*T**3,   5*T**4],
            [6*T,    12*T**2,  20*T**3]
        ], dtype=float)

        b = np.array([
            end_pos - (self.a0 + self.a1 * T + self.a2 * T**2),
            end_vel - (self.a1 + 2.0 * self.a2 * T),
            end_acc - (2.0 * self.a2)
        ], dtype=float)

        try:
            self.a3, self.a4, self.a5 = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            self.a3 = self.a4 = self.a5 = 0.0

    def calc_pos(self, t):
        return (self.a0 + self.a1 * t + self.a2 * t**2 +
                self.a3 * t**3 + self.a4 * t**4 + self.a5 * t**5)

    def calc_vel(self, t):
        return (self.a1 + 2.0 * self.a2 * t + 3.0 * self.a3 * t**2 +
                4.0 * self.a4 * t**3 + 5.0 * self.a5 * t**4)

    def calc_acc(self, t):
        return (2.0 * self.a2 + 6.0 * self.a3 * t +
                12.0 * self.a4 * t**2 + 20.0 * self.a5 * t**3)

    def calc_jerk(self, t):
        return 6.0 * self.a3 + 24.0 * self.a4 * t + 60.0 * self.a5 * t**2

# ==========================================
# COLLISION AND SAFETY CHECKS
# ==========================================
def check_collision(rx, ry, obstacles):
    """
    Checks if a candidate path (rx, ry) collides with any obstacles
    or goes out of road boundaries.
    """
    car_margin = 1.2
    for px, py in zip(rx, ry):
        # Road edge check
        yl, yr = get_road_bounds(px)
        if py > (yl - 0.6) or py < (yr + 0.6):
            return True

        # Obstacle check
        for obs in obstacles:
            ox, oy, ow, oh = obs["x"], obs["y"], obs["w"], obs["h"]
            x_min = ox - ow/2 - car_margin
            x_max = ox + ow/2 + car_margin
            y_min = oy - oh/2 - car_margin
            y_max = oy + oh/2 + car_margin

            if x_min <= px <= x_max and y_min <= py <= y_max:
                return True
    return False

# ==========================================
# REAL-TIME AUTOPILOT RE-PLANNING
# ==========================================
def plan_local_trajectory(start_state, target_x_dist, obstacles):
    """
    Plans the best trajectory starting from start_state (x, y, yaw, speed, acc)
    over a lookahead distance, avoiding obstacles.
    """
    sx, sy, syaw, sv, sa = start_state
    
    # Decompose initial speed/acc into x/y components
    svx, svy = sv * np.cos(syaw), sv * np.sin(syaw)
    sax, say = sa * np.cos(syaw), sa * np.sin(syaw)

    target_x = sx + target_x_dist
    target_yc = get_road_center(target_x)
    target_yaw = get_road_yaw(target_x)

    best_path = None
    min_cost = float("inf")

    # Try different lateral offsets across lanes and time horizons
    lateral_offsets = np.linspace(-4.5, 4.5, 9)
    time_horizons = np.linspace(3.0, 7.0, 5)

    for lat in lateral_offsets:
        # End coordinates in global frame
        gx = target_x - lat * np.sin(target_yaw)
        gy = target_yc + lat * np.cos(target_yaw)

        # Target state components
        target_speed = 10.0 if abs(lat) < 2.0 else 7.0  # Slow down slightly during lane changes
        gvx = target_speed * np.cos(target_yaw)
        gvy = target_speed * np.sin(target_yaw)
        gax = 0.0
        gay = 0.0

        for T in time_horizons:
            xp = QuinticPolynomial(sx, svx, sax, gx, gvx, gax, T)
            yp = QuinticPolynomial(sy, svy, say, gy, gvy, gay, T)

            t_check = np.linspace(0, T, 30)
            rx = [xp.calc_pos(tt) for tt in t_check]
            ry = [yp.calc_pos(tt) for tt in t_check]

            if not check_collision(rx, ry, obstacles):
                # Jerk cost (comfort)
                jx = np.array([xp.calc_jerk(tt) for tt in t_check])
                jy = np.array([yp.calc_jerk(tt) for tt in t_check])
                jerk = np.sum(jx**2 + jy**2)

                # Cost function: duration + jerk + lateral deviation from center
                cost = T * 2.0 + jerk * 0.02 + abs(lat) * 3.0

                if cost < min_cost:
                    min_cost = cost
                    # Generate high resolution path
                    t_fine = np.linspace(0, T, 50)
                    fx = [xp.calc_pos(tt) for tt in t_fine]
                    fy = [yp.calc_pos(tt) for tt in t_fine]
                    fyaw = np.arctan2(np.gradient(fy), np.gradient(fx))
                    fvel = [np.hypot(xp.calc_vel(tt), yp.calc_vel(tt)) for tt in t_fine]
                    
                    best_path = {
                        "x": fx,
                        "y": fy,
                        "yaw": fyaw,
                        "vel": fvel,
                        "end_state": [gx, gy, target_yaw, target_speed, 0.0]
                    }

    return best_path

# ==========================================
# VEHICLE SIMULATION APP CLASS
# ==========================================
class SelfDrivingSimulator:
    def __init__(self):
        self.car_x = 10.0
        self.car_y = get_road_center(self.car_x)
        self.car_yaw = get_road_yaw(self.car_x)
        self.car_speed = 8.0
        self.car_acc = 0.0

        self.lookahead = 40.0
        self.trajectory = None
        self.traj_index = 0

        # Define moving obstacles
        self.obstacles = [
            {"x": 60.0, "y": get_road_center(60.0), "w": 4.0, "h": 2.2, "vx": -0.2, "color": "#f43f5e"},
            {"x": 110.0, "y": get_road_center(110.0) - 3.0, "w": 4.5, "h": 2.4, "vx": 0.1, "color": "#fbbf24"},
            {"x": 160.0, "y": get_road_center(160.0) + 3.0, "w": 4.0, "h": 2.2, "vx": -0.3, "color": "#38bdf8"}
        ]

        # UI Setup
        self.fig, self.ax = plt.subplots(figsize=(12, 6.5))
        self.fig.canvas.manager.set_window_title("Reactive Self-Driving Vehicle Simulation")

        # Static road rendering (extended limit)
        self.road_x = np.linspace(0, 1000, 5000)
        self.yc = get_road_center(self.road_x)
        self.yl, self.yr = get_road_bounds(self.road_x)

        # Plot road boundaries
        self.ax.fill_between(self.road_x, self.yl, self.yr, color="#27272a", alpha=0.9, label="Road")
        self.ax.plot(self.road_x, self.yc, "--", color="#e4e4e7", linewidth=1.5, alpha=0.7, label="Centerline")
        self.ax.plot(self.road_x, self.yl, "-", color="#a1a1aa", linewidth=2.5)
        self.ax.plot(self.road_x, self.yr, "-", color="#a1a1aa", linewidth=2.5)

        # Car rendering (Rectangle)
        self.car_w, self.car_h = 3.5, 1.8
        self.car_patch = Rectangle((0,0), self.car_w, self.car_h, color="#3b82f6", zorder=10, label="Autonomous Vehicle")
        self.ax.add_patch(self.car_patch)

        # Active path line
        self.path_line, = self.ax.plot([], [], color="#22c55e", linewidth=2, zorder=5, label="Planned Path")

        # Obstacle patches
        self.obs_patches = []
        for obs in self.obstacles:
            patch = Rectangle((obs["x"] - obs["w"]/2, obs["y"] - obs["h"]/2), 
                              obs["w"], obs["h"], color=obs["color"], zorder=8)
            self.ax.add_patch(patch)
            self.obs_patches.append(patch)

        # HUD Info Text overlays
        self.hud_text = self.ax.text(0.02, 0.93, "", transform=self.ax.transAxes, color="#f1f5f9",
                                     fontfamily="monospace", fontsize=10, weight="bold",
                                     bbox=dict(facecolor="#09090b", alpha=0.8, boxstyle="round,pad=0.5"))
        
        self.instruction_text = self.ax.text(0.02, 0.05, "LEFT CLICK: Spawn static obstacle | RIGHT CLICK: Clear all custom obstacles", 
                                              transform=self.ax.transAxes, color="#a1a1aa", fontfamily="sans-serif", fontsize=9)

        # Configure Axes
        self.ax.set_aspect("equal")
        self.ax.set_ylim(min(self.yr) - 5, max(self.yl) + 5)
        self.ax.grid(True, color="#3f3f46", linestyle=":", alpha=0.5)
        self.ax.legend(loc="upper right", facecolor="#18181b", edgecolor="#3f3f46")

        # Interactivity hooks
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)

        # Start animation
        self.ani = animation.FuncAnimation(self.fig, self.update, interval=40, blit=False, cache_frame_data=False)

    def on_click(self, event):
        if event.inaxes != self.ax:
            return

        if event.button == 1:  # Left Click: Spawn static obstacle
            ox = event.xdata
            oy = event.ydata
            new_obs = {"x": ox, "y": oy, "w": 4.0, "h": 2.5, "vx": 0.0, "color": "#f97316"}
            
            self.obstacles.append(new_obs)
            patch = Rectangle((new_obs["x"] - new_obs["w"]/2, new_obs["y"] - new_obs["h"]/2),
                              new_obs["w"], new_obs["h"], color=new_obs["color"], zorder=8)
            self.ax.add_patch(patch)
            self.obs_patches.append(patch)
        
        elif event.button == 3:  # Right Click: Reset custom obstacles
            # Filter down to base 3 moving obstacles
            while len(self.obstacles) > 3:
                self.obstacles.pop()
                p = self.obs_patches.pop()
                p.remove()

    def update(self, frame):
        # 1. Update moving obstacles
        for obs, patch in zip(self.obstacles, self.obs_patches):
            obs["x"] += obs["vx"]
            
            # Boundary reset for loop simulation
            if obs["x"] < self.car_x - 50:
                obs["x"] = self.car_x + 150
                obs["y"] = get_road_center(obs["x"]) + random.choice([-3.0, 0.0, 3.0])

            patch.set_xy((obs["x"] - obs["w"]/2, obs["y"] - obs["h"]/2))

        # 2. Plan path or follow current trajectory
        needs_replanning = (
            self.trajectory is None or 
            self.traj_index >= len(self.trajectory["x"]) - 10 or 
            check_collision(self.trajectory["x"][self.traj_index:], self.trajectory["y"][self.traj_index:], self.obstacles)
        )

        if needs_replanning:
            start_state = [self.car_x, self.car_y, self.car_yaw, self.car_speed, self.car_acc]
            new_traj = plan_local_trajectory(start_state, self.lookahead, self.obstacles)
            if new_traj:
                self.trajectory = new_traj
                self.traj_index = 0
            else:
                # Emergency deceleration if no safe path found
                self.car_speed = max(0.0, self.car_speed - 0.5)

        # 3. Apply state update from trajectory
        if self.trajectory and self.traj_index < len(self.trajectory["x"]):
            self.car_x = self.trajectory["x"][self.traj_index]
            self.car_y = self.trajectory["y"][self.traj_index]
            self.car_yaw = self.trajectory["yaw"][self.traj_index]
            self.car_speed = self.trajectory["vel"][self.traj_index]
            self.traj_index += 1
        else:
            # Fallback path tracing if index bounds exceeded
            self.car_x += self.car_speed * 0.04
            self.car_y += 0.1 * (get_road_center(self.car_x) - self.car_y)

        # Loop simulation coordinates back to start to prevent coordinate overflow
        if self.car_x > 800:
            offset = self.car_x - 10
            self.car_x -= offset
            if self.trajectory:
                self.trajectory["x"] = [x - offset for x in self.trajectory["x"]]
            for obs in self.obstacles:
                obs["x"] -= offset

        # 4. Position and rotate the car rectangle
        self.car_patch.set_xy((self.car_x - self.car_w / 2.0, self.car_y - self.car_h / 2.0))
        tr = transforms.Affine2D().rotate_around(self.car_x, self.car_y, self.car_yaw) + self.ax.transData
        self.car_patch.set_transform(tr)

        # 5. Draw active path line
        if self.trajectory:
            self.path_line.set_data(self.trajectory["x"][self.traj_index:], self.trajectory["y"][self.traj_index:])

        # 6. Center camera around car
        self.ax.set_xlim(self.car_x - 30, self.car_x + 70)

        # 7. Update HUD Display
        collision_warning = "COLLISION HAZARD - BRAKING" if self.car_speed < 1.0 else "SAFE"
        hud_info = (
            f"Autonomous Vehicle HUD\n"
            f"----------------------\n"
            f"Position: X={self.car_x:.2f}, Y={self.car_y:.2f}\n"
            f"Speed   : {self.car_speed * 3.6:.1f} km/h\n"
            f"Heading : {np.degrees(self.car_yaw):.1f}°\n"
            f"Obstacles: {len(self.obstacles)} Active\n"
            f"Autopilot: {collision_warning}"
        )
        self.hud_text.set_text(hud_info)

        return self.car_patch, self.path_line, self.hud_text

if __name__ == "__main__":
    sim = SelfDrivingSimulator()
    plt.show()
