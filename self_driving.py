import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
import matplotlib.transforms as transforms
import random

# Optional: reproducible randomness for debugging (remove/comment out to re-randomize)
random.seed(1)
np.random.seed(1)

# Apply a professional plot style
plt.style.use("seaborn-v0_8-darkgrid")

# --- QUINTIC POLYNOMIAL HELPER ---
class QuinticPolynomial:
    """
    Computes coefficients for a quintic (5th-degree) polynomial s(t) = a0 + a1 t + ... + a5 t^5
    given boundary conditions (pos, vel, acc) at t=0 and t=T.
    """
    def __init__(self, start_pos, start_vel, start_acc, end_pos, end_vel, end_acc, T):
        # Initial coefficients from initial conditions
        self.a0 = start_pos
        self.a1 = start_vel
        self.a2 = start_acc / 2.0

        # Build the linear system to solve for a3, a4, a5
        # [ T^3   T^4    T^5  ] [a3]   = [ s(T) - (a0 + a1 T + a2 T^2) ]
        # [3T^2  4T^3   5T^4  ] [a4]     [ v(T) - (a1 + 2 a2 T)       ]
        # [6T   12T^2  20T^3  ] [a5]     [ a(T) - (2 a2)              ]
        if T <= 0:
            # avoid singular matrix: set higher-order coefficients zero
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
            # Rare: fallback to zeros if matrix singular
            self.a3 = self.a4 = self.a5 = 0.0
            print("Warning: singular system in QuinticPolynomial; setting higher-order terms to zero.")

    def calc_pos(self, t):
        return (self.a0 +
                self.a1 * t +
                self.a2 * t**2 +
                self.a3 * t**3 +
                self.a4 * t**4 +
                self.a5 * t**5)

    def calc_vel(self, t):
        return (self.a1 +
                2.0 * self.a2 * t +
                3.0 * self.a3 * t**2 +
                4.0 * self.a4 * t**3 +
                5.0 * self.a5 * t**4)

    def calc_acc(self, t):
        return (2.0 * self.a2 +
                6.0 * self.a3 * t +
                12.0 * self.a4 * t**2 +
                20.0 * self.a5 * t**3)

    def calc_jerk(self, t):
        return 6.0 * self.a3 + 24.0 * self.a4 * t + 60.0 * self.a5 * t**2


# --- RANDOMIZED ROAD DEFINITION ---
ROAD_AMP = random.uniform(4.0, 8.0)
ROAD_FREQ = random.uniform(25.0, 40.0)
ROAD_WIDTH = 14.0


def get_road_boundaries(x_vals):
    """
    Given x (scalar or array), return arrays (y_center, y_left, y_right).
    centerline is a sine wave; left/right are offset by ROAD_WIDTH/2.
    """
    y_center = ROAD_AMP * np.sin(x_vals / ROAD_FREQ) + 5.0
    y_left = y_center + ROAD_WIDTH / 2.0
    y_right = y_center - ROAD_WIDTH / 2.0
    return y_center, y_left, y_right


def get_road_yaw(x):
    """
    Road yaw computed from dy/dx = (ROAD_AMP / ROAD_FREQ) * cos(x / ROAD_FREQ)
    yaw = atan(dy/dx)
    """
    dy_dx = (ROAD_AMP / ROAD_FREQ) * np.cos(x / ROAD_FREQ)
    return np.arctan(dy_dx)


# --- COLLISION CHECKING & COST ---
def check_collision_details(rx, ry, obstacle, road_func):
    """
    Check path points (rx, ry) against rectangular obstacle (ox, oy, w, h)
    and road boundaries returned by road_func.
    Returns (collision_flag, min_distance_to_obstacle)
    """
    ox, oy, width, height = obstacle
    min_dist = float("inf")
    collision = False

    # safety margin for vehicle footprint
    margin = 1.3
    x_min = ox - width / 2.0 - margin
    x_max = ox + width / 2.0 + margin
    y_min = oy - height / 2.0 - margin
    y_max = oy + height / 2.0 + margin

    for px, py in zip(rx, ry):
        dist = np.hypot(px - ox, py - oy)
        if dist < min_dist:
            min_dist = dist

        # axis-aligned rectangle check (with margin)
        if x_min <= px <= x_max and y_min <= py <= y_max:
            collision = True
            # early exit would be possible, but continue to compute min_dist

        # road edge check: drive off road?
        _, y_left, y_right = road_func(np.array([px]))
        # use small buffer from edge (0.5m) to consider being off-road
        if py > (y_left[0] - 0.5) or py < (y_right[0] + 0.5):
            collision = True

    return collision, min_dist


def plan_single_segment(start, end_nominal, obstacle, road_func):
    """
    Generate candidate lateral offsets and maneuver durations,
    build x/y quintic trajectories and pick the best safe one.
    """
    sx, sy, syaw, sv, sa = start
    gx_nom, gy_nom, gyaw_nom, gv, ga = end_nominal

    # decompose scalar speed/acc into x/y components (based on heading)
    svx, svy = sv * np.cos(syaw), sv * np.sin(syaw)
    sax, say = sa * np.cos(syaw), sa * np.sin(syaw)

    best_safe_path = None
    min_safe_cost = float("inf")

    lateral_offsets = np.linspace(-5.0, 5.0, 15)
    t_range = np.arange(4.0, 10.0, 1.0)

    for lat_offset in lateral_offsets:
        # transform lateral offset into global x/y target
        gy = gy_nom + lat_offset * np.cos(gyaw_nom)
        gx = gx_nom - lat_offset * np.sin(gyaw_nom)
        gvx, gvy = gv * np.cos(gyaw_nom), gv * np.sin(gyaw_nom)
        gax, gay = ga * np.cos(gyaw_nom), ga * np.sin(gyaw_nom)

        for T in t_range:
            xp = QuinticPolynomial(sx, svx, sax, gx, gvx, gax, T)
            yp = QuinticPolynomial(sy, svy, say, gy, gvy, gay, T)

            # increased sampling for collision checks
            t_check = np.linspace(0.0, T, 40)
            rx = [xp.calc_pos(tt) for tt in t_check]
            ry = [yp.calc_pos(tt) for tt in t_check]

            collision, _ = check_collision_details(rx, ry, obstacle, road_func)

            if not collision:
                # compute jerk cost (comfort)
                jx = np.array([xp.calc_jerk(tt) for tt in t_check])
                jy = np.array([yp.calc_jerk(tt) for tt in t_check])

                # cost components: duration, jerk (weighted), lateral deviation (weighted)
                T_cost = T
                jerk_cost = 0.01 * np.sum(jx**2 + jy**2)   # favor faster but comfortable trajectories
                lat_cost = 2.0 * abs(lat_offset)

                base_cost = T_cost + jerk_cost + lat_cost

                path_data = {
                    "T": T,
                    "end_state": [gx, gy, gyaw_nom, gv, ga],
                    "polys": (xp, yp),
                    "cost": base_cost
                }

                if base_cost < min_safe_cost:
                    min_safe_cost = base_cost
                    best_safe_path = path_data

    if best_safe_path is not None:
        T_best = best_safe_path["T"]
        xp, yp = best_safe_path["polys"]
        t_high_res = np.linspace(0.0, T_best, 60)
        final_x = [xp.calc_pos(tt) for tt in t_high_res]
        final_y = [yp.calc_pos(tt) for tt in t_high_res]
        final_yaw = np.arctan2(np.gradient(final_y), np.gradient(final_x))

        best_safe_path["x"] = final_x
        best_safe_path["y"] = final_y
        best_safe_path["yaw"] = final_yaw
        return best_safe_path

    return None


# --- ADDED FOR DIAGNOSTIC PLOTS ---
def plot_illustrative_example():
    """
    Plot Position / Velocity / Acceleration for a canonical 'stop' maneuver
    using a quintic profile.
    """
    print("Generating P-V-A diagnostic plot...")

    s0, v0, a0 = 0.0, 20.0, 0.0
    sT, vT, aT = 50.0, 0.0, 0.0
    T = 5.0

    traj = QuinticPolynomial(s0, v0, a0, sT, vT, aT, T)

    t = np.linspace(0.0, T, 200)
    pos = np.array([traj.calc_pos(tt) for tt in t])
    vel = np.array([traj.calc_vel(tt) for tt in t])
    acc = np.array([traj.calc_acc(tt) for tt in t])

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(f"Kinematic Profile for 'Stop' Maneuver (T={T}s)", fontsize=14)

    axes[0].plot(t, pos, linewidth=2, label="Position")
    axes[0].axhline(sT, linestyle="--", label=f"Target: {sT} m")
    axes[0].set_ylabel("Position (m)")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(t, vel, linewidth=2, label="Velocity")
    axes[1].axhline(v0, linestyle="--", label=f"Start vel: {v0} m/s")
    axes[1].axhline(vT, linestyle="--", label=f"Target vel: {vT} m/s")
    axes[1].set_ylabel("Velocity (m/s)")
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(t, acc, linewidth=2, label="Acceleration")
    axes[2].axhline(a0, linestyle="--", label=f"Start/End acc: {a0} m/s²")
    axes[2].set_ylabel("Acceleration (m/s²)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    # Note: caller should plt.show()


# =========================================
# Main Execution
# =========================================
if __name__ == "__main__":

    # 1) Diagnostic P-V-A plot
    plot_illustrative_example()

    # 2) Setup road and waypoints
    x_road = np.linspace(0.0, 150.0, 750)
    yc, yl, yr = get_road_boundaries(x_road)

    wp_x = [0.0, 50.0, 100.0, 150.0]
    waypoints = []
    for i, wx in enumerate(wp_x):
        wy, _, _ = get_road_boundaries(np.array([wx]))
        v_target = 12.0 if i < len(wp_x) - 1 else 0.0
        waypoints.append([wx, wy[0], get_road_yaw(wx), v_target, 0.0])

    # 3) Procedural obstacles
    obstacles = []
    for i in range(len(waypoints) - 1):
        ox = random.uniform(wp_x[i] + 20.0, wp_x[i + 1] - 20.0)
        lane_pos = random.choice([-1, 0, 1])
        oy_center, _, _ = get_road_boundaries(np.array([ox]))
        oy = oy_center[0] + lane_pos * (ROAD_WIDTH / 4.5)

        if random.random() > 0.5:
            width, height = random.uniform(3.0, 5.0), random.uniform(1.5, 2.5)
        else:
            width, height = random.uniform(1.5, 2.5), random.uniform(3.0, 5.0)

        obstacles.append((ox, oy, width, height))

    # 4) Unoptimized straight-line path for comparison
    unopt_x, unopt_y = [], []
    for i in range(len(waypoints) - 1):
        p1, p2 = waypoints[i], waypoints[i + 1]
        unopt_x.extend(np.linspace(p1[0], p2[0], 15))
        unopt_y.extend(np.linspace(p1[1], p2[1], 15))

    # 5) Run the planner segment-by-segment
    opt_x, opt_y, opt_yaw = [], [], []
    current_state = waypoints[0]
    print(f"Planning on randomized road (Amp={ROAD_AMP:.2f}, Freq={ROAD_FREQ:.2f})...")

    for i in range(len(waypoints) - 1):
        print(f"  Segment {i + 1}/{len(waypoints) - 1}...")
        path = plan_single_segment(current_state, waypoints[i + 1], obstacles[i], get_road_boundaries)
        if path is not None:
            opt_x.extend(path["x"])
            opt_y.extend(path["y"])
            opt_yaw.extend(path["yaw"])
            current_state = path["end_state"]
        else:
            print(f"CRITICAL FAIL at segment {i + 1}: no safe path found.")
            break

    # 6) Visualization: static comparison + animation
    print("Planning complete. Rendering plots...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))

    # Static comparison
    ax1.set_title("Comparison: Straight-Line vs. Optimized Trajectory")
    ax1.fill_between(x_road, yl, yr, alpha=0.3, color="gray")
    ax1.plot(x_road, yc, "--", linewidth=1, label="Centerline")
    ax1.plot(x_road, yl, "-", linewidth=1)
    ax1.plot(x_road, yr, "-", linewidth=1)
    for idx, (ox, oy, w, h) in enumerate(obstacles):
        # avoid duplicate legend entries
        rect = Rectangle((ox - w / 2.0, oy - h / 2.0), w, h, color="firebrick", alpha=0.8)
        ax1.add_patch(rect)
    ax1.plot(unopt_x, unopt_y, "r--", linewidth=2, label="Unoptimized")
    ax1.plot(opt_x, opt_y, "g-", linewidth=3, label="Optimized")
    ax1.set_aspect("equal")
    ax1.set_ylim(np.min(yr) - 5.0, np.max(yl) + 5.0)
    # deduplicate legend handles
    handles, labels = ax1.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax1.legend(by_label.values(), by_label.keys())
    ax1.grid(True)

    # Animation axes
    ax2.set_title("Animation: Optimized Autonomous Driving")
    ax2.fill_between(x_road, yl, yr, alpha=0.3, color="gray")
    ax2.plot(x_road, yc, "--", linewidth=1)
    ax2.plot(x_road, yl, "-", linewidth=1)
    ax2.plot(x_road, yr, "-", linewidth=1)
    for ox, oy, w, h in obstacles:
        ax2.add_patch(Rectangle((ox - w / 2.0, oy - h / 2.0), w, h, color="firebrick"))
    ax2.set_aspect("equal")
    ax2.set_ylim(np.min(yr) - 5.0, np.max(yl) + 5.0)
    ax2.grid(True)

    # path trace and car patch
    path_line, = ax2.plot([], [], "b-", linewidth=2, alpha=0.5)
    car_w, car_h = 3.0, 1.5
    car_body = Rectangle((0, 0), car_w, car_h, color="blue", zorder=10)
    ax2.add_patch(car_body)

    def update(frame):
        if len(opt_x) == 0:
            return path_line, car_body
        if frame >= len(opt_x):
            frame = len(opt_x) - 1

        x = opt_x[frame]
        y = opt_y[frame]
        yaw = opt_yaw[frame]

        # position car rectangle centered at (x,y) and rotate around center
        car_body.set_xy((x - car_w / 2.0, y - car_h / 2.0))
        tr = transforms.Affine2D().rotate_around(x, y, yaw) + ax2.transData
        car_body.set_transform(tr)

        path_line.set_data(opt_x[:frame + 1], opt_y[:frame + 1])

        # camera follows the car
        ax2.set_xlim(x - 50.0, x + 50.0)
        return path_line, car_body

    ani = animation.FuncAnimation(fig, update, frames=max(1, len(opt_x)), interval=30, blit=False, repeat=False)

    plt.tight_layout()
    plt.show()
