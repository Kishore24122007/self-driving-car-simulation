import matplotlib.pyplot as plt
import numpy as np
import matplotlib.animation as animation
from matplotlib.patches import Rectangle
import matplotlib.transforms as transforms
import random

random.seed(1)
np.random.seed(1)

plt.style.use("seaborn-v0_8-darkgrid")

# ===============================
# QUINTIC POLYNOMIAL
# ===============================
class QuinticPolynomial:
    def __init__(self, start_pos, start_vel, start_acc,
                 end_pos, end_vel, end_acc, T):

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

        self.a3, self.a4, self.a5 = np.linalg.solve(A, b)

    def calc_pos(self, t):
        return (self.a0 +
                self.a1 * t +
                self.a2 * t**2 +
                self.a3 * t**3 +
                self.a4 * t**4 +
                self.a5 * t**5)

    def calc_jerk(self, t):
        return 6.0 * self.a3 + 24.0 * self.a4 * t + 60.0 * self.a5 * t**2


# ===============================
# ROAD
# ===============================
ROAD_AMP = random.uniform(4.0, 8.0)
ROAD_FREQ = random.uniform(25.0, 40.0)
ROAD_WIDTH = 14.0


def get_road_boundaries(x_vals):
    y_center = ROAD_AMP * np.sin(x_vals / ROAD_FREQ) + 5.0
    y_left = y_center + ROAD_WIDTH / 2.0
    y_right = y_center - ROAD_WIDTH / 2.0
    return y_center, y_left, y_right


def get_road_yaw(x):
    dy_dx = (ROAD_AMP / ROAD_FREQ) * np.cos(x / ROAD_FREQ)
    return np.arctan(dy_dx)


# ===============================
# COLLISION CHECK (MULTIPLE OBSTACLES)
# ===============================
def check_collision_details(rx, ry, obstacles, road_func):

    for obs in obstacles:
        ox = obs["x"]
        oy = obs["y"]
        w = obs["w"]
        h = obs["h"]

        margin = 1.3
        x_min = ox - w/2 - margin
        x_max = ox + w/2 + margin
        y_min = oy - h/2 - margin
        y_max = oy + h/2 + margin

        for px, py in zip(rx, ry):

            if x_min <= px <= x_max and y_min <= py <= y_max:
                return True

            _, y_left, y_right = road_func(np.array([px]))

            if py > (y_left[0] - 0.5) or py < (y_right[0] + 0.5):
                return True

    return False


# ===============================
# PLANNER
# ===============================
def plan_single_segment(start, end_nominal, obstacles, road_func):

    sx, sy, syaw, sv, sa = start
    gx_nom, gy_nom, gyaw_nom, gv, ga = end_nominal

    svx, svy = sv*np.cos(syaw), sv*np.sin(syaw)
    sax, say = sa*np.cos(syaw), sa*np.sin(syaw)

    best_path = None
    min_cost = float("inf")

    lateral_offsets = np.linspace(-5.0, 5.0, 15)
    t_range = np.arange(4.0, 10.0, 1.0)

    for lat in lateral_offsets:

        gy = gy_nom + lat*np.cos(gyaw_nom)
        gx = gx_nom - lat*np.sin(gyaw_nom)

        gvx, gvy = gv*np.cos(gyaw_nom), gv*np.sin(gyaw_nom)
        gax, gay = ga*np.cos(gyaw_nom), ga*np.sin(gyaw_nom)

        for T in t_range:

            xp = QuinticPolynomial(sx, svx, sax, gx, gvx, gax, T)
            yp = QuinticPolynomial(sy, svy, say, gy, gvy, gay, T)

            t_check = np.linspace(0, T, 40)
            rx = [xp.calc_pos(tt) for tt in t_check]
            ry = [yp.calc_pos(tt) for tt in t_check]

            collision = check_collision_details(rx, ry, obstacles, road_func)

            if not collision:
                jx = np.array([xp.calc_jerk(tt) for tt in t_check])
                jy = np.array([yp.calc_jerk(tt) for tt in t_check])

                cost = T + 0.01*np.sum(jx**2 + jy**2) + 2.0*abs(lat)

                if cost < min_cost:
                    min_cost = cost
                    best_path = (rx, ry)

    return best_path


# ===============================
# MAIN
# ===============================
if __name__ == "__main__":

    x_road = np.linspace(0, 150, 750)
    yc, yl, yr = get_road_boundaries(x_road)

    waypoints = []
    for wx in [0, 50, 100, 150]:
        wy, _, _ = get_road_boundaries(np.array([wx]))
        waypoints.append([wx, wy[0], get_road_yaw(wx), 12.0, 0.0])

    # ===============================
    # MOVABLE OBSTACLES
    # ===============================
    obstacles = []
    for _ in range(3):
        ox = random.uniform(30, 120)
        oy_center, _, _ = get_road_boundaries(np.array([ox]))
        oy = oy_center[0]
        obstacles.append({
            "x": ox,
            "y": oy,
            "w": 3.0,
            "h": 3.0,
            "vx": random.uniform(-0.5, 0.5)
        })

    # Plan full path
    opt_x, opt_y = [], []
    current = waypoints[0]

    for i in range(len(waypoints)-1):
        path = plan_single_segment(current, waypoints[i+1],
                                   obstacles, get_road_boundaries)
        if path:
            opt_x.extend(path[0])
            opt_y.extend(path[1])
            current = waypoints[i+1]

    # ===============================
    # VISUALIZATION
    # ===============================
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.fill_between(x_road, yl, yr, alpha=0.3)
    ax.plot(x_road, yc, "--")

    obstacle_patches = []
    for obs in obstacles:
        rect = Rectangle((obs["x"]-obs["w"]/2,
                          obs["y"]-obs["h"]/2),
                         obs["w"], obs["h"],
                         color="red")
        ax.add_patch(rect)
        obstacle_patches.append(rect)

    car_w, car_h = 3.0, 1.5
    car = Rectangle((0, 0), car_w, car_h, color="blue")
    ax.add_patch(car)

    path_line, = ax.plot([], [], "g-", linewidth=3)

    ax.set_aspect("equal")

    def update(frame):

        # Move obstacles
        for obs, rect in zip(obstacles, obstacle_patches):
            obs["x"] += obs["vx"]
            rect.set_xy((obs["x"]-obs["w"]/2,
                         obs["y"]-obs["h"]/2))

        if frame >= len(opt_x):
            frame = len(opt_x)-1

        x = opt_x[frame]
        y = opt_y[frame]

        car.set_xy((x-car_w/2, y-car_h/2))
        path_line.set_data(opt_x[:frame+1],
                           opt_y[:frame+1])

        ax.set_xlim(x-50, x+50)

        return car, path_line

    ani = animation.FuncAnimation(fig, update,
                                  frames=len(opt_x),
                                  interval=30)

    plt.show()
