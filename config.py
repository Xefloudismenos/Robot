# Arena & grid dimensions
ARENA_W = 800
ARENA_H = 600
CELL_PX = 25
GRID_COLS = ARENA_W // CELL_PX  # 32
GRID_ROWS = ARENA_H // CELL_PX  # 24

# Differential-drive robot limits
ROBOT_R = 12.0
V_MAX = 110.0
W_MAX = 3.2
ACC_V_MAX = 220.0
ACC_W_MAX = 7.5
LOOKAHEAD_L = 9.0

# Geometry, sensor, comms & simulation step
VEL_POLY_SIDES = 24
ROBOT_POLY_SIDES = 12
N_RAYS = 36
LIDAR_MAX_R = 175.0
LANDMARK_RANGE = 190.0
COMM_RADIUS = 230.0
PACKET_DROP_PROB = 0.08
DT = 0.045

ROBOT_COLORS = ["deepskyblue", "mediumpurple", "mediumseagreen", "gold"]