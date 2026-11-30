"""MuJoCo robot simulator with automatic position control for Panda-Omron mobile manipulator."""

import time
import numpy as np
import mujoco, mujoco.viewer
from scipy.spatial.transform import Rotation as R
from typing import Optional, List, Tuple
from simulator_util import PathPlanner, GridMapUtils


class RobotConfig:
    """Robot simulation configuration constants."""

    # Mobile base joints: [x, y, theta]
    MOBILE_JOINT_NAMES = [
        "mobilebase0_joint_mobile_side",
        "mobilebase0_joint_mobile_forward",
        "mobilebase0_joint_mobile_yaw"
    ]

    MOBILE_ACTUATOR_NAMES = [
        "mobilebase0_actuator_mobile_side",
        "mobilebase0_actuator_mobile_forward",
        "mobilebase0_actuator_mobile_yaw"
    ]

    # Panda arm joints: [joint1 ~ joint7]
    ARM_JOINT_NAMES = [
        "robot0_joint1",
        "robot0_joint2",
        "robot0_joint3",
        "robot0_joint4",
        "robot0_joint5",
        "robot0_joint6",
        "robot0_joint7"
    ]

    ARM_ACTUATOR_NAMES = [
        "robot0_torq_j1",
        "robot0_torq_j2",
        "robot0_torq_j3",
        "robot0_torq_j4",
        "robot0_torq_j5",
        "robot0_torq_j6",
        "robot0_torq_j7"
    ]

    # End effector site name
    EE_SITE_NAME = "gripper0_right_grip_site"

    # Gripper actuator names (2-finger parallel gripper)
    GRIPPER_ACTUATOR_NAMES = [
        "gripper0_right_gripper_finger_joint1",
        "gripper0_right_gripper_finger_joint2"
    ]

    # Mobile PID controller gains
    MOBILE_KP = np.array([3.00, 3.00, 2.00])  # 기존 [2.0, 2.0, 1.5]
    MOBILE_KI = np.array([0.30, 0.30, 0.01])
    MOBILE_I_LIMIT = np.array([0.60, 0.60, 0.02])
    MOBILE_KD = np.array([1.50, 1.50, 0.70])  # 기존 [1.0, 1.0, 0.5]

    # Arm PID controller gains for position control (7 joints)
    ARM_KP = np.array([2.0, 2.0, 2.0, 2.0, 1.5, 1.0, 1.0])
    ARM_KI = np.array([0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05])
    ARM_I_LIMIT = np.array([0.2, 0.2, 0.2, 0.2, 0.1, 0.1, 0.1])
    ARM_KD = np.array([0.05, 0.05, 0.05, 0.05, 0.01, 0.01, 0.01])
    ARM_JOINT_LIMITS = np.array([[-2.9, 2.9]] * 7)

    # IK solver parameters
    IK_MAX_ITERATIONS = 100
    IK_POSITION_TOLERANCE = 0.001  # 1mm
    IK_ORIENTATION_TOLERANCE = 0.01  # ~0.57 degrees
    IK_DAMPING = 0.01  # Damped Least Squares damping factor
    IK_STEP_SIZE = 0.5  # Step size for joint updates

    # Camera settings
    CAM_LOOKAT = [-0.8, -0.8, 0.8]
    CAM_DISTANCE = 7.5
    CAM_AZIMUTH = 135
    CAM_ELEVATION = -25

    MOBILE_INIT_POSITION = np.array([-1.0, 1.0, 0.0])
    ARM_INIT_POSITION = np.array([-0.0114, -1.0319,  0.0488, -2.2575,  0.0673,  1.5234, 0.6759])
    GRIPPER_INIT_WIDTH = 0.08

    # Mobile base physical dimensions
    MOBILE_BASE_RADIUS = 0.35  # Approximate radius of mobile base footprint in meters

    # Grid map parameters
    GRID_SIZE = 0.1  # Grid cell size in meters


class MujocoSimulator:
    """MuJoCo simulator with PD-controlled mobile base position tracking."""

    def __init__(self, xml_path: str = "../model/robocasa/site.xml") -> None:
        """Initialize simulator with MuJoCo model and control indices."""
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        # 캐비닛/냉장고 문·손잡이는 몸체와 항상 맞닿아 있어 접촉 계산만 낭비한다(약 90개 접촉).
        # 로봇이 문을 여는 작업이 없으므로 충돌을 꺼서 스텝 시간을 약 35% 줄인다.
        # 문 열기 작업을 추가하면 이 블록을 제거할 것.
        for g in range(self.model.ngeom):
            body = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[g]) or ""
            if "door" in body or "handle" in body:
                self.model.geom_contype[g] = 0
                self.model.geom_conaffinity[g] = 0
        self.data  = mujoco.MjData(self.model)
        self._mobile_target_position = RobotConfig.MOBILE_INIT_POSITION.copy()
        self._arm_target_joint = RobotConfig.ARM_INIT_POSITION.copy()
        self._gripper_target_width = RobotConfig.GRIPPER_INIT_WIDTH
        self.dt = self.model.opt.timestep # PID timestep
        self._mobile_error_integral = np.zeros(3,) # I of PID for mobile base
        self._arm_error_integral = np.zeros(7,) # I of PID for arm

        # Resolve joint/actuator names to indices
        self.mobile_joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                                 for name in RobotConfig.MOBILE_JOINT_NAMES]
        self.mobile_actuator_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                                    for name in RobotConfig.MOBILE_ACTUATOR_NAMES]
        
        # Resolve Panda arm joint IDs and set initial positions
        self.arm_joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                              for name in RobotConfig.ARM_JOINT_NAMES]
        self.arm_actuator_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                                 for name in RobotConfig.ARM_ACTUATOR_NAMES]
        self.arm_dof_indices = []
        for joint_id in self.arm_joint_ids:
            dof_adr = self.model.jnt_dofadr[joint_id]
            dof_num = self._get_joint_dof_count(joint_id)
            self.arm_dof_indices.extend(range(dof_adr, dof_adr + dof_num))

        # Resolve end effector site ID
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, RobotConfig.EE_SITE_NAME)
        # Body used to measure the mobile base pose in world coordinates
        self.mobile_base_center_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "mobile_base_center"
        )

        # Resolve gripper actuator IDs
        self.gripper_actuator_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                                     for name in RobotConfig.GRIPPER_ACTUATOR_NAMES]

        # Resolve object IDs
        self.object_ids = []
        for i in range(self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if name and name.startswith("object_"):
                self.object_ids.append(i)
        
        # Set initial mobile base positions (qpos) and velocities (ctrl=0 for velocity control)
        for i, (joint_id, actuator_id) in enumerate(zip(self.mobile_joint_ids, self.mobile_actuator_ids)):
            self.data.qpos[joint_id] = RobotConfig.MOBILE_INIT_POSITION[i]
            self.data.ctrl[actuator_id] = 0.0  # velocity control is 0.0

        # Set initial joint positions (qpos) and actuator targets (ctrl)
        for i, (joint_id, actuator_id) in enumerate(zip(self.arm_joint_ids, self.arm_actuator_ids)):
            self.data.qpos[joint_id] = RobotConfig.ARM_INIT_POSITION[i]
            self.data.ctrl[actuator_id] = RobotConfig.ARM_INIT_POSITION[i]

        # Initialize grid map
        self.grid_map = np.load("grid_map.npy")

        # Cache floor geometry information to avoid repeated queries
        self._floor_geom_id = None
        self._floor_size = None
        self._floor_pos = None

        # Compute forward kinematics
        mujoco.mj_forward(self.model, self.data)

        # MOBILE_INIT_POSITION은 월드 좌표 목표인데, 위에서 관절값(qpos)으로 그대로 넣으면
        # 베이스 관절 원점이 월드와 (0.79, -1.0)만큼 어긋나 있어 월드 (-0.21, 0)(아일랜드 칸)에 스폰된다.
        # 그 상태로 대기하면 PID가 월드 (-1, 1)로 끌고 가다 아일랜드에 끼어 경로계획이 실패했다.
        # 관절-월드 오프셋을 구해 실제로 월드 MOBILE_INIT_POSITION에 스폰되도록 보정한다.
        qadr = [self.model.jnt_qposadr[j] for j in self.mobile_joint_ids]
        offset = self.get_mobile_position()[:2] - self.data.qpos[qadr[:2]]
        self.data.qpos[qadr[:2]] = RobotConfig.MOBILE_INIT_POSITION[:2] - offset
        mujoco.mj_forward(self.model, self.data)
        self._init_qpos = self.data.qpos.copy()  # 뷰어 리셋 시 복원용


    def _get_joint_dof_count(self, joint_id: int) -> int:
        joint_type = self.model.jnt_type[joint_id]
        if joint_type == mujoco.mjtJoint.mjJNT_FREE:
            return 6
        if joint_type == mujoco.mjtJoint.mjJNT_BALL:
            return 3
        if joint_type in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE):
            return 1
        raise ValueError(f"Unsupported joint type for joint_id {joint_id}")
    
    # ============================================================
    # Mobile Base Control Methods
    # ============================================================

    def get_mobile_position(self) -> np.ndarray:
        """Get current mobile base pose [x, y, theta] in world frame."""
        base_pos = self.data.site_xpos[self.mobile_base_center_id]
        base_rot = self.data.site_xmat[self.mobile_base_center_id].reshape(3, 3)
        base_theta = np.arctan2(base_rot[1, 0], base_rot[0, 0])
        return np.array([base_pos[0], base_pos[1], base_theta])

    def get_mobile_target_position(self) -> np.ndarray:
        """Get current mobile base target pose [x, y, theta] in world frame."""
        return self._mobile_target_position

    def set_mobile_target_position(self, mobile_target_position: np.ndarray) -> None:
        """Set mobile base target pose [x, y, theta] in world frame."""
        self._mobile_target_position = np.array(mobile_target_position)
        self._mobile_error_integral[:] = 0

    def get_mobile_position_diff(self) -> np.ndarray:
        """Get mobile base position error [delta_x, delta_y, delta_theta] between target and current position."""
        diff = self._mobile_target_position - self.get_mobile_position()
        diff[2] = np.arctan2(np.sin(diff[2]), np.cos(diff[2]))
        return diff

    def get_mobile_velocity(self) -> np.ndarray:
        """Get current mobile base velocity [vx, vy, omega] from joint velocities."""
        return np.array([
            self.data.qvel[self.mobile_joint_ids[0]],
            self.data.qvel[self.mobile_joint_ids[1]],
            self.data.qvel[self.mobile_joint_ids[2]]
        ])

    def _compute_mobile_control(self) -> np.ndarray:
        """Compute PD control commands [vx, vy, omega] for mobile base to reach target."""
        current_pos = self.get_mobile_position()
        current_vel = self.get_mobile_velocity()

        pos_error = self.get_mobile_position_diff()
        self._mobile_error_integral += pos_error * self.dt
        self._mobile_error_integral = np.clip(
            self._mobile_error_integral,
            -RobotConfig.MOBILE_I_LIMIT,
            RobotConfig.MOBILE_I_LIMIT
        )

        p_term = RobotConfig.MOBILE_KP * pos_error
        i_term = RobotConfig.MOBILE_KI * self._mobile_error_integral
        d_term = RobotConfig.MOBILE_KD * current_vel

        pid_cmd = p_term + i_term - d_term
        return pid_cmd
    
    # ============================================================
    # Mobile Planning Methods
    # ============================================================
    def plan_mobile_path(self, target_pos: np.ndarray, simplify: bool = True) -> Optional[List[np.ndarray]]:
        """Plan path for mobile base to reach target position using A* algorithm."""
        # A* 알고리즘(A* star algorithm) : 주어진 출발 노드(node)에서부터 목표 노드(node)까지 가는 최단 경로를 찾아내는 그래프 탐색 알고리즘
        # [1].Ensure target_pos is array-like with 2 elements(x,y)
        target_pos = np.array(target_pos[:2]) if len(target_pos) > 2 else np.array(target_pos)

        grid_size = RobotConfig.GRID_SIZE   # 0.1m (10cm) 단위 격자

        # Inflate obstacles by robot radius for collision-free planning
        # [2].장애물 팽창(Inflation): 로봇의 반지름(MOBILE_BASE_RADIUS)만큼 장애물을 부풀립니다.
        # 로봇은 '점'이 아니라 '부피'가 있기 때문에, 로봇의 중심이 벽에 너무 붙지 않도록 안전거리를 확보하는 과정입니다.
        inflated_map = PathPlanner.inflate_obstacles(
            self.grid_map,
            RobotConfig.MOBILE_BASE_RADIUS,
            grid_size
        )

        # [3].좌표 변환: 실제 세계의 미터(m) 단위를 격자 지도의 인덱스(i, j)로 바꿉니다.
        current_joint = self.get_mobile_position()                      # Get current position
        start_grid = self._world_to_grid(current_joint[:2], grid_size)  # Convert to grid coordinates
        goal_grid = self._world_to_grid(target_pos[:2], grid_size)

        # 시작점이 (팽창된) 장애물 안이면 A*가 바로 실패한다.
        # (뷰어 리셋으로 베이스가 기본 자세로 돌아가거나, 물체를 놓다가 장애물 쪽으로 밀린 경우)
        # 목표점과 같은 방식으로 가장 가까운 자유 칸에서 출발하도록 보정한다. 첫 웨이포인트가 그 칸이 된다.
        if inflated_map[start_grid[0], start_grid[1]] == 1:
            adjusted_start = PathPlanner.find_nearest_axial_free_cell(start_grid, inflated_map)
            if adjusted_start is None:
                return None
            start_grid = adjusted_start

        # Find the closest free cell to target in the INFLATED map
        # This ensures sufficient clearance at the final goal position
        # [4].목표 지점 유효성 검사: 만약 목적지가 벽 안이나 팽창된 위험 구역에 있다면,
        # 그 근처에서 가장 가까운 '이동 가능한' 칸을 찾습니다.
        if inflated_map[goal_grid[0], goal_grid[1]] == 1:
            # Target is in obstacle (safety inflated), find nearest free cell along axis
            adjusted_goal = PathPlanner.find_nearest_axial_free_cell(goal_grid, inflated_map)
            if adjusted_goal is None:
                return None
        else:
            # Target is already in safe free space
            adjusted_goal = goal_grid

        # Run A* search on inflated map to the adjusted goal
        # This ensures safe path planning while reaching as close as possible
        # [5].A* 탐색 수행: 부풀려진 지도 위에서 시작점부터 목표점까지의 최단 경로(격자 리스트)를 찾습니다.
        path_grid, closest_point = PathPlanner.astar_search(start_grid, adjusted_goal, inflated_map)
        
        if path_grid is None:
            return None

        # Simplify path if requested
        # [6].경로 단순화 및 부드럽게 만들기 (Post-processing)
        if simplify and len(path_grid) > 2:
            # First pass: Line-of-sight simplification -불필요한 경유지를 없애고 직선으로 갈 수 있는 곳은 합칩니다.
            path_grid = PathPlanner.simplify_path_line_of_sight(path_grid, inflated_map)
            
            # Second pass: Angle-based filtering - 너무 미세하게 꺾이는 지점들을 제거
            path_grid = PathPlanner.simplify_path_angle_filter(path_grid)
            
            # Third pass: B-spline smoothing - 꺾인 경로를 곡선 형태로 부드럽게 다듬습니다
            path_grid = PathPlanner.smooth_path_bspline(path_grid)
        
        # Convert grid path to world coordinates
        # [7].격자 좌표를 다시 세계 좌표(m)로 변환하고 로봇의 방향(Theta)을 계산
        path_world = []
        for i, grid_pos in enumerate(path_grid):
            world_xy = self._grid_to_world(grid_pos, grid_size)
            
            # Calculate orientation (theta)
            if i < len(path_grid) - 1:  # Point towards next waypoint - 다음 지점이 있다면: 다음 지점을 향해 각도를 설정
                next_xy = self._grid_to_world(path_grid[i + 1], grid_size)
                theta = np.arctan2(next_xy[1] - world_xy[1], next_xy[0] - world_xy[0])
            elif i > 0:                 # Last waypoint: use direction from previous waypoint (natural arrival)
                prev_xy = self._grid_to_world(path_grid[i - 1], grid_size)
                theta = np.arctan2(world_xy[1] - prev_xy[1], world_xy[0] - prev_xy[0])
            else:                       # Single waypoint: point towards original target - 지점이 하나뿐이라면: 원래 목표 지점을 향함
                theta = np.arctan2(target_pos[1] - world_xy[1], target_pos[0] - world_xy[0])
            
            path_world.append(np.array([world_xy[0], world_xy[1], theta]))

        # [8].Add final rotation waypoint to face the original target
        # 목적지에 도착한 후, 원래 원했던 방향으로 몸을 돌리도록 마지막 웨이포인트를 추가합니다.
        if len(path_world) > 0:
            last_pos = path_world[-1][:2]  # [x, y] of last waypoint
            target_theta = np.arctan2(target_pos[1] - last_pos[1], target_pos[0] - last_pos[0])

            # Add rotation waypoint (same position, different orientation)
            path_world.append(np.array([last_pos[0], last_pos[1], target_theta]))

        return path_world
    
    # 단순히 "가라"는 명령 외에도, 로봇이 급격하게 회전하다가 경로를 이탈하는 것을 방지하거나, 중간 지점에서는 멈추지 않고 부드럽게 통과하는 등의 제어 노하우가
    def follow_mobile_path(self, path_world: List[np.ndarray], timeout_per_waypoint: float = 300.0, verbose: bool = False) -> bool:
        """Follow a path by sequentially moving to each waypoint."""
        # plan_mobile_path가 경로를 못 찾으면 None을 주므로 TypeError 대신 실패로 반환
        if not path_world:
            return False
        if verbose:     # 상세내용 출력용 변수
            print(f"Following path with {len(path_world)} waypoints")
        
        for i, waypoint in enumerate(path_world):   # [1]. 경로상의 모든 점(waypoint)을 하나씩 순회
            if verbose:
                print(f"Moving to waypoint {i+1}/{len(path_world)}: [{waypoint[0]:.2f}, {waypoint[1]:.2f}, {waypoint[2]:.2f}]")
            
            # Check if this is the last waypoint    
            is_last_waypoint = (i == len(path_world) - 1)

            # Get current position
            curr_pos = self.get_mobile_position()

            # Calculate angle difference            # [2]. 제자리 회전 판단 (Angle Difference)
            angle_diff = waypoint[2] - curr_pos[2]  # 목표 방향과 현재 방향의 차이를 계산합니다. (-PI ~ PI 범위로 정규화)
            angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi

            if abs(angle_diff) > np.deg2rad(45):    # 만약 꺾어야 할 각도가 45도(deg2rad(45))보다 크다면,
                rotate_target = curr_pos.copy()     # 주행하면서 회전하는 대신 '제자리에서 먼저 회전'하여 주행 안정성을 높입니다.
                rotate_target[2] = waypoint[2]      # 위치는 그대로 두고 방향만 목표 방향으로 설정
                self.set_mobile_target_position(rotate_target)

                # Wait for rotation to complete     # 회전이 완료될 때까지 최대 5초간 대기합니다.
                start_time = time.time()
                while time.time() - start_time < 5.0:
                    if np.abs(self.get_mobile_position_diff()[2]) < np.deg2rad(5):
                        break                       # 각도 오차가 5도 이내로 들어오면 회전 완료로 간주
                    time.sleep(0.02)

            self.set_mobile_target_position(waypoint)   # [3]. 실제 이동 명령 전달
                      
            # Wait for convergence
            start_time = time.time()
            converged = False
            
            # [4]. 수렴 대기 (Convergence Check) 루프 : 로봇이 목표점에 충분히 도달했는지 실시간으로 감시
            # int ii = 0
            while time.time() - start_time < timeout_per_waypoint:
                # Check position and velocity convergence
                pos_diff = self.get_mobile_position_diff()      # 현재 위치 오차를 계산합니다.
                pos_diff[-1] /= 2  # Theta weighted at 50%      # 각도(Theta) 오차의 비중을 50%로 낮춰 거리 오차와 밸런스를 맞춤
                pos_error = np.linalg.norm(pos_diff)            # 오차의 크기(L2 norm)
                vel_error = np.linalg.norm(self.get_mobile_velocity()) # 현재 이동 속도
                
                if is_last_waypoint:                # [5]. 마지막 지점 vs 중간 지점 판정 기준 차별화 (핵심!)
                    # Last waypoint: Strict stop required
                    # 마지막 지점: 아주 정확하게 도착해야 하며, '완전히 멈춰야(속도 < 0.05)' 성공입니다.
                    # "빨간 볼"을 집기 전에는 이 조건이 충족되어야 다음 팔 동작으로 넘어갑니다.
                    if pos_error < 0.05 and vel_error < 0.05:
                        converged = True
                        if verbose:
                            print(f"  Reached destination in {time.time() - start_time:.2f}s")
                        break
                else:
                    # Intermediate waypoints: Pass through without stopping (no velocity check)
                    # 중간 지점: 굳이 멈출 필요 없습니다. 근처(0.15m 이내)에만 가면 
                    # 바로 다음 점으로 명령을 넘겨 로봇이 멈춤 없이 부드럽게 주행하게 합니다. (Fly-through)
                    if pos_error < 0.15:
                        converged = True
                        break
                
                time.sleep(0.02)    # CPU 부하를 줄이기 위한 미세 대기
            
            # 지정된 시간 내에 웨이포인트에 도달하지 못하면 실패(False)를 반환합니다.
            if not converged:
                if verbose:
                    print(f"  Timeout at waypoint {i+1} (pos_error={pos_error:.4f}, vel_error={vel_error:.4f})")
                return False
        
        if verbose:
            print("Path following completed successfully")
        return True

    # ============================================================
    # Arm Joint Control Methods
    # ============================================================

    def get_arm_target_joint(self) -> np.ndarray:
        """Get current arm target joint positions [j1~j7] in radians."""
        return self._arm_target_joint

    def set_arm_target_joint(self, arm_target_joint: np.ndarray) -> None:
        """Set arm target joint positions [j1~j7] in radians."""
        self._arm_target_joint = np.array(arm_target_joint)
        self._arm_error_integral[:] = 0

    def get_arm_joint_position(self) -> np.ndarray:
        """Get current arm joint positions [j1~j7] from joint states."""
        return np.array([self.data.qpos[jid] for jid in self.arm_joint_ids])

    def get_arm_joint_diff(self) -> np.ndarray:
        """Get arm position error [delta_j1~delta_j7] between target and current position."""
        return self._arm_target_joint - self.get_arm_joint_position()

    def get_arm_joint_velocity(self) -> np.ndarray:
        """Get current arm joint velocities [v1~v7] from joint velocities."""
        return np.array([self.data.qvel[jid] for jid in self.arm_joint_ids])

    def _compute_arm_control(self) -> np.ndarray:
        """Compute PID position control commands [j1~j7] for arm to reach target."""
        current_pos = self.get_arm_joint_position()
        current_vel = self.get_arm_joint_velocity()

        pos_error = self._arm_target_joint - current_pos
        
        # Update integral term with anti-windup
        self._arm_error_integral += pos_error * self.dt
        self._arm_error_integral = np.clip(
            self._arm_error_integral,
            -RobotConfig.ARM_I_LIMIT,
            RobotConfig.ARM_I_LIMIT
        )

        p_term = RobotConfig.ARM_KP * pos_error
        i_term = RobotConfig.ARM_KI * self._arm_error_integral
        d_term = RobotConfig.ARM_KD * current_vel

        return current_pos + p_term + i_term - d_term

    # ============================================================
    # End Effector Control Methods
    # ============================================================
    
    @staticmethod
    def _rotation_matrix_to_euler_xyz(rot: np.ndarray) -> np.ndarray:
        """Convert rotation matrix to XYZ Euler angles [roll, pitch, yaw]."""
        return R.from_matrix(rot.reshape(3, 3)).as_euler("xyz")

    def get_ee_position(self, data: Optional[mujoco.MjData] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Return current end effector position and orientation in world frame."""
        if data is None:
            data = self.data

        ee_pos = data.site_xpos[self.ee_site_id].copy()
        ee_rot = data.site_xmat[self.ee_site_id]
        ee_ori = self._rotation_matrix_to_euler_xyz(ee_rot)
        return ee_pos, ee_ori

    # **자코비안(Jacobian)**은 관절의 속도($\dot{q}$)와 손끝(End Effector)의 속도($\dot{x}$) 사이의 관계를 나타내는 행렬입니다. 
    # 수학적으로는 $\dot{x} = J(q)\dot{q}$로 표현
    def _compute_ee_jacobian(self, data: Optional[mujoco.MjData] = None) -> np.ndarray:
        """Compute 6x7 Jacobian for the end effector site (arm joints only)."""
        if data is None:
            data = self.data

        # 1. 빈 자코비안 행렬 초기화
        jacp = np.zeros((3, self.model.nv))     # 위치(Position)에 대한 3xNV 행렬
        jacr = np.zeros((3, self.model.nv))     # 회전(Rotation)에 대한 3xNV 행렬 (NV는 시뮬레이션 전체의 자유도 수)

        # 2. MuJoCo 함수를 사용하여 현재 상태에서의 자코비안을 계산
        # ee_site_id 위치에서의 선속도와 각속도 변화율을 계산합니다.
        mujoco.mj_jacSite(self.model, data, jacp, jacr, self.ee_site_id)

        # 3. 전체 로봇(모바일 베이스 포함) 중 '팔 관절(Arm Joints)'에 해당하는 열만 추출
        # 이 프로젝트의 로봇은 7자유도 팔을 가지므로, 최종적으로 6x7 행렬이 됩니다.
        jacp_arm = jacp[:, self.arm_dof_indices] # 위치 관련 (x, y, z)
        jacr_arm = jacr[:, self.arm_dof_indices] # 회전 관련 (roll, pitch, yaw)
        
        # 4. 위치와 회전 자코비안을 위아래로 쌓아서(Stack) 반환
        return np.vstack([jacp_arm, jacr_arm])

    # 목표 위치에 도달하기 위한 IK 해를 구합니다 (회전은 현재 상태 유지).
    def _solve_ik_position(self, target_pos: np.ndarray, max_iterations: Optional[int] = None) -> Tuple[bool, np.ndarray]:
        """Solve IK for a target position (orientation is kept constant). (회전(방향)은 현재 상태 유지)"""
        if max_iterations is None:
            max_iterations = RobotConfig.IK_MAX_ITERATIONS

        q = self.get_arm_joint_position().copy()    # 1. 현재 팔의 관절 각도를 복사하여 시작점으로 잡음

        ik_data = mujoco.MjData(self.model)
        ik_data.qpos[:] = self.data.qpos[:]         # 2. 계산용 임시 데이터 생성 (시뮬레이션 본체에 영향을 주지 않기 위함)

        for _ in range(max_iterations):             # 3. 최대 반복 횟수만큼 수치 해석 수행 (Newton-Raphson 유사 방식)
            for i, joint_id in enumerate(self.arm_joint_ids):   # 임시 데이터에 현재 가설 각도(q)를 적용하고 정기능학(FK) 계산
                ik_data.qpos[joint_id] = q[i]
            mujoco.mj_forward(self.model, ik_data)

            current_pos = ik_data.site_xpos[self.ee_site_id].copy()
            pos_error = target_pos - current_pos    # 4. 현재 손끝 위치와 목표 위치 사이의 오차 계산

            if np.linalg.norm(pos_error) < RobotConfig.IK_POSITION_TOLERANCE:
                return True, q                      # 5. 오차가 허용 오차(1mm)보다 작으면 성공으로 판정하고 반환

            jacobian = self._compute_ee_jacobian(ik_data)[:3, :]    # 6. Damped Least Squares (DLS)를 이용한 관절 업데이트량 계산. # 자코비안의 상단 3행(위치 부분)만 사용

            # 수식: dq = J^T * (J * J^T + λ^2 * I)^-1 * error
            # λ(IK_DAMPING)는 '댐핑' 계수로, 로봇 팔이 완전히 펴지는 등 
            # 특이점(Singularity) 근처에서 계산이 폭주하는 것을 막아줍니다.
            jjt = jacobian @ jacobian.T
            damping = (RobotConfig.IK_DAMPING ** 2) * np.eye(jacobian.shape[0])
            inv_term = np.linalg.inv(jjt + damping)
            dq = jacobian.T @ (inv_term @ pos_error)
            q += RobotConfig.IK_STEP_SIZE * dq                      # 7. 관절 각도 업데이트 및 관절 가동 범위(Limit) 제한 적용
            q = np.clip(q, RobotConfig.ARM_JOINT_LIMITS[:, 0], RobotConfig.ARM_JOINT_LIMITS[:, 1])

        return False, q     # 반복 횟수 내에 수렴하지 못한 경우 실패 반환
    
    def set_ee_target_position(self, target_pos: np.ndarray) -> Tuple[bool, np.ndarray]:
        """Set end effector target position in world frame."""
        success, joint_angles = self._solve_ik_position(target_pos)
        if success:
            self.set_arm_target_joint(joint_angles)
        return success, joint_angles

    # ============================================================
    # Gripper Control Methods
    # ============================================================

    def get_gripper_width(self) -> float:
        """Get current gripper width in meters."""
        return 2.0 * self.data.ctrl[self.gripper_actuator_ids[0]]
    
    def set_target_gripper_width(self, width: float) -> None:
        """Set target gripper width in meters (0.0 = closed, 0.08 = fully open)."""
        self._gripper_target_width = np.clip(width, 0.0, 0.08)
    
    def get_gripper_width_diff(self) -> float:
        """Get gripper width error between target and current position."""
        return self._gripper_target_width - self.get_gripper_width()
    
    def get_gripper_width_velocity(self) -> float:
        """Get gripper width velocity."""
        return self.data.ctrl[self.gripper_actuator_ids[0]]
    
    def _compute_gripper_control(self) -> np.ndarray:
        """Compute gripper control commands."""
        # Target width is symmetric: finger1 = +width/2, finger2 = -width/2
        target_finger1 = self._gripper_target_width / 2.0
        target_finger2 = -self._gripper_target_width / 2.0
        
        return np.array([target_finger1, target_finger2])
    
    # ============================================================
    # Pick & Place Methods
    # ============================================================
    # 로봇 팔이 목표한 각도에 정확히 도달해서 멈췄는지 감시하는 "체크포인트" 역할 수행
    def _wait_for_arm_convergence(self, timeout: float = 10.0) -> bool:
        """Wait for arm to converge to target position."""
        start_time = time.time()
        while time.time() - start_time < timeout:
            pos_error = np.linalg.norm(self.get_arm_joint_diff())       # 1. 현재 관절 각도와 목표 각도의 차이(오차) 계산
            vel_error = np.linalg.norm(self.get_arm_joint_velocity())   # 2. 현재 각 관절의 움직임 속도 계산
            if pos_error < 0.1 and vel_error < 0.1:                     # 3. 판정 기준: 오차가 0.1 라디안 미만이고, 속도가 0.1 미만(거의 정지)일 때
                return True     # 이 기준이 너무 엄격하면 타임아웃이 나고, 너무 널널하면 팔이 덜덜거릴 때 다음 단계로 넘어갑니다.
            time.sleep(0.02)
        return False            # 시간 내에 멈추지 못하면 실패 반환

    def pick_object(
        self, 
        object_pos: np.ndarray, 
        approach_height: float = 0.1, 
        lift_height: float = 0.2,
        return_to_home: bool = True,
        timeout: float = 10.0,
        verbose: bool = False
    ) -> bool:
        """Pick up an object at the specified position."""
        if verbose:
            print(f"Starting pick sequence at position [{object_pos[0]:.3f}, {object_pos[1]:.3f}, {object_pos[2]:.3f}]")
        
        # Step 1: Open gripper
        if verbose:
            print("  Step 1: Opening gripper...")
        self.set_target_gripper_width(0.08)         # 물체를 잡기 전 방해되지 않도록 최대 너비(0.08m)로 벌립
        time.sleep(1.0)                             # 집게가 완전히 벌어질 물리적 시간
        
        # Step 2: Move to approach position (above object)
        # 물체 바로 위(object_pos + approach_height)로 팔을 보냅니다.
        # 바로 옆에서 들어가면 물체를 쳐서 날려버릴 수 있기 때문에 위에서 아래로 접근합니다.
        approach_pos = np.array([object_pos[0], object_pos[1], object_pos[2] + approach_height])
        if verbose:
            print(f"  Step 2: Moving to approach position (height: {approach_height:.3f}m above object)...")
        success, _ = self.set_ee_target_position(approach_pos)
        if not success:
            if verbose:
                print("  Failed to reach approach position")
            return False
        
        if not self._wait_for_arm_convergence(timeout):
            if verbose:
                print("  Timeout waiting for approach position")
            return False
        
        # Step 3: Lower to grasp position   물체의 실제 높이로 팔을 천천히 내립니다.
        grasp_pos = np.array([object_pos[0], object_pos[1], object_pos[2]])
        if verbose:
            print(f"  Step 3: Lowering to grasp position...")
        success, _ = self.set_ee_target_position(grasp_pos)
        if not success:
            if verbose:
                print("  Failed to reach grasp position")
            return False
        
        if not self._wait_for_arm_convergence(timeout):
            if verbose:
                print("  Timeout waiting for grasp position")
            return False
        
        # Step 4: Close gripper to grasp
        if verbose:
            print("  Step 4: Closing gripper to grasp...")
        self.set_target_gripper_width(0.02)     # 집게를 0.02m(2cm)까지 오므립니다.
        time.sleep(1.5)  # Wait for gripper to close and stabilize
        
        # Step 5: Lift object   lift_height 만큼 물체 올리기
        lift_pos = np.array([object_pos[0], object_pos[1], object_pos[2] + lift_height])
        if verbose:
            print(f"  Step 5: Lifting object (height: {lift_height:.3f}m above original position)...")
        success, _ = self.set_ee_target_position(lift_pos)
        if not success:
            if verbose:
                print("  Failed to lift object")
            return False
        
        if not self._wait_for_arm_convergence(timeout):
            if verbose:
                print("  Timeout waiting for lift position")
            return False
        
        # Step 6: Return to home position (optional)    홈 위치로 복귀 (옵션)
        if return_to_home:
            if verbose:
                print("  Step 6: Returning arm to home position...")
            self.set_arm_target_joint(RobotConfig.ARM_INIT_POSITION)
            
            if not self._wait_for_arm_convergence(timeout):
                if verbose:
                    print("  Timeout waiting for home position")
                return False
        
        if verbose:
            print("  Pick sequence completed successfully!")
        return True
    
    def place_object(   # 물체를 놓는 과정은 집는 과정의 역순이지만, 놓은 직후 팔을 치울 때 물체를 건드리지 않는 것이 핵심
        self,
        place_pos: np.ndarray,
        approach_height: float = 0.2,
        retract_height: float = 0.3,
        return_to_home: bool = True,
        timeout: float = 10.0,
        verbose: bool = False
    ) -> bool:
        """Place an object at the specified position."""
        if verbose:
            print(f"Starting place sequence at position [{place_pos[0]:.3f}, {place_pos[1]:.3f}, {place_pos[2]:.3f}]")
        
        # Step 1: Move to approach position (above placement location) # 바구니 바닥에 닿기 전, 공중에서 위치를 먼저 잡습니다.
        approach_pos = np.array([place_pos[0], place_pos[1], place_pos[2] + approach_height])
        if verbose:
            print(f"  Step 1: Moving to approach position (height: {approach_height:.3f}m above target)...")
        success, _ = self.set_ee_target_position(approach_pos)
        if not success:
            if verbose:
                print("  Failed to reach approach position")
            return False
        
        if not self._wait_for_arm_convergence(timeout):
            if verbose:
                print("  Timeout waiting for approach position")
            return False
        
        # Step 2: Open gripper to release   집게를 벌려 물체를 자유 낙하시키거나 바닥에 놓습니다.
        if verbose:
            print("  Step 2: Opening gripper to release object...")
        self.set_target_gripper_width(0.08) 
        time.sleep(1.5)  # Wait for gripper to open and object to settle
        
        # Step 3: Retract upward    물체를 놓은 후 팔을 위로 쑥 빼서 물체나 바구니와의 간섭을 피함
        retract_pos = np.array([place_pos[0], place_pos[1], place_pos[2] + retract_height])
        if verbose:
            print(f"  Step 3: Retracting (height: {retract_height:.3f}m above placement)...")
        success, _ = self.set_ee_target_position(retract_pos)
        if not success:
            if verbose:
                print("  Failed to retract")
            return False
        
        if not self._wait_for_arm_convergence(timeout):
            if verbose:
                print("  Timeout waiting for retract position")
            return False
        
        # Step 4: Return to home position (optional)
        if return_to_home:
            if verbose:
                print("  Step 4: Returning arm to home position...")
            self.set_arm_target_joint(RobotConfig.ARM_INIT_POSITION)
            
            if not self._wait_for_arm_convergence(timeout):
                if verbose:
                    print("  Timeout waiting for home position")
                return False
        
        if verbose:
            print("  Place sequence completed successfully!")
        return True
    
    # ============================================================
    # Object Interaction Methods
    # ============================================================

    def get_object_positions(self) -> dict:
        """Get list of object dictionaries with id, name, position and orientation in world frame."""
        objects = {}
        for i in self.object_ids:
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
            if name and name.startswith("object_"):
                objects[name] = {
                    'id': i,
                    'pos': self.data.xpos[i], 
                    'ori': self._rotation_matrix_to_euler_xyz(self.data.xmat[i])
                }
        return objects

    # ============================================================
    # Grid Map Methods
    # ============================================================

    def get_grid_map(self) -> np.ndarray:
        """Get grid map of the environment.

        Returns:
            np.ndarray: Binary occupancy grid (0=free, 1=occupied)
        """
        return self.grid_map

    def _get_floor_info(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get cached floor geometry information.

        Returns:
            Tuple[np.ndarray, np.ndarray]: (floor_size, floor_pos) where floor_pos may change
        """
        if self._floor_geom_id is None:
            self._floor_geom_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor_room_g0"
            )
            self._floor_size = self.model.geom_size[self._floor_geom_id]
        # Floor position may change, so always get from data
        self._floor_pos = self.data.geom_xpos[self._floor_geom_id]
        return self._floor_size, self._floor_pos

    def _world_to_grid(self, world_pos: Tuple[float, float], grid_size: float = RobotConfig.GRID_SIZE) -> Tuple[int, int]:
        """Convert world position [x, y] to grid indices [i, j].

        Args:
            world_pos: World position (x, y) in meters
            grid_size: Grid cell size in meters (default: RobotConfig.GRID_SIZE)

        Returns:
            Tuple[int, int]: Grid indices (i, j)
        """
        _, floor_pos = self._get_floor_info()
        return GridMapUtils.world_to_grid(world_pos, floor_pos, self.grid_map.shape, grid_size)

    def _grid_to_world(self, grid_pos: Tuple[int, int], grid_size: float = RobotConfig.GRID_SIZE) -> np.ndarray:
        """Convert grid indices [i, j] to world position [x, y].

        Args:
            grid_pos: Grid indices (i, j)
            grid_size: Grid cell size in meters (default: RobotConfig.GRID_SIZE)

        Returns:
            np.ndarray: World position [x, y] in meters
        """
        _, floor_pos = self._get_floor_info()
        return GridMapUtils.grid_to_world(grid_pos, floor_pos, self.grid_map.shape, grid_size)

    # ============================================================
    # Simulation Loop
    # ============================================================

    def run(self) -> None:
        """Run simulation with 3D viewer and PD control loop (blocking)."""
        with mujoco.viewer.launch_passive(self.model, self.data) as v:
            # Camera setup
            v.cam.lookat[:] = RobotConfig.CAM_LOOKAT
            v.cam.distance = RobotConfig.CAM_DISTANCE
            v.cam.azimuth = RobotConfig.CAM_AZIMUTH
            v.cam.elevation = RobotConfig.CAM_ELEVATION

            # Hide debug visuals
            v.opt.geomgroup[0] = 0
            v.opt.sitegroup[0] = v.opt.sitegroup[1] = v.opt.sitegroup[2] = 0
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = False
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = False
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_PERTOBJ] = False
            v.opt.frame = mujoco.mjtFrame.mjFRAME_NONE
            v.opt.label = mujoco.mjtLabel.mjLABEL_NONE

            # 뷰어 렌더링(sync)을 매 물리 스텝(2ms)마다 하면 실시간 대비 0.07배로 느려진다.
            # 화면 갱신은 60Hz면 충분하므로 그 간격으로만 sync 한다.
            sync_interval = 1.0 / 60.0
            last_sync = 0.0

            # Main loop
            last_time = self.data.time
            while v.is_running():
                if self.data.time < last_time:
                    # 뷰어 리셋(Backspace)은 qpos0(아일랜드 안 자세)로 돌아가므로 보정된 초기 상태로 되돌리고
                    # 남아 있는 이전 목표도 초기값으로 바꿔 로봇이 옛 목표로 돌진하지 않게 한다.
                    self.data.qpos[:] = self._init_qpos
                    self.data.qvel[:] = 0
                    mujoco.mj_forward(self.model, self.data)
                    self.set_mobile_target_position(RobotConfig.MOBILE_INIT_POSITION.copy())
                    self.set_arm_target_joint(RobotConfig.ARM_INIT_POSITION.copy())
                    self.set_target_gripper_width(RobotConfig.GRIPPER_INIT_WIDTH)
                last_time = self.data.time

                # mobile base control
                mobile_control = self._compute_mobile_control()
                self.data.ctrl[self.mobile_actuator_ids[0]] = mobile_control[0]
                self.data.ctrl[self.mobile_actuator_ids[1]] = mobile_control[1]
                self.data.ctrl[self.mobile_actuator_ids[2]] = mobile_control[2]

                # arm control
                arm_control = self._compute_arm_control()
                for i, actuator_id in enumerate(self.arm_actuator_ids):
                    self.data.ctrl[actuator_id] = arm_control[i]

                # gripper control
                gripper_control = self._compute_gripper_control()
                for i, actuator_id in enumerate(self.gripper_actuator_ids):
                    self.data.ctrl[actuator_id] = gripper_control[i]

                mujoco.mj_step(self.model, self.data)

                now = time.perf_counter()
                if now - last_sync >= sync_interval:
                    v.sync()
                    last_sync = now
