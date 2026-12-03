#!/usr/bin/env python3
"""
Nó Principal de Missão (rm_parte2_jean):
Idêntico ao fluxo de rm_parte2_simp, alterando apenas o controlador de seguimento
de trajetórias para o Controlador por Linearização por Realimentação de Ponto
Deslocado à distância d (feedback_linearization_controller.py):

  1. MAPEAMENTO_SLAM:
     - Explora autonomamente a arena 10x10m usando LiDAR (2,0m) + 3 ultrassons (1,5m) e `slam_toolbox`.
     - Ao concluir o circuito de exploração, volta para a origem: (0.0, 0.0, 0.0).
  2. AGUARDANDO_PONTO:
     - Permanece parado aguardando o usuário escolher um ponto de interesse via `/goal_pose`
       (RViz 2D Goal Pose ou GUI interativa) ou via lista de 10 pontos (`auto_points`).
  3. PLANEJAMENTO SIMULTÂNEO (A* e Wavefront):
     - Gera simultaneamente as trajetórias A* e Wavefront no mapa inflado C-Space.
  4. EXECUÇÃO A* -> RETORNO AO INÍCIO -> EXECUÇÃO WAVEFRONT -> ESPERA PRÓXIMO PONTO:
     - Segue as trajetórias planejadas aplicando a inversão cinemática exata M(theta)^-1
       do ponto deslocado P_d = (x + d*cos(theta), y + d*sin(theta)).
"""

import json
import math
import threading
import numpy as np

from geometry_msgs.msg import PointStamped, PoseStamped, TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

from gz import transport13
from gz.msgs10.pose_v_pb2 import Pose_V

from .feedback_linearization_controller import track_polyline_feedback_linearization
from .planners import BENCHMARK_10_POINTS, inflate_occupancy_grid, plan_point_to_point
from .reactive_shield import ReactiveSensorController, wrap_angle


def quaternion_to_yaw(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def min_valid_range(msg: LaserScan, max_r: float) -> float:
    arr = np.asarray(msg.ranges, dtype=float)
    valid = np.isfinite(arr) & (arr >= max(0.02, msg.range_min)) & (arr <= max_r)
    if not np.any(valid):
        return max_r
    return float(np.min(arr[valid]))


class Parte2JeanMissionNode(Node):
    def __init__(self):
        super().__init__('parte2_jean_mission')

        self.declare_parameter('lidar_max_range', 2.0)
        self.declare_parameter('ultrasonic_max_range', 1.5)
        self.declare_parameter('inflation_radius', 0.37)
        self.declare_parameter('control_point_d', 0.15)
        self.declare_parameter('kp_fl', 2.2)
        self.declare_parameter('max_speed', 0.50)
        self.declare_parameter('return_speed', 0.58)
        self.declare_parameter('max_turn', 2.40)
        self.declare_parameter('auto_points', False)
        self.declare_parameter('num_auto_points', 10)
        self.declare_parameter('wait_pause_s', 0.8)
        self.declare_parameter('start_always_origin', False)
        self.declare_parameter('world_name', 'arena_parte2_obstaculos')

        self.lidar_max_range = float(self.get_parameter('lidar_max_range').value)
        self.ultra_max_range = float(self.get_parameter('ultrasonic_max_range').value)
        self.inflation_radius = float(self.get_parameter('inflation_radius').value)
        self.control_point_d = float(self.get_parameter('control_point_d').value)
        self.kp_fl = float(self.get_parameter('kp_fl').value)
        self.max_v = float(self.get_parameter('max_speed').value)
        self.return_v = float(self.get_parameter('return_speed').value)
        self.max_w = float(self.get_parameter('max_turn').value)
        self.auto_points = bool(self.get_parameter('auto_points').value)
        self.num_auto_points = int(self.get_parameter('num_auto_points').value)
        self.wait_pause_s = float(self.get_parameter('wait_pause_s').value)
        self.start_always_origin = bool(self.get_parameter('start_always_origin').value)
        self.world_name = str(self.get_parameter('world_name').value)

        # Controladores reativos para exploração SLAM e escudo de segurança
        self.explorer_ctrl = ReactiveSensorController(
            lidar_max_range=self.lidar_max_range,
            ultrasonic_max_range=self.ultra_max_range,
            safe_radius=0.34,
            max_v=0.50,
            max_w=2.30,
        )
        self.shield_ctrl = ReactiveSensorController(
            lidar_max_range=self.lidar_max_range,
            ultrasonic_max_range=self.ultra_max_range,
            safe_radius=0.19,
            max_v=self.max_v,
            max_w=self.max_w,
        )

        # Grade de ocupação SLAM unificada (220x220 células de 5cm -> [-5.5m, +5.5m])
        self.grid_res = 0.05
        self.grid_h = 220
        self.grid_w = 220
        self.grid_origin_x = -5.50
        self.grid_origin_y = -5.50
        self.slam_hits = np.zeros((self.grid_h, self.grid_w), dtype=np.int32)
        self.slam_free = np.zeros((self.grid_h, self.grid_w), dtype=np.int32)
        self.slam_toolbox_occ = np.zeros((self.grid_h, self.grid_w), dtype=bool)
        self.inflated_mask = np.zeros((self.grid_h, self.grid_w), dtype=bool)
        self.brushfire = np.full((self.grid_h, self.grid_w), 999, dtype=np.int32)

        # Circuito autônomo de varredura SLAM calibrado para LiDAR de 2,0m
        self.explore_waypoints = [
            (2.20,  0.00),
            (3.85,  0.00),
            (3.85,  3.85),
            (0.00,  3.95),
            (-3.85, 3.85),
            (-3.95, 0.00),
            (-3.85, -3.85),
            (0.00, -3.85),
            (3.85, -3.85),
            (3.85,  0.00),
            (1.05,  1.35),
            (0.00,  1.45),
            (-0.95, 1.35),
            (-1.55, 0.00),
            (-0.95, -1.10),
            (0.95, -1.15),
            (0.00,  0.00),
        ]
        self.wp_idx = 0
        self.origin_pose = (0.0, 0.0, 0.0)

        self.phase = 'MAPEAMENTO_SLAM'
        self.wait_entered_clock = None

        self.pending_goals = []
        self.auto_point_idx = 0
        self.point_counter = 0

        self.leg_start_pose = (0.0, 0.0, 0.0)
        self.leg_goal_pose = (0.0, 0.0, 0.0)
        self.leg_label = ''

        self.plan_astar = None
        self.plan_wavefront = None
        self.active_path_x = None
        self.active_path_y = None
        self.track_idx = 0

        # Acumuladores de métricas de execução por algoritmo
        self.exec_start_clock = None
        self.exec_prev_xy = None
        self.exec_dist_accum = 0.0
        self.exec_sq_err_sum = 0.0
        self.exec_err_count = 0
        self.exec_max_err = 0.0
        self.exec_min_lidar = 2.0
        self.exec_trace_x = []
        self.exec_trace_y = []
        self.astar_exec_result = None
        self.wavefront_exec_result = None
        self.all_comparisons = []

        self.pose = None
        self.gz_pose_received = False
        self.pose_lock = threading.Lock()

        self.scan_ranges = None
        self.scan_angle_min = -math.pi
        self.scan_angle_inc = 2.0 * math.pi / 360.0
        self.min_lidar = self.lidar_max_range
        self.u_front = self.ultra_max_range
        self.u_left = self.ultra_max_range
        self.u_right = self.ultra_max_range
        self.last_scan_integrate_ns = 0
        self.last_tf_ns = 0

        self.tf_broadcaster = TransformBroadcaster(self)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Subscrições de Sensores e Mapa
        self.gz_node = transport13.Node()
        self.gz_node.subscribe(Pose_V, f'/world/{self.world_name}/dynamic_pose/info', self.on_gz_pose_v)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/ultrasonic/front/scan', self.on_u_front, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/ultrasonic/left/scan', self.on_u_left, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/ultrasonic/right/scan', self.on_u_right, qos_profile_sensor_data)

        map_qos = QoSProfile(
            depth=5,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(OccupancyGrid, '/map', self.on_slam_map, map_qos)

        # Subscrições para Clique do Usuário na Tela
        self.create_subscription(PoseStamped, '/goal_pose', self.on_user_goal_pose, 10)
        self.create_subscription(PoseStamped, '/move_base_simple/goal', self.on_user_goal_pose, 10)
        self.create_subscription(PointStamped, '/clicked_point', self.on_user_clicked_point, 10)

        # Publicadores dedicados /parte2_jean/*
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/parte2_jean/robot_pose', 10)
        self.goal_pub = self.create_publisher(PoseStamped, '/parte2_jean/goal_pose', map_qos)
        self.ref_pub = self.create_publisher(PoseStamped, '/parte2_jean/reference_pose', 10)
        self.astar_path_pub = self.create_publisher(Path, '/parte2_jean/astar_path', map_qos)
        self.wavefront_path_pub = self.create_publisher(Path, '/parte2_jean/wavefront_path', map_qos)
        self.robot_astar_path_pub = self.create_publisher(Path, '/parte2_jean/robot_path_astar', 10)
        self.robot_wf_path_pub = self.create_publisher(Path, '/parte2_jean/robot_path_wavefront', 10)
        self.robot_path_pub = self.create_publisher(Path, '/parte2_jean/robot_path', 10)
        self.inflated_map_pub = self.create_publisher(OccupancyGrid, '/parte2_jean/inflated_map', map_qos)
        self.status_pub = self.create_publisher(String, '/parte2_jean/status', 10)
        self.point_metrics_pub = self.create_publisher(String, '/parte2_jean/point_metrics', map_qos)

        self.robot_astar_path_msg = Path()
        self.robot_astar_path_msg.header.frame_id = 'map'
        self.robot_wf_path_msg = Path()
        self.robot_wf_path_msg.header.frame_id = 'map'
        self.robot_path_msg = Path()
        self.robot_path_msg.header.frame_id = 'map'
        self.step_counter = 0

        self.dt = 0.02
        self.timer = self.create_timer(self.dt, self.control_step)
        self.get_logger().info(
            f'rm_parte2_jean iniciado! Controlador: Linearização por Ponto Deslocado '
            f'(d={self.control_point_d:.2f}m, kp={self.kp_fl:.1f}) | '
            f'LiDAR máx={self.lidar_max_range:.1f}m | Inflação C-Space={self.inflation_radius:.2f}m'
        )

    def broadcast_odom_tf(self, x: float, y: float, yaw: float, stamp, stamp_ns: int):
        if stamp_ns <= self.last_tf_ns:
            return
        self.last_tf_ns = stamp_ns
        t_msg = TransformStamped()
        t_msg.header.stamp = stamp
        t_msg.header.frame_id = 'odom'
        t_msg.child_frame_id = 'base_footprint'
        t_msg.transform.translation.x = float(x)
        t_msg.transform.translation.y = float(y)
        t_msg.transform.translation.z = 0.0
        t_msg.transform.rotation.z = math.sin(yaw * 0.5)
        t_msg.transform.rotation.w = math.cos(yaw * 0.5)
        self.tf_broadcaster.sendTransform(t_msg)

    def on_gz_pose_v(self, msg: Pose_V):
        for p in msg.pose:
            if p.name == 'rm_bot':
                qw, qx, qy, qz = p.orientation.w, p.orientation.x, p.orientation.y, p.orientation.z
                yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
                with self.pose_lock:
                    self.pose = (p.position.x, p.position.y, yaw)
                    self.gz_pose_received = True
                break

    def on_odom(self, msg: Odometry):
        if self.gz_pose_received:
            return
        p = msg.pose.pose.position
        yaw = quaternion_to_yaw(msg.pose.pose.orientation)
        with self.pose_lock:
            self.pose = (p.x, p.y, yaw)

    def on_user_goal_pose(self, msg: PoseStamped):
        gx = float(msg.pose.position.x)
        gy = float(msg.pose.position.y)
        gyaw = quaternion_to_yaw(msg.pose.orientation)
        if not (math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gyaw)):
            return
        gx = max(-4.4, min(4.4, gx))
        gy = max(-4.4, min(4.4, gy))
        label = f"Ponto Usuário ({gx:.2f}, {gy:.2f}, {math.degrees(gyaw):.0f}°)"
        self.pending_goals.append((gx, gy, gyaw, label))
        self.get_logger().info(
            f'[META RECEBIDA] Coordenadas=({gx:.2f}m, {gy:.2f}m), Orientação={math.degrees(gyaw):.1f}° '
            f'| Fila={len(self.pending_goals)}'
        )

    def on_user_clicked_point(self, msg: PointStamped):
        gx = float(msg.point.x)
        gy = float(msg.point.y)
        if not (math.isfinite(gx) and math.isfinite(gy)):
            return
        gx = max(-4.4, min(4.4, gx))
        gy = max(-4.4, min(4.4, gy))
        with self.pose_lock:
            cur = self.pose
        if cur is not None:
            gyaw = math.atan2(gy - cur[1], gx - cur[0])
        else:
            gyaw = 0.0
        label = f"Ponto Clicado ({gx:.2f}, {gy:.2f}, {math.degrees(gyaw):.0f}°)"
        self.pending_goals.append((gx, gy, gyaw, label))
        self.get_logger().info(
            f'[PONTO CLICADO] Coordenadas=({gx:.2f}m, {gy:.2f}m), Orientação={math.degrees(gyaw):.1f}°'
        )

    def on_slam_map(self, msg: OccupancyGrid):
        if self.phase != 'MAPEAMENTO_SLAM':
            return
        w = msg.info.width
        h = msg.info.height
        res = msg.info.resolution
        ox = msg.info.origin.position.x
        oy = msg.info.origin.position.y
        if w == 0 or h == 0:
            return

        tx_tf, ty_tf, yaw_tf = 0.0, 0.0, 0.0
        try:
            tf_mo = self.tf_buffer.lookup_transform('odom', msg.header.frame_id or 'map', rclpy.time.Time())
            tx_tf = float(tf_mo.transform.translation.x)
            ty_tf = float(tf_mo.transform.translation.y)
            yaw_tf = quaternion_to_yaw(tf_mo.transform.rotation)
        except Exception:
            pass
        c_tf, s_tf = math.cos(yaw_tf), math.sin(yaw_tf)

        data = np.asarray(msg.data, dtype=np.int16).reshape((h, w))
        new_occ = np.zeros_like(self.slam_toolbox_occ)
        occ_ys, occ_xs = np.where(data >= 60)
        if len(occ_ys) > 0:
            wx_m = ox + (occ_xs + 0.5) * res
            wy_m = oy + (occ_ys + 0.5) * res
            wx = c_tf * wx_m - s_tf * wy_m + tx_tf
            wy = s_tf * wx_m + c_tf * wy_m + ty_tf
            gr = np.clip(((wy - self.grid_origin_y) / self.grid_res).astype(int), 0, self.grid_h - 1)
            gc = np.clip(((wx - self.grid_origin_x) / self.grid_res).astype(int), 0, self.grid_w - 1)
            new_occ[gr, gc] = True
        self.slam_toolbox_occ = new_occ

        free_ys, free_xs = np.where((data >= 0) & (data <= 25))
        if len(free_ys) > 0:
            wx_m = ox + (free_xs + 0.5) * res
            wy_m = oy + (free_ys + 0.5) * res
            wx = c_tf * wx_m - s_tf * wy_m + tx_tf
            wy = s_tf * wx_m + c_tf * wy_m + ty_tf
            gr = np.clip(((wy - self.grid_origin_y) / self.grid_res).astype(int), 0, self.grid_h - 1)
            gc = np.clip(((wx - self.grid_origin_x) / self.grid_res).astype(int), 0, self.grid_w - 1)
            self.slam_free[gr, gc] = np.maximum(self.slam_free[gr, gc], 2)

    def integrate_local_scan(self, x: float, y: float, yaw: float):
        if self.scan_ranges is None:
            return
        raw = self.scan_ranges
        idx = np.arange(0, len(raw), 2)
        r_sub = raw[idx]
        ang_sub = yaw + self.scan_angle_min + idx * self.scan_angle_inc

        lx = x + 0.008 * math.cos(yaw)
        ly = y + 0.008 * math.sin(yaw)

        hit_mask = np.isfinite(r_sub) & (r_sub >= 0.14) & (r_sub <= self.lidar_max_range - 0.015)
        free_len = np.where(hit_mask, np.maximum(0.0, r_sub - 0.06), self.lidar_max_range - 0.08)

        for s_frac in (0.20, 0.40, 0.60, 0.80, 0.96):
            d_ray = free_len * s_frac
            fx = lx + d_ray * np.cos(ang_sub)
            fy = ly + d_ray * np.sin(ang_sub)
            gr = np.clip(((fy - self.grid_origin_y) / self.grid_res).astype(int), 0, self.grid_h - 1)
            gc = np.clip(((fx - self.grid_origin_x) / self.grid_res).astype(int), 0, self.grid_w - 1)
            self.slam_free[gr, gc] += 1

        if np.any(hit_mask):
            hx = lx + r_sub[hit_mask] * np.cos(ang_sub[hit_mask])
            hy = ly + r_sub[hit_mask] * np.sin(ang_sub[hit_mask])
            gr = np.clip(((hy - self.grid_origin_y) / self.grid_res).astype(int), 0, self.grid_h - 1)
            gc = np.clip(((hx - self.grid_origin_x) / self.grid_res).astype(int), 0, self.grid_w - 1)
            np.add.at(self.slam_hits, (gr, gc), 1)

    def current_occupancy_mask(self) -> np.ndarray:
        ratio_occ = (self.slam_hits >= 3) & (self.slam_hits * 3 >= self.slam_free)
        return self.slam_toolbox_occ | ratio_occ

    def publish_inflated_map(self, stamp):
        occ_mask = self.current_occupancy_mask()
        grid = np.full((self.grid_h, self.grid_w), -1, dtype=np.int8)
        grid[self.slam_free > 0] = 0
        grid[self.inflated_mask] = 65
        grid[occ_mask] = 100

        msg = OccupancyGrid()
        msg.header.stamp = stamp
        msg.header.frame_id = 'map'
        msg.info.resolution = self.grid_res
        msg.info.width = self.grid_w
        msg.info.height = self.grid_h
        msg.info.origin.position.x = self.grid_origin_x
        msg.info.origin.position.y = self.grid_origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = grid.flatten().tolist()
        self.inflated_map_pub.publish(msg)

    def publish_planned_paths(self, stamp):
        if self.plan_astar is not None:
            msg_a = Path()
            msg_a.header.stamp = stamp
            msg_a.header.frame_id = 'map'
            for px, py in zip(self.plan_astar['path_x'], self.plan_astar['path_y']):
                ps = PoseStamped()
                ps.header = msg_a.header
                ps.pose.position.x = float(px)
                ps.pose.position.y = float(py)
                msg_a.poses.append(ps)
            self.astar_path_pub.publish(msg_a)

        if self.plan_wavefront is not None:
            msg_w = Path()
            msg_w.header.stamp = stamp
            msg_w.header.frame_id = 'map'
            for px, py in zip(self.plan_wavefront['path_x'], self.plan_wavefront['path_y']):
                ps = PoseStamped()
                ps.header = msg_w.header
                ps.pose.position.x = float(px)
                ps.pose.position.y = float(py)
                msg_w.poses.append(ps)
            self.wavefront_path_pub.publish(msg_w)

        gx, gy, gyaw = self.leg_goal_pose
        g_msg = PoseStamped()
        g_msg.header.stamp = stamp
        g_msg.header.frame_id = 'map'
        g_msg.pose.position.x = float(gx)
        g_msg.pose.position.y = float(gy)
        g_msg.pose.orientation.z = math.sin(gyaw * 0.5)
        g_msg.pose.orientation.w = math.cos(gyaw * 0.5)
        self.goal_pub.publish(g_msg)

    def start_new_point_comparison(self, x: float, y: float, yaw: float, goal_tuple, stamp):
        gx, gy, gyaw, label = goal_tuple
        self.point_counter += 1
        self.leg_start_pose = (float(x), float(y), float(yaw))
        self.leg_goal_pose = (float(gx), float(gy), float(gyaw))
        self.leg_label = str(label)

        occ_mask = self.current_occupancy_mask()
        self.inflated_mask, self.brushfire = inflate_occupancy_grid(
            occ_mask, self.grid_res, inflation_radius=self.inflation_radius
        )
        self.publish_inflated_map(stamp)

        # Gera as DUAS trajetórias de uma vez só (A* e Wavefront)
        self.plan_astar = plan_point_to_point(
            start_xy=(x, y),
            goal_xy=(gx, gy),
            occ_mask=occ_mask,
            inflated=self.inflated_mask,
            brushfire=self.brushfire,
            origin_x=self.grid_origin_x,
            origin_y=self.grid_origin_y,
            resolution=self.grid_res,
            planner_name='astar',
            ds_resample=0.04,
        )
        self.plan_wavefront = plan_point_to_point(
            start_xy=(x, y),
            goal_xy=(gx, gy),
            occ_mask=occ_mask,
            inflated=self.inflated_mask,
            brushfire=self.brushfire,
            origin_x=self.grid_origin_x,
            origin_y=self.grid_origin_y,
            resolution=self.grid_res,
            planner_name='wavefront',
            ds_resample=0.04,
        )

        self.robot_astar_path_msg.poses.clear()
        self.robot_wf_path_msg.poses.clear()
        self.publish_planned_paths(stamp)

        self.get_logger().info(
            f'=== [PONTO #{self.point_counter}] {self.leg_label} ===\n'
            f'  Início: ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f}°) -> '
            f'Destino: ({gx:.2f}, {gy:.2f}, {math.degrees(gyaw):.0f}°)\n'
            f'  [A* Planejado]        Comprimento={self.plan_astar["length_m"]:.2f}m | '
            f'Células={self.plan_astar["expanded_cells"]} | '
            f'Tempo={self.plan_astar["plan_time_ms"]:.2f}ms | '
            f'Folga mín={self.plan_astar["min_clearance_m"]:.2f}m\n'
            f'  [Wavefront Planejado] Comprimento={self.plan_wavefront["length_m"]:.2f}m | '
            f'Células={self.plan_wavefront["expanded_cells"]} | '
            f'Tempo={self.plan_wavefront["plan_time_ms"]:.2f}ms | '
            f'Folga mín={self.plan_wavefront["min_clearance_m"]:.2f}m'
        )

        self.active_path_x = self.plan_astar['path_x']
        self.active_path_y = self.plan_astar['path_y']
        self.track_idx, self.align_target_yaw = self.prepare_polyline_start(x, y, self.active_path_x, self.active_path_y)
        self.set_phase('ALINHANDO_INICIO_ASTAR', self.get_clock().now())

    def set_phase(self, new_phase: str, now):
        self.phase = new_phase
        self.phase_enter_clock = now

    def phase_elapsed_s(self, now) -> float:
        if getattr(self, 'phase_enter_clock', None) is None:
            self.phase_enter_clock = now
            return 0.0
        return max(0.0, (now - self.phase_enter_clock).nanoseconds * 1e-9)

    def prepare_polyline_start(self, x: float, y: float, px_arr: np.ndarray, py_arr: np.ndarray):
        n_pts = len(px_arr)
        search_end = min(n_pts, 16)
        d_start = np.hypot(px_arr[:search_end] - x, py_arr[:search_end] - y)
        idx_near = int(np.argmin(d_start))
        idx_look = idx_near
        while idx_look < n_pts - 1:
            if math.hypot(float(px_arr[idx_look]) - x, float(py_arr[idx_look]) - y) >= 0.35:
                break
            idx_look += 1
        target_yaw = math.atan2(float(py_arr[idx_look]) - y, float(px_arr[idx_look]) - x)
        return idx_near, target_yaw

    def reset_exec_accumulators(self, now, x: float, y: float):
        self.exec_start_clock = now
        self.exec_prev_xy = (x, y)
        self.exec_dist_accum = 0.0
        self.exec_sq_err_sum = 0.0
        self.exec_err_count = 0
        self.exec_max_err = 0.0
        self.exec_min_lidar = self.min_lidar
        self.exec_trace_x = [round(float(x), 4)]
        self.exec_trace_y = [round(float(y), 4)]

    def update_exec_accumulators(self, x: float, y: float, err_plan: float):
        if self.exec_prev_xy is not None:
            self.exec_dist_accum += math.hypot(x - self.exec_prev_xy[0], y - self.exec_prev_xy[1])
        self.exec_prev_xy = (x, y)
        self.exec_sq_err_sum += err_plan * err_plan
        self.exec_err_count += 1
        if err_plan > self.exec_max_err:
            self.exec_max_err = err_plan
        if self.min_lidar < self.exec_min_lidar:
            self.exec_min_lidar = self.min_lidar
        if self.step_counter % 4 == 0:
            self.exec_trace_x.append(round(float(x), 4))
            self.exec_trace_y.append(round(float(y), 4))

    def snapshot_exec_metrics(self, now, x: float, y: float, yaw: float, plan_dict: dict) -> dict:
        gx, gy, gyaw = self.leg_goal_pose
        elapsed_s = max(0.01, (now - self.exec_start_clock).nanoseconds * 1e-9)
        rmse_m = math.sqrt(self.exec_sq_err_sum / max(1, self.exec_err_count))
        final_pos_err = math.hypot(gx - x, gy - y)
        final_yaw_err_deg = abs(math.degrees(wrap_angle(gyaw - yaw)))
        self.exec_trace_x.append(round(float(x), 4))
        self.exec_trace_y.append(round(float(y), 4))
        return {
            'planner': plan_dict['planner'],
            'plan_time_ms': round(plan_dict['plan_time_ms'], 3),
            'expanded_cells': int(plan_dict['expanded_cells']),
            'planned_length_m': round(plan_dict['length_m'], 4),
            'raw_length_m': round(plan_dict['raw_length_m'], 4),
            'num_turns': int(plan_dict['num_turns']),
            'plan_min_clearance_m': round(plan_dict['min_clearance_m'], 4),
            'exec_time_s': round(elapsed_s, 3),
            'exec_length_m': round(self.exec_dist_accum, 4),
            'tracking_rmse_m': round(rmse_m, 4),
            'tracking_max_err_m': round(self.exec_max_err, 4),
            'exec_min_lidar_m': round(self.exec_min_lidar, 4),
            'final_pos_err_m': round(final_pos_err, 4),
            'final_yaw_err_deg': round(final_yaw_err_deg, 2),
            'plan_x': [round(float(v), 4) for v in plan_dict['path_x'][::2]],
            'plan_y': [round(float(v), 4) for v in plan_dict['path_y'][::2]],
            'exec_x': self.exec_trace_x,
            'exec_y': self.exec_trace_y,
        }

    def follow_active_polyline(self, x: float, y: float, yaw: float, speed_limit: float, local_pts):
        """
        Rastreia a polilinha planejada (A* ou Wavefront) usando exclusivamente o
        Controlador por Linearização por Realimentação de Ponto Deslocado à distância d,
        mantendo o escudo reativo de emergência contra colisões iminentes.
        """
        reached, v, w, new_idx, ref_x, ref_y, cross_err = track_polyline_feedback_linearization(
            x=x,
            y=y,
            yaw=yaw,
            px_arr=self.active_path_x,
            py_arr=self.active_path_y,
            track_idx=self.track_idx,
            d=self.control_point_d,
            kp=self.kp_fl,
            lookahead_d=0.14,
            speed_limit=speed_limit,
            max_w=self.max_w,
        )
        self.track_idx = new_idx

        if reached:
            return True, 0.0, 0.0, ref_x, ref_y, cross_err

        # Escudo reativo de emergência apenas em proximidade extrema (< 19 cm)
        min_ultra = min(self.u_front, self.u_left, self.u_right)
        if self.min_lidar < 0.19 or min_ultra < 0.16:
            theta_des = math.atan2(ref_y - y, ref_x - x)
            v_s, w_s, _, _ = self.shield_ctrl.compute_control(
                x, y, yaw,
                ref_x, ref_y, speed_limit * math.cos(theta_des), speed_limit * math.sin(theta_des), 0.0, 0.0,
                local_pts, self.u_front, self.u_left, self.u_right,
            )
            return False, v_s, w_s, ref_x, ref_y, cross_err

        return False, v, w, ref_x, ref_y, cross_err

    def on_scan(self, msg: LaserScan):
        with self.pose_lock:
            cur_pose = self.pose
        if cur_pose is not None:
            scan_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)
            self.broadcast_odom_tf(cur_pose[0], cur_pose[1], cur_pose[2], msg.header.stamp, scan_ns)

        raw = np.asarray(msg.ranges, dtype=float)
        clamped = np.where(np.isfinite(raw) & (raw <= self.lidar_max_range), raw, np.inf)
        self.scan_ranges = clamped
        self.scan_angle_min = float(msg.angle_min)
        self.scan_angle_inc = float(msg.angle_increment)
        valid = np.isfinite(clamped) & (clamped >= 0.12)
        self.min_lidar = float(np.min(clamped[valid])) if np.any(valid) else self.lidar_max_range

    def on_u_front(self, msg: LaserScan):
        self.u_front = min_valid_range(msg, self.ultra_max_range)

    def on_u_left(self, msg: LaserScan):
        self.u_left = min_valid_range(msg, self.ultra_max_range)

    def on_u_right(self, msg: LaserScan):
        self.u_right = min_valid_range(msg, self.ultra_max_range)

    def publish_cmd(self, v: float, w: float):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(w)
        self.cmd_pub.publish(cmd)

    def control_step(self):
        with self.pose_lock:
            cur_pose = self.pose
        if cur_pose is None:
            return

        now = self.get_clock().now()
        if now.nanoseconds == 0:
            return

        x, y, yaw = cur_pose
        stamp = now.to_msg()
        self.broadcast_odom_tf(x, y, yaw, stamp, now.nanoseconds)

        pose_msg = PoseStamped()
        pose_msg.header.stamp = stamp
        pose_msg.header.frame_id = 'map'
        pose_msg.pose.position.x = x
        pose_msg.pose.position.y = y
        pose_msg.pose.orientation.z = math.sin(yaw * 0.5)
        pose_msg.pose.orientation.w = math.cos(yaw * 0.5)
        self.pose_pub.publish(pose_msg)

        self.step_counter += 1
        if self.step_counter % 8 == 0:
            self.robot_path_msg.header.stamp = stamp
            self.robot_path_msg.poses.append(pose_msg)
            if len(self.robot_path_msg.poses) > 2000:
                self.robot_path_msg.poses = self.robot_path_msg.poses[-2000:]
            self.robot_path_pub.publish(self.robot_path_msg)

        local_pts = self.explorer_ctrl.extract_local_obstacles(
            self.scan_ranges, self.scan_angle_min, self.scan_angle_inc,
            self.u_front, self.u_left, self.u_right,
        )
        min_ultra = min(self.u_front, self.u_left, self.u_right)

        # =====================================================================
        # FASE 1: MAPEAMENTO AUTOMÁTICO SLAM + RETORNO AO INÍCIO (0, 0, 0)
        # =====================================================================
        if self.phase == 'MAPEAMENTO_SLAM':
            if now.nanoseconds - self.last_scan_integrate_ns >= 100_000_000:
                self.last_scan_integrate_ns = now.nanoseconds
                self.integrate_local_scan(x, y, yaw)
            if self.step_counter % 50 == 0:
                self.inflated_mask, self.brushfire = inflate_occupancy_grid(
                    self.current_occupancy_mask(), self.grid_res, inflation_radius=self.inflation_radius
                )
                self.publish_inflated_map(stamp)

            wx_goal, wy_goal = self.explore_waypoints[self.wp_idx]
            dist_wp = math.hypot(wx_goal - x, wy_goal - y)
            tol = 0.11 if self.wp_idx == len(self.explore_waypoints) - 1 else 0.35

            if dist_wp <= tol:
                self.wp_idx += 1
                if self.wp_idx >= len(self.explore_waypoints):
                    self.publish_cmd(0.0, 0.0)
                    self.inflated_mask, self.brushfire = inflate_occupancy_grid(
                        self.current_occupancy_mask(), self.grid_res, inflation_radius=self.inflation_radius
                    )
                    self.publish_inflated_map(stamp)
                    self.set_phase('ALINHANDO_ORIGEM_SLAM', now)
                    self.get_logger().info(
                        'Mapeamento SLAM concluído e robô de volta à origem (0, 0)! Alinhando orientação inicial...'
                    )
                    return
                wx_goal, wy_goal = self.explore_waypoints[self.wp_idx]
                dist_wp = math.hypot(wx_goal - x, wy_goal - y)

            ux = (wx_goal - x) / max(1e-6, dist_wp)
            uy = (wy_goal - y) / max(1e-6, dist_wp)
            v, w, _, _ = self.explorer_ctrl.compute_control(
                x, y, yaw,
                wx_goal, wy_goal, 0.44 * ux, 0.44 * uy, 0.0, 0.0,
                local_pts, self.u_front, self.u_left, self.u_right,
            )
            self.publish_cmd(v, w)
            self.status_pub.publish(
                String(
                    data=f'SLAM|0|{wx_goal:.4f}|{wy_goal:.4f}|0.0|SLAM_AUTO|'
                         f'{self.min_lidar:.3f}|{min_ultra:.3f}|0.0'
                )
            )
            return

        if self.phase == 'ALINHANDO_ORIGEM_SLAM':
            err_yaw = wrap_angle(self.origin_pose[2] - yaw)
            if abs(err_yaw) < 0.07 or self.phase_elapsed_s(now) >= 3.2:
                self.publish_cmd(0.0, 0.0)
                self.set_phase('AGUARDANDO_PONTO', now)
                self.wait_entered_clock = now
                self.get_logger().info(
                    '>>> Robô posicionado no início (0.00, 0.00, 0.0°)! '
                    'Aguardando usuário escolher um ponto de interesse em /goal_pose (2D Goal Pose)... <<<'
                )
            else:
                self.publish_cmd(0.0, max(-1.6, min(1.6, 2.0 * err_yaw)))
            self.status_pub.publish(
                String(data=f'SLAM_ALIGN|0|0.0|0.0|0.0|ALIGN_ORIGIN|{self.min_lidar:.3f}|{min_ultra:.3f}|0.0')
            )
            return

        # =====================================================================
        # FASE 2: AGUARDANDO PONTO DE INTERESSE DO USUÁRIO
        # =====================================================================
        if self.phase == 'AGUARDANDO_PONTO':
            self.publish_cmd(0.0, 0.0)
            if self.step_counter % 100 == 0:
                self.publish_inflated_map(stamp)

            if len(self.pending_goals) > 0:
                next_goal = self.pending_goals.pop(0)
                self.start_new_point_comparison(x, y, yaw, next_goal, stamp)
                return

            if self.auto_points:
                wait_elapsed = (now - self.wait_entered_clock).nanoseconds * 1e-9 if self.wait_entered_clock else 999.0
                if wait_elapsed >= self.wait_pause_s:
                    if self.auto_point_idx < min(self.num_auto_points, len(BENCHMARK_10_POINTS)):
                        pt = BENCHMARK_10_POINTS[self.auto_point_idx]
                        self.auto_point_idx += 1
                        self.start_new_point_comparison(x, y, yaw, pt, stamp)
                        return
                    else:
                        self.status_pub.publish(
                            String(
                                data=f'CONCLUIDO|{self.point_counter}|{x:.4f}|{y:.4f}|0.0|DONE_10_POINTS|'
                                     f'{self.min_lidar:.3f}|{min_ultra:.3f}|0.0'
                            )
                        )
                        return

            self.status_pub.publish(
                String(
                    data=f'WAIT_GOAL|{self.point_counter}|{x:.4f}|{y:.4f}|0.0|AGUARDANDO_PONTO|'
                         f'{self.min_lidar:.3f}|{min_ultra:.3f}|0.0'
                )
            )
            return

        # =====================================================================
        # FASE 3: EXECUÇÃO DA TRAJETÓRIA COM A*
        # =====================================================================
        if self.phase == 'ALINHANDO_INICIO_ASTAR':
            err_yaw = wrap_angle(self.align_target_yaw - yaw)
            if abs(err_yaw) < 0.08 or self.phase_elapsed_s(now) >= 3.2:
                self.publish_cmd(0.0, 0.0)
                self.reset_exec_accumulators(now, x, y)
                self.set_phase('EXECUTANDO_ASTAR', now)
                self.get_logger().info(f'[PONTO #{self.point_counter}] Iniciando trajetória com A* (Ponto Deslocado d)...')
            else:
                self.publish_cmd(0.0, max(-1.6, min(1.6, 2.0 * err_yaw)))
            self.status_pub.publish(
                String(
                    data=f'ASTAR|{self.point_counter}|{x:.4f}|{y:.4f}|0.0|ALIGN_ASTAR|'
                         f'{self.min_lidar:.3f}|{min_ultra:.3f}|0.0'
                )
            )
            return

        if self.phase == 'EXECUTANDO_ASTAR':
            reached, v, w, cx, cy, cross_err = self.follow_active_polyline(x, y, yaw, self.max_v, local_pts)
            self.update_exec_accumulators(x, y, cross_err)
            if self.step_counter % 4 == 0:
                self.robot_astar_path_msg.header.stamp = stamp
                self.robot_astar_path_msg.poses.append(pose_msg)
                self.robot_astar_path_pub.publish(self.robot_astar_path_msg)

            if reached or self.phase_elapsed_s(now) >= 32.0:
                self.publish_cmd(0.0, 0.0)
                self.set_phase('ALINHANDO_FINAL_ASTAR', now)
                return

            self.publish_cmd(v, w)
            self.status_pub.publish(
                String(
                    data=f'ASTAR|{self.point_counter}|{cx:.4f}|{cy:.4f}|{cross_err:.4f}|EXEC_ASTAR|'
                         f'{self.min_lidar:.3f}|{min_ultra:.3f}|0.0'
                )
            )
            return

        if self.phase == 'ALINHANDO_FINAL_ASTAR':
            gyaw = self.leg_goal_pose[2]
            err_yaw = wrap_angle(gyaw - yaw)
            if abs(err_yaw) < 0.07 or self.phase_elapsed_s(now) >= 3.2:
                self.publish_cmd(0.0, 0.0)
                self.astar_exec_result = self.snapshot_exec_metrics(now, x, y, yaw, self.plan_astar)
                self.get_logger().info(
                    f'[PONTO #{self.point_counter}] A* concluído! '
                    f'Tempo={self.astar_exec_result["exec_time_s"]:.2f}s | '
                    f'Dist={self.astar_exec_result["exec_length_m"]:.2f}m | '
                    f'RMSE={self.astar_exec_result["tracking_rmse_m"]*100:.1f}cm. '
                    f'Voltando para o início da perna...'
                )
                self.active_path_x = self.plan_astar['path_x'][::-1].copy()
                self.active_path_y = self.plan_astar['path_y'][::-1].copy()
                self.track_idx, self.align_target_yaw = self.prepare_polyline_start(
                    x, y, self.active_path_x, self.active_path_y
                )
                self.set_phase('ALINHANDO_RETORNO_INICIO', now)
            else:
                self.publish_cmd(0.0, max(-1.6, min(1.6, 2.0 * err_yaw)))
            self.status_pub.publish(
                String(
                    data=f'ASTAR|{self.point_counter}|{self.leg_goal_pose[0]:.4f}|{self.leg_goal_pose[1]:.4f}|'
                         f'0.0|GOAL_ALIGN_ASTAR|{self.min_lidar:.3f}|{min_ultra:.3f}|0.0'
                )
            )
            return

        # =====================================================================
        # FASE 4: RETORNO AO INÍCIO PARA EXECUTAR O WAVEFRONT
        # =====================================================================
        if self.phase == 'ALINHANDO_RETORNO_INICIO':
            err_yaw = wrap_angle(self.align_target_yaw - yaw)
            if abs(err_yaw) < 0.09 or self.phase_elapsed_s(now) >= 3.2:
                self.publish_cmd(0.0, 0.0)
                self.set_phase('RETORNANDO_INICIO', now)
            else:
                self.publish_cmd(0.0, max(-1.6, min(1.6, 2.0 * err_yaw)))
            self.status_pub.publish(
                String(
                    data=f'RETURN|{self.point_counter}|{self.leg_start_pose[0]:.4f}|{self.leg_start_pose[1]:.4f}|'
                         f'0.0|ALIGN_RETURN|{self.min_lidar:.3f}|{min_ultra:.3f}|0.0'
                )
            )
            return

        if self.phase == 'RETORNANDO_INICIO':
            reached, v, w, cx, cy, cross_err = self.follow_active_polyline(x, y, yaw, self.return_v, local_pts)
            if reached or self.phase_elapsed_s(now) >= 32.0:
                self.publish_cmd(0.0, 0.0)
                self.active_path_x = self.plan_wavefront['path_x']
                self.active_path_y = self.plan_wavefront['path_y']
                self.track_idx, self.align_target_yaw = self.prepare_polyline_start(
                    x, y, self.active_path_x, self.active_path_y
                )
                self.set_phase('ALINHANDO_INICIO_WAVEFRONT', now)
                self.get_logger().info(
                    f'[PONTO #{self.point_counter}] Retorno ao início concluído! '
                    f'Iniciando trajetória com WAVEFRONT (Ponto Deslocado d)...'
                )
                return

            self.publish_cmd(v, w)
            self.status_pub.publish(
                String(
                    data=f'RETURN|{self.point_counter}|{cx:.4f}|{cy:.4f}|{cross_err:.4f}|RETURNING_START|'
                         f'{self.min_lidar:.3f}|{min_ultra:.3f}|0.0'
                )
            )
            return

        # =====================================================================
        # FASE 5: EXECUÇÃO DA TRAJETÓRIA COM WAVEFRONT
        # =====================================================================
        if self.phase == 'ALINHANDO_INICIO_WAVEFRONT':
            err_yaw = wrap_angle(self.align_target_yaw - yaw)
            if abs(err_yaw) < 0.08 or self.phase_elapsed_s(now) >= 3.2:
                self.publish_cmd(0.0, 0.0)
                self.reset_exec_accumulators(now, x, y)
                self.set_phase('EXECUTANDO_WAVEFRONT', now)
            else:
                self.publish_cmd(0.0, max(-1.6, min(1.6, 2.0 * err_yaw)))
            self.status_pub.publish(
                String(
                    data=f'WAVEFRONT|{self.point_counter}|{x:.4f}|{y:.4f}|0.0|ALIGN_WAVEFRONT|'
                         f'{self.min_lidar:.3f}|{min_ultra:.3f}|0.0'
                )
            )
            return

        if self.phase == 'EXECUTANDO_WAVEFRONT':
            reached, v, w, cx, cy, cross_err = self.follow_active_polyline(x, y, yaw, self.max_v, local_pts)
            self.update_exec_accumulators(x, y, cross_err)
            if self.step_counter % 4 == 0:
                self.robot_wf_path_msg.header.stamp = stamp
                self.robot_wf_path_msg.poses.append(pose_msg)
                self.robot_wf_path_pub.publish(self.robot_wf_path_msg)

            if reached or self.phase_elapsed_s(now) >= 32.0:
                self.publish_cmd(0.0, 0.0)
                self.set_phase('ALINHANDO_FINAL_WAVEFRONT', now)
                return

            self.publish_cmd(v, w)
            self.status_pub.publish(
                String(
                    data=f'WAVEFRONT|{self.point_counter}|{cx:.4f}|{cy:.4f}|{cross_err:.4f}|EXEC_WAVEFRONT|'
                         f'{self.min_lidar:.3f}|{min_ultra:.3f}|0.0'
                )
            )
            return

        if self.phase == 'ALINHANDO_FINAL_WAVEFRONT':
            gyaw = self.leg_goal_pose[2]
            err_yaw = wrap_angle(gyaw - yaw)
            if abs(err_yaw) < 0.07 or self.phase_elapsed_s(now) >= 3.2:
                self.publish_cmd(0.0, 0.0)
                self.wavefront_exec_result = self.snapshot_exec_metrics(now, x, y, yaw, self.plan_wavefront)

                comp_entry = {
                    'point_id': self.point_counter,
                    'label': self.leg_label,
                    'start_pose': [round(v, 4) for v in self.leg_start_pose],
                    'goal_pose': [round(v, 4) for v in self.leg_goal_pose],
                    'astar': self.astar_exec_result,
                    'wavefront': self.wavefront_exec_result,
                }
                self.all_comparisons.append(comp_entry)
                payload = {
                    'total_completed': len(self.all_comparisons),
                    'latest': comp_entry,
                    'history': self.all_comparisons,
                }
                self.point_metrics_pub.publish(String(data=json.dumps(payload)))

                self.get_logger().info(
                    f'[PONTO #{self.point_counter}] WAVEFRONT concluído! '
                    f'Tempo={self.wavefront_exec_result["exec_time_s"]:.2f}s | '
                    f'Dist={self.wavefront_exec_result["exec_length_m"]:.2f}m | '
                    f'RMSE={self.wavefront_exec_result["tracking_rmse_m"]*100:.1f}cm.\n'
                    f'>>> Comparação do Ponto #{self.point_counter} finalizada! '
                    f'Robô parado aguardando o próximo ponto de interesse... <<<'
                )
                self.wait_entered_clock = now
                self.set_phase('AGUARDANDO_PONTO', now)
            else:
                self.publish_cmd(0.0, max(-1.6, min(1.6, 2.0 * err_yaw)))
            self.status_pub.publish(
                String(
                    data=f'WAVEFRONT|{self.point_counter}|{self.leg_goal_pose[0]:.4f}|{self.leg_goal_pose[1]:.4f}|'
                         f'0.0|GOAL_ALIGN_WAVEFRONT|{self.min_lidar:.3f}|{min_ultra:.3f}|0.0'
                )
            )
            return


def main(args=None):
    rclpy.init(args=args)
    node = Parte2JeanMissionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, Exception):
        pass
    finally:
        try:
            if rclpy.ok():
                node.publish_cmd(0.0, 0.0)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
