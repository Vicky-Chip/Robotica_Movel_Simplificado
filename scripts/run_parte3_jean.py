#!/usr/bin/env python3
"""
Orquestrador, Avaliador e Gravador de rm_parte3_jean (Parte III — Ambiente Desconhecido):
Executa 3 ensaios distintos de navegação autônoma até metas definidas em ambientes
inicialmente desconhecidos (LiDAR 2,0 m tratado como nuvem de pontos + Clustering +
Corredores Polares TangentBug/Wall-Following + Linearização por Ponto Deslocado d = 0,15 m):

  - Ensaio 1 (Cenário A — 6 Obstáculos Variados):      (-4,0, -3,8) -> ( 3,8,  3,8)
  - Ensaio 2 (Cenário A — Novo Início e Nova Meta):    ( 3,8, -3,5) -> (-3,8,  3,6)
  - Ensaio 3 (Cenário B — Nova Disposição com U-Trap): (-3,8,  0,0) -> ( 3,8,  0,0)

Exporta automaticamente:
  * /home/victorya/robotica_wsV13/parte3_jean_ensaios_percursos.png
  * /home/victorya/robotica_wsV13/parte3_jean_nuvem_bruta_vs_processada.png
  * /home/victorya/robotica_wsV13/simulacao_parte3_jean.mp4
  * /home/victorya/robotica_wsV13/parte3_jean_metricas.json
  * /home/victorya/robotica_wsV13/telemetry_parte3_jean.npz
  * /home/victorya/robotica_wsV13/gz_log_parte3_jean_ensaio{1,2,3}/state.tlog
"""

import argparse
import json
import math
import os
import pickle
import shutil
import signal
import sqlite3
import subprocess
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

os.environ.setdefault('ROS_DOMAIN_ID', '88')
os.environ.pop('ROS_LOCALHOST_ONLY', None)
os.environ.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE', 'LOCALHOST')
os.environ.setdefault('GZ_IP', '127.0.0.1')
os.environ.setdefault('IGN_IP', '127.0.0.1')

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist
from ros_gz_interfaces.msg import Contacts
from std_msgs.msg import String

from recording_utils import export_gazebo_playback_log


WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACT_DIR = os.path.join(WORKSPACE_DIR, 'resultados', 'gerados')
os.makedirs(ARTIFACT_DIR, exist_ok=True)

TRIALS = [
    {
        'id': 1,
        'title': 'Ensaio 1 — Cenário A (Diagonal SO → NE)',
        'short': 'E1: Cenário A\n(-4,-3.8)→(3.8,3.8)',
        'scenario': 'A',
        'spawn_x': -4.0, 'spawn_y': -3.8, 'spawn_yaw': 0.7854,
        'goal_x': 3.8, 'goal_y': 3.8,
        'max_sim_time': 85.0,
    },
    {
        'id': 2,
        'title': 'Ensaio 2 — Cenário A (Novo Início/Meta SE → NO)',
        'short': 'E2: Cenário A\n(3.8,-3.5)→(-3.8,3.6)',
        'scenario': 'A',
        'spawn_x': 3.8, 'spawn_y': -3.5, 'spawn_yaw': 2.3562,
        'goal_x': -3.8, 'goal_y': 3.6,
        'max_sim_time': 85.0,
    },
    {
        'id': 3,
        'title': 'Ensaio 3 — Cenário B (Nova Disposição: Armadilha em U)',
        'short': 'E3: Cenário B (U-Trap)\n(-3.8,0)→(3.8,0)',
        'scenario': 'B',
        'spawn_x': -3.8, 'spawn_y': 0.0, 'spawn_yaw': 0.0,
        'goal_x': 3.8, 'goal_y': 0.0,
        'max_sim_time': 115.0,
    },
]


def rotated_rect_corners(cx: float, cy: float, sx: float, sy: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    local = np.array([
        [-sx * 0.5, -sy * 0.5],
        [ sx * 0.5, -sy * 0.5],
        [ sx * 0.5,  sy * 0.5],
        [-sx * 0.5,  sy * 0.5],
    ])
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.array([cx, cy])


def draw_scenario_obstacles(ax, scenario: str, alpha: float = 0.28):
    """Desenha contorno real dos obstáculos APENAS para avaliação visual pós-ensaio (Item 5.2.4)."""
    kw = dict(edgecolor='#222222', lw=1.1, alpha=alpha, zorder=3)
    if scenario == 'A':
        ax.add_patch(Circle((0.0, 3.0), 0.30, facecolor='#2e73c6', **kw))
        ax.add_patch(Polygon(rotated_rect_corners(-3.0, 0.0, 0.50, 0.50, 0.0), closed=True, facecolor='#e67326', **kw))
        ax.add_patch(Polygon(rotated_rect_corners(1.40, -2.20, 0.82, 0.22, 0.60), closed=True, facecolor='#d12e38', **kw))
        ax.add_patch(Polygon(rotated_rect_corners(-1.50, -1.80, 0.48, 0.48, math.pi / 4.0), closed=True, facecolor='#e0ad1f', **kw))
        ax.add_patch(Circle((1.80, 2.40), 0.35, facecolor='#9447c2', **kw))
        cyaw, syaw = math.cos(-0.35), math.sin(-0.35)
        c1x = -1.80 + 0.0 * cyaw - 0.16 * syaw
        c1y =  1.80 + 0.0 * syaw + 0.16 * cyaw
        c2x = -1.80 - 0.19 * cyaw + 0.03 * syaw
        c2y =  1.80 - 0.19 * syaw - 0.03 * cyaw
        ax.add_patch(Polygon(rotated_rect_corners(c1x, c1y, 0.56, 0.18, -0.35), closed=True, facecolor='#29a86b', **kw))
        ax.add_patch(Polygon(rotated_rect_corners(c2x, c2y, 0.18, 0.56, -0.35), closed=True, facecolor='#29a86b', **kw))
    else:
        # Cenário B: Armadilha côncava em U + 4 obstáculos extras
        ax.add_patch(Polygon(rotated_rect_corners(0.70, 0.0, 0.22, 2.40, 0.0), closed=True, facecolor='#d12e38', **kw))
        ax.add_patch(Polygon(rotated_rect_corners(-0.10, 1.10, 1.60, 0.22, 0.0), closed=True, facecolor='#d12e38', **kw))
        ax.add_patch(Polygon(rotated_rect_corners(-0.10, -1.10, 1.60, 0.22, 0.0), closed=True, facecolor='#d12e38', **kw))
        ax.add_patch(Circle((-2.0, 2.2), 0.34, facecolor='#2e73c6', **kw))
        ax.add_patch(Polygon(rotated_rect_corners(-2.0, -2.2, 0.55, 0.55, 0.0), closed=True, facecolor='#e67326', **kw))
        ax.add_patch(Polygon(rotated_rect_corners(2.25, 0.75, 0.24, 1.25, 0.25), closed=True, facecolor='#29a86b', **kw))
        ax.add_patch(Circle((2.1, -2.0), 0.35, facecolor='#9447c2', **kw))


class TrialLogger(Node):
    def __init__(self, trial_id: int, goal_x: float, goal_y: float):
        super().__init__(f'parte3_jean_logger_{trial_id}')
        self.goal_x = float(goal_x)
        self.goal_y = float(goal_y)
        self.t = []
        self.x = []
        self.y = []
        self.yaw = []
        self.dist_goal = []
        self.mode_code = []  # 0=LIVRE_FL, 1=CONTORNO_OBSTACULO, 2=REFLEXO_EMERGENCIA
        self.min_lidar = []
        self.min_ultra = []
        self.n_clusters = []
        self.n_pts = []
        self.cmd_v = []
        self.cmd_w = []

        self.world_cloud_x = []
        self.world_cloud_y = []
        self.snapshots = []  # lista de (sim_t, dbg_dict)

        self.start_sim = None
        self.cur_dist_goal = 0.0
        self.cur_mode = 'LIVRE_FL'
        self.cur_min_lidar = 2.0
        self.cur_min_ultra = 1.5
        self.cur_n_clusters = 0
        self.cur_n_pts = 0
        self.cur_v = 0.0
        self.cur_w = 0.0
        self.finished = False
        self.contact_count = 0

        self.create_subscription(PoseStamped, '/parte3_jean/robot_pose', self.on_pose, 10)
        self.create_subscription(String, '/parte3_jean/status', self.on_status, 10)
        self.create_subscription(String, '/parte3_jean/perception_debug', self.on_debug, 10)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd, 10)
        self.create_subscription(Contacts, '/rm_bot/contacts', self.on_contacts, 10)

    def on_status(self, msg: String):
        parts = msg.data.strip().split('|')
        if len(parts) >= 9:
            if parts[0] == 'CONCLUIDO':
                self.finished = True
            self.cur_dist_goal = float(parts[3])
            self.cur_mode = parts[4]
            self.cur_min_lidar = float(parts[5])
            self.cur_min_ultra = float(parts[6])
            self.cur_n_clusters = int(parts[7])
            self.cur_n_pts = int(parts[8])

    def on_debug(self, msg: String):
        try:
            dbg = json.loads(msg.data)
        except Exception:
            return
        sim_t = self.t[-1] if self.t else 0.0
        pw = dbg.get('pts_world', [])
        if pw:
            # Subamostra leve para manter nuvem global percebida nítida e rápida
            for pt in pw[::2]:
                self.world_cloud_x.append(pt[0])
                self.world_cloud_y.append(pt[1])
        self.snapshots.append((sim_t, dbg))

    def on_cmd(self, msg: Twist):
        self.cur_v = float(msg.linear.x)
        self.cur_w = float(msg.angular.z)

    def on_contacts(self, msg: Contacts):
        for c in msg.contacts:
            n1 = c.collision1.name.lower()
            n2 = c.collision2.name.lower()
            if 'ground' in n1 or 'ground' in n2 or 'plane' in n1 or 'plane' in n2:
                continue
            if 'rm_bot' in n1 or 'rm_bot' in n2:
                self.contact_count += 1

    def on_pose(self, msg: PoseStamped):
        sec = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if sec <= 0.0:
            return
        if self.start_sim is None:
            self.start_sim = sec
        sim_t = sec - self.start_sim

        px = msg.pose.position.x
        py = msg.pose.position.y
        q = msg.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        dist_g = math.hypot(self.goal_x - px, self.goal_y - py)

        mcode = 0 if self.cur_mode == 'LIVRE_FL' else (1 if self.cur_mode == 'CONTORNO_OBSTACULO' else 2)

        self.t.append(sim_t)
        self.x.append(px)
        self.y.append(py)
        self.yaw.append(yaw)
        self.dist_goal.append(dist_g)
        self.mode_code.append(mcode)
        self.min_lidar.append(self.cur_min_lidar)
        self.min_ultra.append(self.cur_min_ultra)
        self.n_clusters.append(self.cur_n_clusters)
        self.n_pts.append(self.cur_n_pts)
        self.cmd_v.append(self.cur_v)
        self.cmd_w.append(self.cur_w)


def kill_stale():
    pats = ['[g]z sim', '[r]m_parte3', '[r]m_parte2', '[r]m_parte1', '[p]arameter_bridge', '[r]obot_state_publisher']
    for pat in pats:
        subprocess.run(['pkill', '-9', '-f', pat], stderr=subprocess.DEVNULL)
    time.sleep(1.2)


def run_single_trial(trial: dict) -> dict:
    tid = trial['id']
    scen = trial['scenario']
    record_dir = f'{WORKSPACE_DIR}/gz_log_parte3_jean_ensaio{tid}'
    os.makedirs(record_dir, exist_ok=True)

    print("\n" + "=" * 92)
    print(f"🚀 INICIANDO {trial['title']} (Ambiente 100% Desconhecido)")
    print(f"   Cenário {scen} | Início=({trial['spawn_x']:.1f}, {trial['spawn_y']:.1f}) -> Meta=({trial['goal_x']:.1f}, {trial['goal_y']:.1f})")
    print("=" * 92, flush=True)

    kill_stale()

    src_world = (
        f'{WORKSPACE_DIR}/src/rm_parte3_jean/worlds/'
        f'arena_parte3_cenario_{scen}.sdf'
    )
    fast_dir = f'{ARTIFACT_DIR}/scratch'
    os.makedirs(fast_dir, exist_ok=True)
    fast_sdf = os.path.join(fast_dir, f'arena_parte3_jean_fast_{scen}.sdf')
    with open(src_world, 'r', encoding='utf-8') as f_in:
        sdf_txt = f_in.read().replace(
            '<real_time_factor>1.0</real_time_factor>',
            '<real_time_factor>3.0</real_time_factor>',
        )
    with open(fast_sdf, 'w', encoding='utf-8') as f_out:
        f_out.write(sdf_txt)

    env = os.environ.copy()
    env['GTK_PATH'] = ''
    env['GTK_MODULES'] = ''

    cmd = [
        'bash', '-c',
        'source /opt/ros/jazzy/setup.bash && '
        f'source {WORKSPACE_DIR}/setup_env.sh && '
        f'ros2 launch rm_parte3_jean parte3_jean.launch.py scenario:={scen} world:={fast_sdf} '
        f'headless:=true rviz:=false record:=true record_path:={record_dir} '
        f'spawn_x:={trial["spawn_x"]} spawn_y:={trial["spawn_y"]} spawn_yaw:={trial["spawn_yaw"]} '
        f'goal_x:={trial["goal_x"]} goal_y:={trial["goal_y"]}'
    ]

    rclpy.init()
    logger = TrialLogger(tid, trial['goal_x'], trial['goal_y'])
    p_sim = subprocess.Popen(cmd, env=env, preexec_fn=os.setsid)

    try:
        start_w = time.monotonic()
        last_print = -10.0
        while rclpy.ok() and p_sim.poll() is None:
            rclpy.spin_once(logger, timeout_sec=0.01)
            sim_t = logger.t[-1] if logger.t else 0.0
            if logger.t and sim_t - last_print >= 10.0:
                last_print = sim_t
                print(
                    f"  [Ensaio {tid} | t_sim={sim_t:5.1f}s] Modo={logger.cur_mode:<18s} | "
                    f"Dist meta={logger.dist_goal[-1]:.2f}m | LiDAR mín={logger.min_lidar[-1]:.2f}m | "
                    f"Clusters={logger.n_clusters[-1]} ({logger.n_pts[-1]} pts) | Colisões={logger.contact_count}",
                    flush=True,
                )
            if logger.finished or sim_t >= trial['max_sim_time'] or (time.monotonic() - start_w) > 480.0:
                break
    finally:
        if p_sim.poll() is None:
            try:
                os.killpg(os.getpgid(p_sim.pid), signal.SIGTERM)
                time.sleep(1.5)
                if p_sim.poll() is None:
                    os.killpg(os.getpgid(p_sim.pid), signal.SIGKILL)
            except Exception:
                pass
        kill_stale()

    t = np.array(logger.t)
    x = np.array(logger.x)
    y = np.array(logger.y)
    yaw = np.array(logger.yaw)
    mcode = np.array(logger.mode_code)
    mlidar = np.array(logger.min_lidar)
    multra = np.array(logger.min_ultra)
    dgoal = np.array(logger.dist_goal)
    cv = np.array(logger.cmd_v)
    cw = np.array(logger.cmd_w)

    path_len = float(np.sum(np.hypot(np.diff(x), np.diff(y)))) if len(x) > 1 else 0.0
    straight_len = math.hypot(trial['goal_x'] - trial['spawn_x'], trial['goal_y'] - trial['spawn_y'])
    final_dist = float(math.hypot(trial['goal_x'] - x[-1], trial['goal_y'] - y[-1])) if len(x) else 999.0
    success = bool(logger.finished or final_dist <= 0.22)
    min_obs_lidar = float(np.min(mlidar)) if len(mlidar) else 2.0
    min_obs_ultra = float(np.min(multra)) if len(multra) else 1.5
    contour_pct = float(np.mean(mcode >= 1)) * 100.0 if len(mcode) else 0.0

    # Exporta playback 3D Gazebo
    tlog_path = f'{record_dir}/state.tlog'
    if len(t) > 5:
        export_gazebo_playback_log(db_path=tlog_path, t=logger.t, x=logger.x, y=logger.y, yaw=logger.yaw, step_stride=2)
        try:
            import gz.msgs10.stringmsg_pb2 as smsg_pb2
            conn = sqlite3.connect(tlog_path, isolation_level=None)
            row = conn.execute('SELECT id, message FROM messages WHERE topic_id=1').fetchone()
            if row:
                sm = smsg_pb2.StringMsg()
                sm.ParseFromString(row[1])
                sm.data = (
                    sm.data
                    .replace('<real_time_factor>3</real_time_factor>', '<real_time_factor>1.0</real_time_factor>')
                    .replace('<real_time_factor>3.0</real_time_factor>', '<real_time_factor>1.0</real_time_factor>')
                )
                conn.execute('UPDATE messages SET message=? WHERE id=?', (sm.SerializeToString(), row[0]))
            conn.execute('VACUUM')
            conn.close()
        except Exception:
            pass

    # Seleciona o snapshot mais rico durante desvio (maior nº de pontos + clusters em modo CONTORNO)
    best_snap = None
    best_score = -1.0
    for st, dbg in logger.snapshots:
        n_cl = len(dbg.get('clusters', []))
        n_pt = len(dbg.get('pts_body', []))
        in_c = 1.0 if dbg.get('mode') == 'CONTORNO_OBSTACULO' else 0.2
        sc = in_c * (n_pt + 25 * n_cl)
        if sc > best_score and n_cl >= 1 and n_pt >= 20:
            best_score = sc
            best_snap = (st, dbg)
    if best_snap is None and logger.snapshots:
        best_snap = logger.snapshots[len(logger.snapshots) // 2]

    metrics = {
        'trial_id': tid,
        'title': trial['title'],
        'scenario': scen,
        'start_xy': [trial['spawn_x'], trial['spawn_y']],
        'goal_xy': [trial['goal_x'], trial['goal_y']],
        'success': success,
        'nav_time_s': round(float(t[-1]), 2) if len(t) else 0.0,
        'path_length_m': round(path_len, 3),
        'straight_line_m': round(straight_len, 3),
        'detour_ratio': round(path_len / max(1e-6, straight_len), 3),
        'final_dist_to_goal_m': round(final_dist, 4),
        'min_lidar_dist_m': round(min_obs_lidar, 4),
        'min_ultra_dist_m': round(min_obs_ultra, 4),
        'contour_time_pct': round(contour_pct, 2),
        'collisions': int(logger.contact_count),
        'max_clusters_seen': int(np.max(logger.n_clusters)) if logger.n_clusters else 0,
        'perceived_cloud_points_accum': len(logger.world_cloud_x),
        'tlog_path': tlog_path,
    }

    print(
        f"  ✔ [Ensaio {tid} FINALIZADO] Sucesso={success} | Tempo={metrics['nav_time_s']:.1f}s | "
        f"Comprimento={metrics['path_length_m']:.2f}m (reta={straight_len:.2f}m) | "
        f"Dist. mín LiDAR={min_obs_lidar:.2f}m | Colisões={logger.contact_count}",
        flush=True,
    )

    result = {
        'trial': trial,
        'metrics': metrics,
        't': t, 'x': x, 'y': y, 'yaw': yaw,
        'mode_code': mcode, 'min_lidar': mlidar, 'min_ultra': multra,
        'dist_goal': dgoal, 'cmd_v': cv, 'cmd_w': cw,
        'world_cloud_x': np.array(logger.world_cloud_x, dtype=float),
        'world_cloud_y': np.array(logger.world_cloud_y, dtype=float),
        'snapshots': logger.snapshots,
        'best_snapshot': best_snap,
    }

    logger.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    return result


def generate_trials_paths_plot(results: list, out_png: str, artifact_png: str):
    fig, axes = plt.subplots(2, 2, figsize=(19.0, 14.5))
    fig.suptitle(
        'rm_parte3_jean — Navegação Autônoma em Ambientes Desconhecidos (3 Ensaios Distintos)\n'
        'LiDAR 2,0 m (Nuvem de Pontos PointCloud2 + Clustering + Corredores Polares TangentBug) + Controlador Ponto Deslocado d = 0,15 m',
        fontsize=13.5, fontweight='bold'
    )

    coords = [(0, 0), (0, 1), (1, 0)]
    for res, (ri, ci) in zip(results, coords):
        ax = axes[ri, ci]
        tr = res['trial']
        m = res['metrics']
        x, y, mc = res['x'], res['y'], res['mode_code']
        wx, wy = res['world_cloud_x'], res['world_cloud_y']

        ax.plot([-4.9, 4.9, 4.9, -4.9, -4.9], [-4.9, -4.9, 4.9, 4.9, -4.9], 'k-', lw=2.2)
        draw_scenario_obstacles(ax, tr['scenario'], alpha=0.24)

        # Nuvem de pontos percebida pelo LiDAR acumulada durante o ensaio
        if len(wx) > 0:
            step = max(1, len(wx) // 5000)
            ax.scatter(wx[::step], wy[::step], c='#1d3557', s=2.2, alpha=0.55, zorder=4, label='Nuvem LiDAR Percebida (2,0 m)')

        # Linha reta ideal início -> meta
        ax.plot([tr['spawn_x'], tr['goal_x']], [tr['spawn_y'], tr['goal_y']], 'k:', lw=1.3, alpha=0.55, label='Linha Reta Início→Meta')

        # Percurso executado colorido por modo
        x_free = np.where(mc == 0, x, np.nan)
        y_free = np.where(mc == 0, y, np.nan)
        x_cont = np.where(mc >= 1, x, np.nan)
        y_cont = np.where(mc >= 1, y, np.nan)
        ax.plot(x, y, color='#8ecae6', lw=1.2, alpha=0.5, zorder=5)
        ax.plot(x_free, y_free, color='#0055cc', lw=2.5, zorder=6, label='Modo Livre (Linearização d)')
        ax.plot(x_cont, y_cont, color='#e63946', lw=2.6, zorder=7, label='Contorno Reativo (Nuvem + M⁻¹)')

        ax.scatter([tr['spawn_x']], [tr['spawn_y']], c='gold', edgecolors='black', s=95, marker='o', zorder=9, label='Início')
        ax.scatter([tr['goal_x']], [tr['goal_y']], c='#2b9348', edgecolors='black', s=130, marker='*', zorder=10, label='Meta')

        status_txt = 'SUCESSO' if m['success'] else 'FALHA'
        ax.set_title(
            f"{tr['title']} — [{status_txt}]\n"
            f"t = {m['nav_time_s']:.1f} s | L = {m['path_length_m']:.2f} m (reta {m['straight_line_m']:.2f} m) | "
            f"Dist. mín LiDAR = {m['min_lidar_dist_m']:.2f} m | Colisões = {m['collisions']}",
            fontweight='bold', fontsize=10.0
        )
        ax.set_xlim(-5.2, 5.2)
        ax.set_ylim(-5.2, 5.2)
        ax.set_aspect('equal')
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.legend(loc='lower right', fontsize=7.6)
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')

    # Painel [1, 1]: Comparativo quantitativo dos 3 ensaios (Item 5.2.6)
    ax4 = axes[1, 1]
    labels = [r['trial']['short'] for r in results]
    ks = np.arange(len(results))
    w = 0.24
    l_exec = [r['metrics']['path_length_m'] for r in results]
    l_str = [r['metrics']['straight_line_m'] for r in results]
    t_nav = [r['metrics']['nav_time_s'] for r in results]
    d_min = [r['metrics']['min_lidar_dist_m'] for r in results]
    cols = [r['metrics']['collisions'] for r in results]

    b1 = ax4.bar(ks - w, l_str, w, color='#adb5bd', label='Distância em Linha Reta [m]')
    b2 = ax4.bar(ks, l_exec, w, color='#0055cc', label='Comprimento Percorrido [m]')
    ax4_r = ax4.twinx()
    b3 = ax4_r.bar(ks + w, t_nav, w, color='#f77f00', alpha=0.88, label='Tempo de Navegação [s]')
    ax4_r.plot(ks, [d * 25.0 for d in d_min], 'o--', color='#16a085', lw=2.2, ms=8, zorder=10, label='Dist. Mín. LiDAR (×25 para escala)')

    for bar, val in zip(b1, l_str):
        ax4.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f'{val:.2f}m', ha='center', va='bottom', fontsize=8.0, color='#495057', fontweight='bold')
    for bar, val in zip(b2, l_exec):
        ax4.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f'{val:.2f}m', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#003d99')
    for bar, val in zip(b3, t_nav):
        ax4_r.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f'{val:.1f}s', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#b35900')
    for idx_k, (dm, c_n) in enumerate(zip(d_min, cols)):
        ax4_r.text(
            idx_k, dm * 25.0 - 2.3, f'd_mín={dm:.2f}m\ncol={c_n}',
            ha='center', va='top', fontsize=8.0, fontweight='bold', color='#0e6251', zorder=12,
            bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#16a085', alpha=0.93),
        )

    ax4.set_xticks(ks)
    ax4.set_xticklabels(labels, fontsize=9.2, fontweight='bold')
    ax4.set_ylabel('Distância [m]', color='#0055cc', fontweight='bold')
    ax4_r.set_ylabel('Tempo de Navegação [s]', color='#b35900', fontweight='bold')
    ax4.set_ylim(0, max(l_exec) * 1.32)
    ax4_r.set_ylim(0, max(t_nav) * 1.32)
    ax4.set_title(
        f'Comparativo Quantitativo dos 3 Ensaios (Seção 5.2.6)\n'
        f'Taxa de Sucesso: {sum(r["metrics"]["success"] for r in results)}/{len(results)} | Colisões Totais: {sum(cols)}',
        fontweight='bold', fontsize=10.8
    )
    ax4.grid(True, linestyle=':', alpha=0.55)
    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc='upper left', fontsize=8.2)

    plt.tight_layout()
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    try:
        shutil.copy(out_png, artifact_png)
    except Exception:
        pass
    print(f'[OK] Painel dos 3 ensaios salvo em: {out_png}', flush=True)


def generate_raw_vs_processed_plot(results: list, out_png: str, artifact_png: str):
    """
    Visualização OBRIGATÓRIA da Seção 5.2.2: Dados Brutos do LiDAR vs Nuvem Processada
    (Filtrada + Agrupamento Euclidiano em Clusters + Histograma Polar de Corredores).
    Mostra 2 instantes reais de desvio: Cenário A (Ensaio 1 ou 2) e Cenário B (Armadilha em U).
    """
    chosen = []
    # Melhor snapshot do Cenário A (entre Ensaio 1 e 2) + snapshot do Cenário B (Ensaio 3)
    best_a = None
    for r in results[:2]:
        if r['best_snapshot'] is not None:
            if best_a is None or len(r['best_snapshot'][1].get('pts_body', [])) > len(best_a[1]['best_snapshot'][1].get('pts_body', [])):
                best_a = (r['trial']['title'], r)
    if best_a is not None:
        chosen.append((best_a[0], best_a[1]['best_snapshot']))
    if len(results) >= 3 and results[2]['best_snapshot'] is not None:
        chosen.append((results[2]['trial']['title'], results[2]['best_snapshot']))

    if not chosen:
        return

    n_rows = len(chosen)
    fig = plt.figure(figsize=(19.5, 6.4 * n_rows))
    fig.suptitle(
        'rm_parte3_jean — Visualização dos Dados Brutos do LiDAR vs Nuvem de Pontos Processada (Item 5.2.2)\n'
        'Filtragem de Inválidos/Outliers → Projeção Cartesiana → Clustering Euclidiano → Corredores Polares + Inversão M(θ)⁻¹',
        fontsize=13.5, fontweight='bold', y=0.985
    )

    cluster_palette = ['#e63946', '#1d3557', '#2a9d8f', '#f77f00', '#7209b7', '#3a86ff', '#bc6c25', '#0081a7']

    for r_idx, (title, (sim_t, dbg)) in enumerate(chosen):
        raw_r = np.array(dbg['raw_ranges'], dtype=float)
        a_min = float(dbg['angle_min'])
        a_inc = float(dbg['angle_inc'])
        angles = a_min + np.arange(len(raw_r)) * a_inc

        # Coluna 1: Dados BRUTOS do LaserScan (feixes válidos na janela [0,12; 1,99] m + fora da faixa / inf)
        ax1 = fig.add_subplot(n_rows, 3, r_idx * 3 + 1)
        valid_r = (raw_r >= 0.12) & (raw_r <= 1.99)
        out_r = ~valid_r
        if np.any(out_r):
            ix = 2.0 * np.cos(angles[out_r])
            iy = 2.0 * np.sin(angles[out_r])
            for px_i, py_i in zip(ix[::6], iy[::6]):
                ax1.plot([0.0, px_i], [0.0, py_i], '-', color='#d9dee3', lw=0.6, zorder=1)
            ax1.scatter(ix, iy, c='#adb5bd', s=9, alpha=0.65, zorder=2, label=f'Sem retorno / fora faixa ({int(np.sum(out_r))} feixes)')
        if np.any(valid_r):
            vx = raw_r[valid_r] * np.cos(angles[valid_r])
            vy = raw_r[valid_r] * np.sin(angles[valid_r])
            for px_v, py_v in zip(vx[::4], vy[::4]):
                ax1.plot([0.0, px_v], [0.0, py_v], '-', color='#ffb4a2', lw=0.65, alpha=0.65, zorder=2)
            ax1.scatter(vx, vy, c='#d62728', s=14, zorder=4, label=f'Retornos brutos válidos ({int(np.sum(valid_r))} feixes)')
        ax1.add_patch(Circle((0.0, 0.0), 2.0, fill=False, edgecolor='navy', linestyle='--', lw=1.2, label='Alcance máx. LiDAR (2,0 m)'))
        ax1.add_patch(Circle((0.0, 0.0), 0.12, fill=False, edgecolor='black', linestyle=':', lw=1.0, label='Zona cega r_mín (0,12 m)'))
        ax1.scatter([0.0], [0.0], c='black', s=55, marker='^', zorder=6)
        ax1.set_title(
            f'{title} (t = {sim_t:.1f} s)\n1. Dados BRUTOS /scan ({len(raw_r)} feixes | invál={dbg["n_invalid"]}, fora faixa={int(np.sum(out_r))})',
            fontweight='bold', fontsize=9.8
        )
        ax1.set_xlim(-2.25, 2.25)
        ax1.set_ylim(-2.25, 2.25)
        ax1.set_aspect('equal')
        ax1.grid(True, linestyle=':', alpha=0.5)
        ax1.legend(loc='lower right', fontsize=7.4)
        ax1.set_xlabel('x_lidar [m]')
        ax1.set_ylabel('y_lidar [m]')

        # Coluna 2: Nuvem de Pontos PROCESSADA e Segmentada em Clusters (base_link)
        ax2 = fig.add_subplot(n_rows, 3, r_idx * 3 + 2)
        pts_b = np.array(dbg['pts_body'], dtype=float)
        lbls = np.array(dbg['labels'], dtype=int)
        clusters = dbg['clusters']

        ax2.add_patch(Circle((0.0, 0.0), 0.35, facecolor='#ffd166', edgecolor='#e76f51', lw=1.4, alpha=0.28, label='Raio segurança R_seg = 0,35 m'))
        ax2.add_patch(Circle((0.0, 0.0), 2.0, fill=False, edgecolor='gray', linestyle='--', lw=1.0))

        if len(pts_b) > 0:
            noise_m = lbls < 0
            if np.any(noise_m):
                ax2.scatter(pts_b[noise_m, 0], pts_b[noise_m, 1], c='gray', s=14, marker='x', label='Pontos isolados')
            for cl in clusters:
                cid = cl['id']
                col = cluster_palette[cid % len(cluster_palette)]
                cm = lbls == cid
                ax2.scatter(pts_b[cm, 0], pts_b[cm, 1], c=col, s=22, zorder=5, label=f'Cluster #{cid+1} ({cl["count"]} pts, d={cl["min_dist"]:.2f}m)')
                cx, cy = cl['centroid_xy']
                ax2.scatter([cx], [cy], c=col, edgecolors='black', s=65, marker='D', zorder=7)
                ax2.add_patch(Circle((cx, cy), cl['radius'], fill=False, edgecolor=col, linestyle='--', lw=1.3, alpha=0.8))

            # Vetor até ponto mais próximo
            if clusters:
                cl0 = clusters[0]
                qx, qy = cl0['closest_xy']
                ax2.plot([0.0, qx], [0.0, qy], 'k--', lw=1.6, zorder=8)

        # Mostra ponto deslocado P_d em (+0.15, 0) no frame base_link
        ax2.scatter([0.0], [0.0], c='black', s=60, marker='o', zorder=9)
        ax2.scatter([0.15], [0.0], c='crimson', edgecolors='black', s=55, marker='s', zorder=10, label='Ponto deslocado P_d (d=0,15 m)')
        ax2.arrow(0.0, 0.0, 0.35, 0.0, head_width=0.09, head_length=0.09, fc='black', ec='black', zorder=9)
        ax2.set_title(
            f'2. Nuvem PROCESSADA PointCloud2 (base_link)\n'
            f'{len(pts_b)} pts filtrados (outliers remov={dbg["n_outliers"]}) → {len(clusters)} Cluster(s)',
            fontweight='bold', fontsize=9.8
        )
        ax2.set_xlim(-2.25, 2.25)
        ax2.set_ylim(-2.25, 2.25)
        ax2.set_aspect('equal')
        ax2.grid(True, linestyle=':', alpha=0.5)
        ax2.legend(loc='lower right', fontsize=7.0)
        ax2.set_xlabel('x_body [m]')
        ax2.set_ylabel('y_body [m]')

        # Coluna 3: Diagrama Polar de Corredores Livres (72 direções) + Direção Escolhida
        ax3 = fig.add_subplot(n_rows, 3, r_idx * 3 + 3, projection='polar')
        cands = np.linspace(-math.pi, math.pi, len(dbg['clearances']), endpoint=False)
        clears = np.array(dbg['clearances'], dtype=float)
        c_plot = np.append(cands, cands[0])
        r_plot = np.append(clears, clears[0])
        ax3.fill(c_plot, r_plot, color='#4cc9f0', alpha=0.35)
        ax3.plot(c_plot, r_plot, color='#0077b6', lw=1.8, label='Folga livre do corredor [m]')
        ax3.plot(c_plot, np.full_like(c_plot, 0.42), 'r:', lw=1.2, label='Limiar mínimo seguro (0,42 m)')

        ag = float(dbg['alpha_goal'])
        ca = float(dbg['chosen_angle'])
        ag_deg = int(round(math.degrees(ag)))
        ca_deg = int(round(math.degrees(ca)))
        ag_str = '0°' if ag_deg == 0 else f'{ag_deg:+d}°'
        ca_str = '0°' if ca_deg == 0 else f'{ca_deg:+d}°'
        ax3.annotate('', xy=(ag, 1.85), xytext=(0.0, 0.0),
                     arrowprops=dict(arrowstyle='->', color='#2b9348', lw=2.4))
        ax3.plot([ag], [1.85], '*', color='#2b9348', ms=11, label=f'Direção da Meta ({ag_str})')
        ax3.annotate('', xy=(ca, 1.65), xytext=(0.0, 0.0),
                     arrowprops=dict(arrowstyle='->', color='#d90429', lw=2.8))
        ax3.plot([ca], [1.65], 'o', color='#d90429', ms=7, label=f'Corredor Escolhido φ* ({ca_str})')

        v_disp = 0.0 if abs(float(dbg['v'])) < 0.005 else float(dbg['v'])
        w_disp = 0.0 if abs(float(dbg['w'])) < 0.005 else float(dbg['w'])
        ax3.set_ylim(0.0, 2.15)
        ax3.set_rticks([0.5, 1.0, 1.5, 2.0])
        ax3.set_rlabel_position(67.5)
        ax3.set_title(
            f'3. Decisão Polar + Inversão M(θ)⁻¹\n'
            f'Modo: {dbg["mode"]} | v = {v_disp:+.2f} m/s, ω = {w_disp:+.2f} rad/s',
            fontweight='bold', fontsize=9.8, pad=14
        )
        ax3.legend(loc='lower right', bbox_to_anchor=(1.22, -0.14), fontsize=7.4)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    plt.savefig(out_png, dpi=200, bbox_inches='tight')
    plt.close(fig)
    try:
        shutil.copy(out_png, artifact_png)
    except Exception:
        pass
    print(f'[OK] Visualização obrigatória Bruto vs Processado salva em: {out_png}', flush=True)


def generate_parte3_jean_video(results: list, out_mp4: str, artifact_mp4: str, frames_per_trial: int = 180, fps: int = 30):
    fig = plt.figure(figsize=(13.2, 7.4), dpi=100)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], left=0.06, right=0.97, top=0.86, bottom=0.10, wspace=0.18)
    ax_map = fig.add_subplot(gs[0, 0])
    ax_tel = fig.add_subplot(gs[0, 1])

    fig.canvas.draw()
    w_px, h_px = fig.canvas.get_width_height()

    ffmpeg_cmd = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgba',
        '-s', f'{w_px}x{h_px}', '-r', str(fps), '-i', '-',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-preset', 'fast', '-crf', '22', out_mp4,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for res in results:
        t = res['t']
        if len(t) < 2:
            continue
        tr = res['trial']
        m = res['metrics']
        x, y, yaw = res['x'], res['y'], res['yaw']
        mlidar = res['min_lidar']
        dgoal = res['dist_goal']
        mc = res['mode_code']
        snaps = res['snapshots']
        snap_ts = np.array([s[0] for s in snaps]) if snaps else np.array([0.0])

        indices = np.linspace(0, len(t) - 1, frames_per_trial, dtype=int)
        acc_wx, acc_wy = [], []
        last_snap_pos = -1

        for idx in indices:
            sim_t = float(t[idx])
            rx, ry, ryaw = float(x[idx]), float(y[idx]), float(yaw[idx])

            if snaps:
                spos = int(np.searchsorted(snap_ts, sim_t, side='right')) - 1
                spos = max(0, min(len(snaps) - 1, spos))
                for k_s in range(last_snap_pos + 1, spos + 1):
                    pw = snaps[k_s][1].get('pts_world', [])
                    for pt in pw[::3]:
                        acc_wx.append(pt[0])
                        acc_wy.append(pt[1])
                last_snap_pos = spos
                cur_pw = snaps[spos][1].get('pts_world', [])
            else:
                cur_pw = []

            ax_map.clear()
            ax_tel.clear()
            fig.suptitle(
                f'rm_parte3_jean — {tr["title"]} | Ambiente Desconhecido (Nuvem LiDAR 2,0 m + M(θ)⁻¹)',
                fontsize=11.4, fontweight='bold', y=0.96
            )

            ax_map.plot([-4.9, 4.9, 4.9, -4.9, -4.9], [-4.9, -4.9, 4.9, 4.9, -4.9], 'k-', lw=2.2)
            draw_scenario_obstacles(ax_map, tr['scenario'], alpha=0.18)

            if acc_wx:
                ax_map.scatter(acc_wx[-4000:], acc_wy[-4000:], c='#33415c', s=2.2, alpha=0.5, zorder=3, label='Nuvem Percebida (Acumulada)')
            if cur_pw:
                cpw = np.asarray(cur_pw)
                ax_map.scatter(cpw[:, 0], cpw[:, 1], c='#ff006e', s=12, zorder=6, label='Nuvem LiDAR Instantânea')

            col_cir = '#ff7f0e' if mc[idx] >= 1 else '#00bfff'
            ax_map.add_patch(Circle((rx, ry), 2.0, facecolor=col_cir, edgecolor='#0077be', linestyle='--', lw=1.2, alpha=0.12, zorder=2))
            ax_map.plot(x[:idx + 1], y[:idx + 1], '-', color='#0055cc', lw=2.3, zorder=5, label='Percurso Executado')
            ax_map.scatter([tr['spawn_x']], [tr['spawn_y']], c='gold', edgecolors='black', s=80, zorder=8)
            ax_map.scatter([tr['goal_x']], [tr['goal_y']], c='#2b9348', edgecolors='black', s=120, marker='*', zorder=9, label='Meta')
            ax_map.plot([rx], [ry], 'o', color='crimson', markeredgecolor='black', ms=9, zorder=10)
            ax_map.plot([rx, rx + 0.45 * math.cos(ryaw)], [ry, ry + 0.45 * math.sin(ryaw)], '-', color='crimson', lw=2.4, zorder=10)

            mode_str = 'LIVRE (Linearização d)' if mc[idx] == 0 else ('CONTORNO (Nuvem + M⁻¹)' if mc[idx] == 1 else 'REFLEXO EMERGÊNCIA')
            ax_map.text(
                -4.75, 3.75,
                f't_sim = {sim_t:5.1f} s | Modo: {mode_str}\n'
                f'Dist. Meta = {dgoal[idx]:.2f} m | LiDAR mín = {mlidar[idx]:.2f} m | Colisões = {m["collisions"]}',
                fontsize=8.2, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.92), zorder=15
            )
            ax_map.set_title('Navegação Reativa + Nuvem de Pontos Percebida', fontweight='bold', fontsize=10.2)
            ax_map.set_xlim(-5.2, 5.2)
            ax_map.set_ylim(-5.2, 5.2)
            ax_map.set_aspect('equal')
            ax_map.grid(True, linestyle=':', alpha=0.45)
            ax_map.legend(loc='lower right', fontsize=7.2)
            ax_map.set_xlabel('X [m]')
            ax_map.set_ylabel('Y [m]')

            ax_tel.set_title('Distância à Meta e Distância Mínima na Nuvem LiDAR [m]', fontweight='bold', fontsize=10.2)
            ax_tel.plot(t[:idx + 1], dgoal[:idx + 1], color='#0055cc', lw=2.0, label='Distância à Meta [m]')
            ax_tel.plot(t[:idx + 1], mlidar[:idx + 1], color='#e63946', lw=1.7, label='Distância Mínima LiDAR [m]')
            ax_tel.axhline(2.0, color='navy', linestyle='--', lw=1.1, label='Alcance LiDAR (2,0 m)')
            ax_tel.axhline(0.35, color='#ff7f50', linestyle=':', lw=1.2, label='Raio Segurança (0,35 m)')
            ax_tel.set_xlim(0.0, float(t[-1]))
            ax_tel.set_ylim(0.0, max(2.3, float(np.max(dgoal)) * 1.08))
            ax_tel.grid(True, linestyle=':', alpha=0.55)
            ax_tel.legend(loc='upper right', fontsize=8.0)
            ax_tel.set_xlabel('Tempo Simulado [s]')
            ax_tel.set_ylabel('Metros [m]')

            fig.canvas.draw()
            proc.stdin.write(fig.canvas.buffer_rgba().tobytes())

    proc.stdin.close()
    proc.wait(timeout=45)
    plt.close(fig)
    try:
        shutil.copy(out_mp4, artifact_mp4)
    except Exception:
        pass
    print(f'[OK] Vídeo MP4 dos 3 ensaios salvo em: {out_mp4}', flush=True)


def main():
    parser = argparse.ArgumentParser(description='Orquestrador dos 3 Ensaios de rm_parte3_jean')
    parser.add_argument('--trials', type=str, default='1,2,3', help='IDs dos ensaios separados por vírgula')
    parser.add_argument('--replot-only', action='store_true', help='Regenera gráficos e vídeo a partir do cache em scratch/')
    args = parser.parse_args()

    cache_pkl = f'{ARTIFACT_DIR}/scratch/parte3_jean_results.pkl'
    os.makedirs(os.path.dirname(cache_pkl), exist_ok=True)

    if args.replot_only and os.path.exists(cache_pkl):
        with open(cache_pkl, 'rb') as pf:
            results = pickle.load(pf)
        print(f'[OK] Carregado cache de {len(results)} ensaios de: {cache_pkl}', flush=True)
    else:
        wanted = {int(s.strip()) for s in args.trials.split(',') if s.strip()}
        selected = [tr for tr in TRIALS if tr['id'] in wanted]

        results = []
        for tr in selected:
            results.append(run_single_trial(tr))

        with open(cache_pkl, 'wb') as pf:
            pickle.dump(results, pf)

        all_metrics = [r['metrics'] for r in results]
        json_ws = f'{WORKSPACE_DIR}/parte3_jean_metricas.json'
        with open(json_ws, 'w', encoding='utf-8') as jf:
            json.dump(all_metrics, jf, indent=2, ensure_ascii=False)
        try:
            shutil.copy(json_ws, f'{ARTIFACT_DIR}/parte3_jean_metricas.json')
        except Exception:
            pass
        print(f'\n[OK] Métricas consolidadas salvas em: {json_ws}', flush=True)
        print(json.dumps(all_metrics, indent=2, ensure_ascii=False), flush=True)

        # Salva telemetria NPZ
        npz_payload = {'metrics_json': np.array([json.dumps(all_metrics)])}
        for r in results:
            tid = r['trial']['id']
            npz_payload[f't_{tid}'] = r['t']
            npz_payload[f'x_{tid}'] = r['x']
            npz_payload[f'y_{tid}'] = r['y']
            npz_payload[f'yaw_{tid}'] = r['yaw']
            npz_payload[f'mode_{tid}'] = r['mode_code']
            npz_payload[f'min_lidar_{tid}'] = r['min_lidar']
            npz_payload[f'dist_goal_{tid}'] = r['dist_goal']
            npz_payload[f'cmd_v_{tid}'] = r['cmd_v']
            npz_payload[f'cmd_w_{tid}'] = r['cmd_w']
        np.savez_compressed(f'{WORKSPACE_DIR}/telemetry_parte3_jean.npz', **npz_payload)

    generate_trials_paths_plot(
        results,
        f'{WORKSPACE_DIR}/parte3_jean_ensaios_percursos.png',
        f'{ARTIFACT_DIR}/parte3_jean_ensaios_percursos.png',
    )
    generate_raw_vs_processed_plot(
        results,
        f'{WORKSPACE_DIR}/parte3_jean_nuvem_bruta_vs_processada.png',
        f'{ARTIFACT_DIR}/parte3_jean_nuvem_bruta_vs_processada.png',
    )
    generate_parte3_jean_video(
        results,
        f'{WORKSPACE_DIR}/simulacao_parte3_jean.mp4',
        f'{ARTIFACT_DIR}/simulacao_parte3_jean.mp4',
    )


if __name__ == '__main__':
    main()
