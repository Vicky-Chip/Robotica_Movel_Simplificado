#!/usr/bin/env python3
"""
Interface Gráfica Interativa 2D (click_goal_gui) para rm_parte2_jean:
- Exibe o mapa SLAM inflado (/parte2_jean/inflated_map), a pose atual do robô,
  e as DUAS trajetórias geradas simultaneamente:
    * A* (Azul)
    * Wavefront (Vermelho/Laranja)
- Controlador de seguimento: Linearização por Realimentação de Ponto Deslocado d.
- Permite ao usuário CLICAR E ARRASTAR na tela para indicar (x, y) e orientação yaw
  publicando em `/goal_pose`.
"""

import math
import threading
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from std_msgs.msg import String


SLAM_CMAP = ListedColormap(['#dfe3e8', '#ffffff', '#ffb499', '#222629'])
SLAM_NORM = BoundaryNorm([-2.0, -0.5, 30.0, 85.0, 110.0], SLAM_CMAP.N)


class ClickGoalGuiNode(Node):
    def __init__(self):
        super().__init__('click_goal_gui_jean')
        self.goal_pub = self.create_publisher(PoseStamped, '/goal_pose', 10)

        self.grid_img = np.full((220, 220), -1, dtype=np.int8)
        self.extent = [-5.5, 5.5, -5.5, 5.5]
        self.robot_pose = (0.0, 0.0, 0.0)
        self.goal_pose = None
        self.astar_xy = ([], [])
        self.wf_xy = ([], [])
        self.exec_astar_xy = ([], [])
        self.exec_wf_xy = ([], [])
        self.status_str = 'Inicializando...'
        self.lock = threading.Lock()

        map_qos = QoSProfile(
            depth=5,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.create_subscription(OccupancyGrid, '/parte2_jean/inflated_map', self.on_map, map_qos)
        self.create_subscription(PoseStamped, '/parte2_jean/robot_pose', self.on_pose, 10)
        self.create_subscription(PoseStamped, '/parte2_jean/goal_pose', self.on_goal_echo, map_qos)
        self.create_subscription(Path, '/parte2_jean/astar_path', self.on_astar_path, map_qos)
        self.create_subscription(Path, '/parte2_jean/wavefront_path', self.on_wf_path, map_qos)
        self.create_subscription(Path, '/parte2_jean/robot_path_astar', self.on_exec_astar, 10)
        self.create_subscription(Path, '/parte2_jean/robot_path_wavefront', self.on_exec_wf, 10)
        self.create_subscription(String, '/parte2_jean/status', self.on_status, 10)

    def on_map(self, msg: OccupancyGrid):
        w, h, res = msg.info.width, msg.info.height, msg.info.resolution
        ox, oy = msg.info.origin.position.x, msg.info.origin.position.y
        if w > 0 and h > 0:
            with self.lock:
                self.grid_img = np.asarray(msg.data, dtype=np.int8).reshape((h, w)).copy()
                self.extent = [ox, ox + w * res, oy, oy + h * res]

    def on_pose(self, msg: PoseStamped):
        q = msg.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self.lock:
            self.robot_pose = (msg.pose.position.x, msg.pose.position.y, yaw)

    def on_goal_echo(self, msg: PoseStamped):
        q = msg.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self.lock:
            self.goal_pose = (msg.pose.position.x, msg.pose.position.y, yaw)

    def on_astar_path(self, msg: Path):
        xs = [p.pose.position.x for p in msg.poses]
        ys = [p.pose.position.y for p in msg.poses]
        with self.lock:
            self.astar_xy = (xs, ys)

    def on_wf_path(self, msg: Path):
        xs = [p.pose.position.x for p in msg.poses]
        ys = [p.pose.position.y for p in msg.poses]
        with self.lock:
            self.wf_xy = (xs, ys)

    def on_exec_astar(self, msg: Path):
        xs = [p.pose.position.x for p in msg.poses]
        ys = [p.pose.position.y for p in msg.poses]
        with self.lock:
            self.exec_astar_xy = (xs, ys)

    def on_exec_wf(self, msg: Path):
        xs = [p.pose.position.x for p in msg.poses]
        ys = [p.pose.position.y for p in msg.poses]
        with self.lock:
            self.exec_wf_xy = (xs, ys)

    def on_status(self, msg: String):
        parts = msg.data.split('|')
        if len(parts) >= 6:
            with self.lock:
                self.status_str = f"Fase: {parts[5]} | Ponto #{parts[1]}"

    def send_goal(self, x: float, y: float, yaw: float):
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.orientation.z = math.sin(yaw * 0.5)
        msg.pose.orientation.w = math.cos(yaw * 0.5)
        self.goal_pub.publish(msg)
        self.get_logger().info(f'Meta enviada pelo clique na tela: ({x:.2f}, {y:.2f}, yaw={math.degrees(yaw):.1f}°)')


def main(args=None):
    rclpy.init(args=args)
    node = ClickGoalGuiNode()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    fig, ax = plt.subplots(figsize=(8.5, 8.5))
    fig.canvas.manager.set_window_title('rm_parte2_jean — Clique e Arraste para Indicar Ponto e Orientação')

    click_start = [None]

    def on_press(event):
        if event.inaxes == ax and event.xdata is not None and event.ydata is not None:
            click_start[0] = (float(event.xdata), float(event.ydata))

    def on_release(event):
        if click_start[0] is None:
            return
        x0, y0 = click_start[0]
        click_start[0] = None
        if event.inaxes == ax and event.xdata is not None and event.ydata is not None:
            x1, y1 = float(event.xdata), float(event.ydata)
            if math.hypot(x1 - x0, y1 - y0) > 0.08:
                yaw = math.atan2(y1 - y0, x1 - x0)
            else:
                with node.lock:
                    rx, ry, _ = node.robot_pose
                yaw = math.atan2(y0 - ry, x0 - rx)
            node.send_goal(x0, y0, yaw)

    fig.canvas.mpl_connect('button_press_event', on_press)
    fig.canvas.mpl_connect('button_release_event', on_release)

    try:
        while plt.fignum_exists(fig.number) and rclpy.ok():
            with node.lock:
                grid = node.grid_img.copy()
                ext = list(node.extent)
                rx, ry, ryaw = node.robot_pose
                gpose = node.goal_pose
                ax_x, ax_y = node.astar_xy
                wf_x, wf_y = node.wf_xy
                eax, eay = node.exec_astar_xy
                ewx, ewy = node.exec_wf_xy
                st = node.status_str

            ax.clear()
            ax.imshow(grid, origin='lower', extent=ext, cmap=SLAM_CMAP, norm=SLAM_NORM, zorder=1)
            if ax_x:
                ax.plot(ax_x, ax_y, '--', color='#0055cc', lw=2.2, label='Planejado A*', zorder=5)
            if wf_x:
                ax.plot(wf_x, wf_y, '--', color='#d90429', lw=2.2, label='Planejado Wavefront', zorder=5)
            if eax:
                ax.plot(eax, eay, '-', color='#00b4d8', lw=2.0, label='Executado A*', zorder=6)
            if ewx:
                ax.plot(ewx, ewy, '-', color='#ff9f1c', lw=2.0, label='Executado Wavefront', zorder=6)

            ax.plot(rx, ry, 'o', color='#111111', ms=8, zorder=8)
            ax.arrow(rx, ry, 0.35 * math.cos(ryaw), 0.35 * math.sin(ryaw),
                     head_width=0.16, head_length=0.16, fc='#111111', ec='#111111', zorder=9)

            if gpose is not None:
                gx, gy, gyaw = gpose
                ax.plot(gx, gy, '*', color='#2b9348', ms=13, zorder=8, label='Ponto de Interesse')
                ax.arrow(gx, gy, 0.42 * math.cos(gyaw), 0.42 * math.sin(gyaw),
                         head_width=0.18, head_length=0.18, fc='#2b9348', ec='#2b9348', zorder=9)

            ax.set_xlim(-5.1, 5.1)
            ax.set_ylim(-5.1, 5.1)
            ax.set_aspect('equal')
            ax.grid(True, linestyle=':', alpha=0.45)
            ax.set_title(
                f'rm_parte2_jean (Linearização Ponto Deslocado d) — Clique e Arraste\n{st}',
                fontsize=10.5, fontweight='bold'
            )
            ax.set_xlabel('X [m]')
            ax.set_ylabel('Y [m]')
            ax.legend(loc='upper right', fontsize=8.5)
            plt.pause(0.15)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
