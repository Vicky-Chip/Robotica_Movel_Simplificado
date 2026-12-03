#!/usr/bin/env python3
"""
Controlador Reativo Sem Mapa (rm_parte3):
- NÃO possui mapa, NÃO usa SLAM e NÃO conhece coordenadas de nenhum obstáculo.
- Utiliza EXCLUSIVAMENTE:
    1) Leituras instantâneas do LiDAR 2D limitadas estritamente a 2,0 metros;
    2) Leituras instantâneas dos 3 sensores ultrassônicos frontais/diagonais (front, left, right);
    3) Pose do robô (x, y, yaw) e a referência analítica da trajetória (x_r, y_r, vx_r, vy_r, ax_r, ay_r).
- Quando o caminho até a referência está livre nos sensores, opera com o mesmo controlador
  proporcional cinemático simples em malha fechada (kx, ky, ktheta).
- Quando o LiDAR (<= 2,0 m) ou o Ultrassom detecta um obstáculo bloqueando a trajetória ou próximo
  ao chassi, desvia reativamente pelo corredor polar livre mais seguro mantendo consistência de lado.
"""

import math
import numpy as np


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class ReactiveSensorController:
    def __init__(
        self,
        lidar_max_range: float = 2.0,
        ultrasonic_max_range: float = 1.5,
        safe_radius: float = 0.34,
        kx: float = 1.4,
        ky: float = 4.0,
        ktheta: float = 2.6,
        max_v: float = 0.55,
        max_w: float = 2.40,
    ):
        self.lidar_max_range = float(lidar_max_range)
        self.ultrasonic_max_range = float(ultrasonic_max_range)
        self.safe_radius = float(safe_radius)
        self.kx = float(kx)
        self.ky = float(ky)
        self.ktheta = float(ktheta)
        self.max_v = float(max_v)
        self.max_w = float(max_w)

        # Candidatos de direção no referencial local do robô [-pi, pi)
        self.num_dirs = 72
        self.candidate_angles = np.linspace(-math.pi, math.pi, self.num_dirs, endpoint=False)
        self.cos_cand = np.cos(self.candidate_angles)
        self.sin_cand = np.sin(self.candidate_angles)

        # Memória curta de histerese (+1 = contornar pela esquerda, -1 = pela direita, 0 = livre)
        self.bypass_side = 0
        self.avoid_hold_steps = 0

    def extract_local_obstacles(
        self,
        scan_ranges,
        angle_min: float,
        angle_increment: float,
        u_front: float,
        u_left: float,
        u_right: float,
    ):
        """
        Constrói a nuvem local 2D (px, py) no referencial do robô usando APENAS:
        - Feixes do LiDAR com distância válida <= 2,0 m;
        - Os 3 sensores ultrassônicos montados na dianteira do robô.
        """
        pts_x = []
        pts_y = []

        if scan_ranges is not None and len(scan_ranges) > 0:
            r_arr = np.asarray(scan_ranges, dtype=float)
            angles = angle_min + np.arange(len(r_arr), dtype=float) * angle_increment
            # Limite estrito de 2,0 m no LiDAR
            valid = np.isfinite(r_arr) & (r_arr >= 0.12) & (r_arr <= self.lidar_max_range - 0.01)
            if np.any(valid):
                rv = r_arr[valid]
                av = angles[valid]
                # Offset do lidar_link no base_link: x = +0.008m
                pts_x.extend((0.008 + rv * np.cos(av)).tolist())
                pts_y.extend((rv * np.sin(av)).tolist())

        # Fusão direta dos 3 sensores ultrassônicos (montados na frente do chassi)
        if math.isfinite(u_front) and 0.02 <= u_front < self.ultrasonic_max_range - 0.02:
            for ang in (-0.08, 0.0, 0.08):
                pts_x.append(0.157 + u_front * math.cos(ang))
                pts_y.append(0.000 + u_front * math.sin(ang))

        if math.isfinite(u_left) and 0.02 <= u_left < self.ultrasonic_max_range - 0.02:
            base_ang = math.pi / 4.0
            for da in (-0.08, 0.0, 0.08):
                ang = base_ang + da
                pts_x.append(0.141 + u_left * math.cos(ang))
                pts_y.append(0.059 + u_left * math.sin(ang))

        if math.isfinite(u_right) and 0.02 <= u_right < self.ultrasonic_max_range - 0.02:
            base_ang = -math.pi / 4.0
            for da in (-0.08, 0.0, 0.08):
                ang = base_ang + da
                pts_x.append(0.141 + u_right * math.cos(ang))
                pts_y.append(-0.059 + u_right * math.sin(ang))

        if not pts_x:
            return np.empty((0, 2), dtype=float)
        return np.column_stack((pts_x, pts_y))

    def corridor_clearances(self, local_pts: np.ndarray, radius: float = None) -> np.ndarray:
        """
        Para cada direção candidata phi_k no referencial do robô, calcula a distância livre
        máxima (até 2,0 m) de um corredor de largura 2*radius sem tocar em nenhum ponto detectado.
        """
        max_r = self.lidar_max_range
        if len(local_pts) == 0:
            return np.full(self.num_dirs, max_r, dtype=float)

        rad = self.safe_radius if radius is None else radius
        px = local_pts[:, 0][:, None]  # (N, 1)
        py = local_pts[:, 1][:, None]  # (N, 1)

        # Projeção longitudinal s e afastamento lateral |l| para todas as 72 direções
        s = px * self.cos_cand[None, :] + py * self.sin_cand[None, :]
        lat = np.abs(-px * self.sin_cand[None, :] + py * self.cos_cand[None, :])

        blocking = (s > -0.04) & (lat < rad)
        pen = np.sqrt(np.maximum(0.0, rad * rad - np.minimum(lat, rad) ** 2))
        d_hit = np.where(blocking, np.maximum(0.0, s - pen), max_r)
        return np.min(d_hit, axis=0)

    def single_ray_clearance(self, local_pts: np.ndarray, angle_local: float, radius: float = None) -> float:
        max_r = self.lidar_max_range
        if len(local_pts) == 0:
            return max_r
        rad = self.safe_radius if radius is None else radius
        c = math.cos(angle_local)
        s_ang = math.sin(angle_local)
        proj = local_pts[:, 0] * c + local_pts[:, 1] * s_ang
        lat = np.abs(-local_pts[:, 0] * s_ang + local_pts[:, 1] * c)
        mask = (proj > -0.04) & (lat < rad)
        if not np.any(mask):
            return max_r
        pen = np.sqrt(np.maximum(0.0, rad * rad - lat[mask] ** 2))
        return float(np.min(np.maximum(0.0, proj[mask] - pen)))

    def go_to_point_reactive(
        self,
        x: float,
        y: float,
        yaw: float,
        x_goal: float,
        y_goal: float,
        yaw_goal: float,
        local_pts: np.ndarray,
        u_front: float,
        u_left: float,
        u_right: float,
    ):
        dx = x_goal - x
        dy = y_goal - y
        dist = math.hypot(dx, dy)
        if dist <= 0.12:
            err_yaw = wrap_angle(yaw_goal - yaw)
            w = max(-1.8, min(1.8, 2.0 * err_yaw))
            return 0.0, w, abs(err_yaw) < 0.08, 'ALINHANDO'

        v, w, _, mode = self.compute_control(
            x, y, yaw,
            x_goal, y_goal,
            0.30 * (dx / dist), 0.30 * (dy / dist), 0.0, 0.0,
            local_pts, u_front, u_left, u_right,
            lookahead_points=None,
        )
        return v, w, False, mode

    def compute_control(
        self,
        x: float,
        y: float,
        yaw: float,
        x_r: float,
        y_r: float,
        vx_r: float,
        vy_r: float,
        ax_r: float,
        ay_r: float,
        local_pts: np.ndarray,
        u_front: float,
        u_left: float,
        u_right: float,
        lookahead_points=None,
    ):
        """
        Retorna (v, w, pos_error, modo_str).
        modo_str in {'NOMINAL', 'DESVIO_LIDAR', 'REFLEXO_ULTRASSOM'}.
        """
        pos_error = math.hypot(x_r - x, y_r - y)

        # Distância mínima detectada pelos sensores ao centro do robô
        if len(local_pts) > 0:
            dists = np.hypot(local_pts[:, 0], local_pts[:, 1])
            min_obs_dist = float(np.min(dists))
            min_idx = int(np.argmin(dists))
            obs_angle_local = math.atan2(float(local_pts[min_idx, 1]), float(local_pts[min_idx, 0]))
        else:
            min_obs_dist = self.lidar_max_range
            obs_angle_local = 0.0

        # 1) Reflexo imediato de proteção caso um obstáculo entre na zona crítica frontal (Ultrassom/LiDAR)
        front_lidar = self.single_ray_clearance(local_pts, 0.0, radius=0.22)
        if (math.isfinite(u_front) and u_front < 0.22) or front_lidar < 0.14:
            turn_dir = self.bypass_side if self.bypass_side != 0 else (
                1 if (not math.isfinite(u_left) or u_left >= u_right) else -1
            )
            self.bypass_side = turn_dir
            self.avoid_hold_steps = 18
            return -0.06, float(1.75 * turn_dir), pos_error, 'REFLEXO_ULTRASSOM'

        # 2) Seleção de alvo guiado apenas pelos pontos visíveis nos sensores (<= 2,0 m):
        #    Se a referência atual (x_r, y_r) cair exatamente sobre uma superfície vista pelo LiDAR,
        #    mira num ponto adiante da própria curva analítica que esteja fora da superfície detectada.
        tx, ty = x_r, y_r
        if len(local_pts) > 0 and lookahead_points:
            cos_y = math.cos(yaw)
            sin_y = math.sin(yaw)
            world_pts_x = x + local_pts[:, 0] * cos_y - local_pts[:, 1] * sin_y
            world_pts_y = y + local_pts[:, 0] * sin_y + local_pts[:, 1] * cos_y

            d_ref_to_scan = float(np.min(np.hypot(world_pts_x - tx, world_pts_y - ty)))
            if d_ref_to_scan < 0.48:
                for lx, ly in lookahead_points:
                    if float(np.min(np.hypot(world_pts_x - lx, world_pts_y - ly))) >= 0.50:
                        tx, ty = lx, ly
                        break

        dx_t = tx - x
        dy_t = ty - y
        dist_target = math.hypot(dx_t, dy_t)
        alpha_goal = wrap_angle(math.atan2(dy_t, dx_t) - yaw)

        # Verifica se o corredor direto até o alvo está livre nos sensores
        direct_clear = self.single_ray_clearance(local_pts, alpha_goal, radius=self.safe_radius)
        need_avoid = (
            min_obs_dist < 0.82
            or direct_clear < min(dist_target + 0.15, 1.30)
            or (math.isfinite(u_front) and u_front < 0.65)
            or (math.isfinite(u_left) and u_left < 0.45)
            or (math.isfinite(u_right) and u_right < 0.45)
        )

        if not need_avoid and self.avoid_hold_steps > 0:
            self.avoid_hold_steps -= 1
            if direct_clear < min(dist_target + 0.25, 1.50):
                need_avoid = True

        # 3) Modo Nominal: Controlador Proporcional Cinemático Simples (idêntico à Parte 1)
        if not need_avoid:
            self.bypass_side = 0
            v_r = math.hypot(vx_r, vy_r)
            theta_r = math.atan2(vy_r, vx_r)
            w_r = (vx_r * ay_r - vy_r * ax_r) / max(1e-6, v_r * v_r)

            dx = x_r - x
            dy = y_r - y
            e_x = math.cos(yaw) * dx + math.sin(yaw) * dy
            e_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
            e_theta = wrap_angle(theta_r - yaw)

            v = v_r * math.cos(e_theta) + self.kx * e_x
            w = w_r + self.ky * e_y + self.ktheta * e_theta
            v = max(0.0, min(self.max_v, v))
            w = max(-self.max_w, min(self.max_w, w))
            return v, w, pos_error, 'NOMINAL'

        # 4) Modo Desvio Reativo por Corredores Polares (LiDAR 2m + Ultrassom)
        self.avoid_hold_steps = 15
        clearances = self.corridor_clearances(local_pts, radius=self.safe_radius)

        # Se algum corredor estiver muito apertado, relaxa levemente o raio caso necessário
        safe_mask = clearances > 0.38
        if not np.any(safe_mask):
            clearances = self.corridor_clearances(local_pts, radius=0.25)
            safe_mask = clearances > 0.24

        # Define lado consistente de contorno na entrada do desvio
        if self.bypass_side == 0:
            tang_left = wrap_angle(obs_angle_local + math.pi * 0.5)
            tang_right = wrap_angle(obs_angle_local - math.pi * 0.5)
            c_left = self.single_ray_clearance(local_pts, tang_left, radius=0.30)
            c_right = self.single_ray_clearance(local_pts, tang_right, radius=0.30)
            score_l = 0.65 * (c_left / self.lidar_max_range) + 0.35 * math.cos(wrap_angle(tang_left - alpha_goal))
            score_r = 0.65 * (c_right / self.lidar_max_range) + 0.35 * math.cos(wrap_angle(tang_right - alpha_goal))
            self.bypass_side = 1 if score_l >= score_r else -1

        tang_pref = wrap_angle(obs_angle_local + self.bypass_side * (math.pi * 0.5))

        if np.any(safe_mask):
            goal_align = np.cos(self.candidate_angles - alpha_goal)
            clear_norm = clearances / self.lidar_max_range
            heading_smooth = np.cos(self.candidate_angles)
            side_consistency = np.cos(self.candidate_angles - tang_pref)

            scores = (
                1.55 * goal_align
                + 1.35 * clear_norm
                + 0.45 * heading_smooth
                + 0.55 * side_consistency
            )
            scores = np.where(safe_mask, scores, -1e9)
            best_idx = int(np.argmax(scores))
            best_angle = float(self.candidate_angles[best_idx])
            best_clear = float(clearances[best_idx])
        else:
            best_angle = tang_pref
            best_clear = 0.20

        # Conversão suave da direção polar escolhida em (v, w)
        w = 2.6 * best_angle

        # Fator de redução de velocidade conforme proximidade frontal e erro angular
        fwd_clear = min(
            self.single_ray_clearance(local_pts, 0.0, radius=0.26),
            u_front if math.isfinite(u_front) else self.lidar_max_range,
        )
        speed_scale = min(1.0, max(0.18, (fwd_clear - 0.16) / 0.85))
        turn_scale = max(0.15, math.cos(min(math.pi * 0.48, abs(best_angle))))
        desired_v = min(self.max_v, max(0.28, 0.85 * dist_target + 0.22))
        v = desired_v * speed_scale * turn_scale

        # Se precisar girar muito (> 65 graus) perto de obstáculo, gira quase no próprio eixo primeiro
        if abs(best_angle) > 1.15 and min_obs_dist < 0.60:
            v = min(v, 0.06)

        v = max(0.0, min(self.max_v, v))
        w = max(-self.max_w, min(self.max_w, w))
        return v, w, pos_error, 'DESVIO_LIDAR'
