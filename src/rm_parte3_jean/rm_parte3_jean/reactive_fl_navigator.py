#!/usr/bin/env python3
"""
Navegador Autônomo Sem Mapa Integrado à Linearização por Ponto Deslocado d (rm_parte3_jean):
- Ambiente 100% desconhecido: utiliza apenas a nuvem de pontos instantânea do LiDAR (<= 2,0 m),
  os 3 sensores ultrassônicos frontais, a pose do robô e as coordenadas da meta (x_goal, y_goal).
- Combina:
    1) Histograma polar de corredores livres (72 direções) sobre a nuvem de pontos filtrada;
    2) Estratégia híbrida TangentBug / Wall-Following com registro de distância de entrada
       `d_hit` e consistência de lado (`bypass_side`), garantindo escape de armadilhas côncavas
       em U sem cair em mínimos locais;
    3) Controlador de Linearização por Realimentação de Ponto Deslocado à distância d = 0,15 m
       da Parte I:
           [v, w]^T = M(theta)^-1 * [u_x, u_y]^T
       utilizado tanto em caminho livre quanto para executar a direção segura de contorno.
"""

import math
import numpy as np


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def invert_kinematic_matrix(
    yaw: float,
    u_x: float,
    u_y: float,
    d: float = 0.15,
    max_v: float = 0.48,
    max_w: float = 2.20,
    allow_reverse: bool = False,
):
    """Inversão exata M(theta)^-1 da Parte I com saturação proporcional preservando direção."""
    c = math.cos(yaw)
    s = math.sin(yaw)
    v = c * u_x + s * u_y
    w = (-s * u_x + c * u_y) / d

    if not allow_reverse and v < 0.0:
        v = 0.0

    scale = 1.0
    if abs(v) > max_v:
        scale = min(scale, max_v / abs(v))
    if abs(w) > max_w:
        scale = min(scale, max_w / abs(w))
    return v * scale, w * scale


class ReactiveFeedbackLinearizationNavigator:
    def __init__(
        self,
        lidar_max_range: float = 2.0,
        ultrasonic_max_range: float = 1.5,
        safe_radius: float = 0.35,
        control_point_d: float = 0.15,
        kp_fl: float = 1.8,
        max_v: float = 0.48,
        max_w: float = 2.20,
    ):
        self.lidar_max_range = float(lidar_max_range)
        self.ultrasonic_max_range = float(ultrasonic_max_range)
        self.safe_radius = float(safe_radius)
        self.d = float(control_point_d)
        self.kp_fl = float(kp_fl)
        self.max_v = float(max_v)
        self.max_w = float(max_w)

        self.num_dirs = 72
        self.candidate_angles = np.linspace(-math.pi, math.pi, self.num_dirs, endpoint=False)
        self.cos_cand = np.cos(self.candidate_angles)
        self.sin_cand = np.sin(self.candidate_angles)

        # Estado da máquina TangentBug / Wall-Following (anti-mínimo-local)
        self.in_contour = False
        self.bypass_side = 0      # +1 = contorna pela esquerda (obstáculo à direita); -1 = pela direita
        self.d_hit = float('inf') # distância à meta quando entrou em contorno
        self.contour_steps = 0

    def reset_state(self):
        self.in_contour = False
        self.bypass_side = 0
        self.d_hit = float('inf')
        self.contour_steps = 0

    def corridor_clearances(self, local_pts: np.ndarray, radius: float = None) -> np.ndarray:
        """Calcula para cada uma das 72 direções a distância livre de um corredor de largura 2*radius."""
        max_r = self.lidar_max_range
        if len(local_pts) == 0:
            return np.full(self.num_dirs, max_r, dtype=float)

        rad = self.safe_radius if radius is None else radius
        px = local_pts[:, 0][:, None]
        py = local_pts[:, 1][:, None]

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

    def compute_step(
        self,
        x: float,
        y: float,
        yaw: float,
        goal_x: float,
        goal_y: float,
        local_pts: np.ndarray,
        u_front: float,
        u_left: float,
        u_right: float,
        goal_tol: float = 0.16,
    ):
        """
        Executa 1 passo de navegação autônoma sem mapa até (goal_x, goal_y).
        Retorna dicionário com:
          reached, v, w, mode, dist_goal, min_obs_dist, alpha_goal, chosen_angle,
          clearances (72,)
        """
        dx_g = goal_x - x
        dy_g = goal_y - y
        dist_goal = math.hypot(dx_g, dy_g)
        alpha_goal = wrap_angle(math.atan2(dy_g, dx_g) - yaw)

        clearances = self.corridor_clearances(local_pts, radius=self.safe_radius)

        if len(local_pts) > 0:
            dists = np.hypot(local_pts[:, 0], local_pts[:, 1])
            min_idx = int(np.argmin(dists))
            min_obs_dist = float(dists[min_idx])
            obs_angle_local = math.atan2(float(local_pts[min_idx, 1]), float(local_pts[min_idx, 0]))
        else:
            min_obs_dist = self.lidar_max_range
            obs_angle_local = 0.0

        # Critério de chegada à meta
        if dist_goal <= goal_tol:
            self.reset_state()
            return {
                'reached': True,
                'v': 0.0,
                'w': 0.0,
                'mode': 'META_ATINGIDA',
                'dist_goal': dist_goal,
                'min_obs_dist': min_obs_dist,
                'alpha_goal': alpha_goal,
                'chosen_angle': alpha_goal,
                'clearances': clearances,
            }

        # 1) Reflexo de emergência contra colisão frontal iminente
        front_lidar = self.single_ray_clearance(local_pts, 0.0, radius=0.22)
        if (math.isfinite(u_front) and u_front < 0.21) or front_lidar < 0.15 or min_obs_dist < 0.20:
            if self.bypass_side == 0:
                c_l = self.single_ray_clearance(local_pts, math.pi * 0.5, radius=0.28)
                c_r = self.single_ray_clearance(local_pts, -math.pi * 0.5, radius=0.28)
                self.bypass_side = 1 if c_l >= c_r else -1
            if not self.in_contour:
                self.in_contour = True
                self.d_hit = dist_goal
            return {
                'reached': False,
                'v': -0.06,
                'w': float(1.75 * self.bypass_side),
                'mode': 'REFLEXO_EMERGENCIA',
                'dist_goal': dist_goal,
                'min_obs_dist': min_obs_dist,
                'alpha_goal': alpha_goal,
                'chosen_angle': wrap_angle(self.bypass_side * math.pi * 0.5),
                'clearances': clearances,
            }

        # Folga livre na direção direta da meta
        direct_clear = self.single_ray_clearance(local_pts, alpha_goal, radius=self.safe_radius)
        direct_needed = min(dist_goal + 0.12, 1.55)
        direct_blocked = direct_clear < direct_needed

        # 2) Transições da máquina TangentBug / Wall-Following (escape de mínimos locais / U-trap)
        if not self.in_contour:
            if direct_blocked or min_obs_dist < 0.50:
                self.in_contour = True
                self.d_hit = dist_goal
                self.contour_steps = 0
                # Escolhe lado de contorno avaliando folga lateral + alinhamento inicial
                tang_l = wrap_angle(obs_angle_local + math.pi * 0.5)
                tang_r = wrap_angle(obs_angle_local - math.pi * 0.5)
                cl = self.single_ray_clearance(local_pts, tang_l, radius=0.30)
                cr = self.single_ray_clearance(local_pts, tang_r, radius=0.30)
                sl = 0.60 * (cl / self.lidar_max_range) + 0.40 * math.cos(wrap_angle(tang_l - alpha_goal))
                sr = 0.60 * (cr / self.lidar_max_range) + 0.40 * math.cos(wrap_angle(tang_r - alpha_goal))
                self.bypass_side = 1 if sl >= sr else -1
        else:
            self.contour_steps += 1
            # Condição de saída TangentBug: linha de visada livre E progresso estrito na distância à meta
            # (ou meta muito próxima e totalmente visível)
            progressed = (dist_goal < self.d_hit - 0.28) or (dist_goal < 1.25 and direct_clear >= dist_goal)
            if (not direct_blocked) and progressed and (min_obs_dist > 0.44) and (self.contour_steps >= 10):
                self.in_contour = False
                self.bypass_side = 0
                self.contour_steps = 0

        # 3) MODO LIVRE: Controlador da Parte I (Linearização por Ponto Deslocado d) direto para a meta
        if not self.in_contour:
            x_d = x + self.d * math.cos(yaw)
            y_d = y + self.d * math.sin(yaw)

            gx_hat = dx_g / max(1e-6, dist_goal)
            gy_hat = dy_g / max(1e-6, dist_goal)

            # Projeta referência do ponto deslocado d m à frente da meta para o centro parar sobre ela
            x_ref_d = goal_x + self.d * gx_hat
            y_ref_d = goal_y + self.d * gy_hat

            v_ff = self.max_v * min(1.0, max(0.0, (dist_goal - 0.10) / 0.55))
            u_x = v_ff * gx_hat + self.kp_fl * (x_ref_d - x_d)
            u_y = v_ff * gy_hat + self.kp_fl * (y_ref_d - y_d)

            # Se a meta está atrás (|alpha_goal| > 75°), gira no lugar antes de acelerar para manter rota limpa
            if abs(alpha_goal) > 1.30:
                v_cmd = 0.0
                w_cmd = max(-self.max_w, min(self.max_w, 2.0 * alpha_goal))
            else:
                v_cmd, w_cmd = invert_kinematic_matrix(
                    yaw, u_x, u_y, d=self.d, max_v=self.max_v, max_w=self.max_w, allow_reverse=False
                )

            return {
                'reached': False,
                'v': v_cmd,
                'w': w_cmd,
                'mode': 'LIVRE_FL',
                'dist_goal': dist_goal,
                'min_obs_dist': min_obs_dist,
                'alpha_goal': alpha_goal,
                'chosen_angle': alpha_goal,
                'clearances': clearances,
            }

        # 4) MODO CONTORNO DE OBSTÁCULO (Wall-Following na Nuvem de Pontos + Inversão M(theta)^-1 da Parte I)
        # Calcula direção tangencial de contorno mantendo o obstáculo sempre no mesmo lado (bypass_side)
        d_wall = 0.58
        if len(local_pts) > 0 and min_obs_dist < 1.55:
            tang_dir = wrap_angle(obs_angle_local + self.bypass_side * (math.pi * 0.5))
            radial_corr = max(-0.55, min(0.55, 1.35 * (d_wall - min_obs_dist))) * self.bypass_side
            phi_desired = wrap_angle(tang_dir + radial_corr)
        else:
            # Sem obstáculo próximo no alcance do LiDAR: curva suavemente de volta para a meta
            phi_desired = alpha_goal

        # Avalia os 72 corredores polares seguros e escolhe o mais alinhado com phi_desired
        safe_mask = clearances > 0.42
        if not np.any(safe_mask):
            clearances_tight = self.corridor_clearances(local_pts, radius=0.25)
            safe_mask = clearances_tight > 0.25
            active_clear = clearances_tight
        else:
            active_clear = clearances

        if np.any(safe_mask):
            align_wall = np.cos(self.candidate_angles - phi_desired)
            clear_norm = active_clear / self.lidar_max_range
            smooth_fwd = np.cos(self.candidate_angles)
            # Se há parede bem à frente, dá mais peso à folga livre para virar a esquina com segurança
            w_clear = 0.75 if front_lidar < 0.70 else 0.35
            scores = 1.65 * align_wall + w_clear * clear_norm + 0.20 * smooth_fwd
            scores = np.where(safe_mask, scores, -1e9)
            best_idx = int(np.argmax(scores))
            chosen_angle = float(self.candidate_angles[best_idx])
        else:
            chosen_angle = phi_desired

        # Converte a direção segura `chosen_angle` em controle virtual [u_x, u_y]^T no mundo
        # e aplica a MESMA inversão cinemática M(theta)^-1 da Parte I (ponto deslocado d)!
        fwd_clear = min(
            self.single_ray_clearance(local_pts, 0.0, radius=0.26),
            u_front if math.isfinite(u_front) else self.lidar_max_range,
        )
        speed_scale = min(1.0, max(0.22, (fwd_clear - 0.18) / 0.80))
        v_des = self.max_v * 0.88 * speed_scale

        if abs(chosen_angle) > 1.22:
            # Giro fechado em canto interno (ex.: interior do U): roda quase no eixo preservando folga
            v_cmd = 0.02 if fwd_clear > 0.35 else 0.0
            w_cmd = max(-self.max_w, min(self.max_w, 2.0 * chosen_angle))
        else:
            psi_world = yaw + chosen_angle
            u_x = v_des * math.cos(psi_world)
            u_y = v_des * math.sin(psi_world)
            v_cmd, w_cmd = invert_kinematic_matrix(
                yaw, u_x, u_y, d=self.d, max_v=self.max_v, max_w=self.max_w, allow_reverse=False
            )

        return {
            'reached': False,
            'v': v_cmd,
            'w': w_cmd,
            'mode': 'CONTORNO_OBSTACULO',
            'dist_goal': dist_goal,
            'min_obs_dist': min_obs_dist,
            'alpha_goal': alpha_goal,
            'chosen_angle': chosen_angle,
            'clearances': clearances,
        }
