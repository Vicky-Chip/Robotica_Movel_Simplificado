# Robótica Móvel — Trabalho Final (`Robotica_Movel_Simplificado`)

**Autores:** Victorya Tavares Barreto Duarte de Oliveira e Gabriel Silveira Andrade  
**Instituição:** Universidade Federal de Ciência e Inovação de Minas Gerais (UFCIMG) | Campus V | Divinópolis-MG  
**Curso:** Engenharia Mecatrônica

Repositório oficial do Trabalho Final de Robótica Móvel em **ROS 2 Jazzy + Gazebo Harmonic**, estruturado sobre uma única plataforma robótica diferencial (`rm_bot`) e uma mesma lei de controle cinemático por **linearização por realimentação de ponto deslocado** ($d = 0{,}15\;\mathrm{m}$, inversão exata $M(\theta)^{-1}$) aplicada de forma integrada às três etapas exigidas:

1. **Parte I (`rm_parte1_jean`):** Controle e rastreamento de 5 trajetórias fechadas de Lissajous/circunferência + validação com condição inicial fora da trajetória ($e_0 = 2{,}85\;\mathrm{m}$).
2. **Parte II (`rm_parte2_jean`):** Mapeamento SLAM autônomo (`slam_toolbox`, resolução $5\;\mathrm{cm}$, LiDAR $2{,}0\;\mathrm{m}$), inflação no Espaço de Configurações ($C$-Space, $R_{\mathrm{inf}} = 0{,}37\;\mathrm{m}$) e navegação comparativa em 10 pontos de interesse usando **$A^*$ (8-conectado)** vs **Wavefront (4-conectado)**.
3. **Parte III (`rm_parte3_jean`):** Navegação autônoma em ambiente 100% desconhecido com percepção explícita por nuvem de pontos (`sensor_msgs/msg/PointCloud2`), filtragem de *outliers* ($r_{\mathrm{out}} = 0{,}28\;\mathrm{m}$), *clustering* euclidiano BFS ($\varepsilon = 0{,}25\;\mathrm{m}$), 72 corredores polares ($R_{\mathrm{seg}} = 0{,}35\;\mathrm{m}$), máquina de estados inspirada em *TangentBug* (escape de armadilha em U) e atuação via $M(\theta)^{-1}$.

> **Repositório complementar:** todos os experimentos evolutivos anteriores (LQG, AEKF, arenas multi-cômodos, coordenação de 4 robôs, versões originais das Partes I a III, ponte HIL e firmware embarcado em C para ESP32) estão organizados no repositório irmão **`Robotica_Movel_Complementar`**.

---

## Estrutura do Repositório

```text
Robotica_Movel_Simplificado/
├── README.md                               # Este guia de instalação, compilação e execução
├── setup_env.sh                            # Script de configuração de ambiente ROS 2 + Gazebo
├── src/                                    # Workspace ROS 2 (compilável com `colcon build`)
│   ├── rm_bot_description/                 # Modelo URDF/Xacro e malhas 3D (.stl) do robô rm_bot
│   ├── rm_bot_sim/                         # Lançamento base do Gazebo Harmonic e ros_gz_bridge
│   ├── rm_parte1_jean/                     # Parte I: Controle de trajetória M(θ)^(-1)
│   ├── rm_parte2_jean/                     # Parte II: SLAM + C-Space + A* vs Wavefront (10 pontos)
│   └── rm_parte3_jean/                     # Parte III: PointCloud2 + Clustering + TangentBug + M(θ)^(-1)
├── scripts/                                # Scripts automatizados de execução, métricas, gráficos e vídeos
│   ├── recording_utils.py                  # Utilitário de gravação de playback Gazebo (.tlog) e MP4
│   ├── run_parte1_jean.py                  # Executa as 5 trajetórias fechadas da Parte I
│   ├── run_parte1_jean_fora_trajetoria.py  # Executa o ensaio fora da trajetória (e_0 = 2,85 m)
│   ├── run_parte2_jean.py                  # Executa SLAM + 10 pontos (A* vs Wavefront) da Parte II
│   └── run_parte3_jean.py                  # Executa os 3 ensaios (Cenários A e B / Armadilha em U) da Parte III
├── resultados/                             # Evidências experimentais consolidadas
│   ├── figuras/                            # Gráficos em alta resolução (PNG) de todas as etapas
│   ├── metricas/                           # Métricas quantitativas em JSON
│   ├── videos/                             # Vídeos MP4 das simulações com telemetria sincronizada
│   └── gazebo_playback/                    # Logs 3D do Gazebo (`state.tlog`) para replay interativo
├── relatorio/                              # Relatório técnico único (PDF compilado + LaTeX + figuras)
└── apresentacao/                           # Slides Beamer 15 min (PDF + LaTeX + figuras + vídeos)
```

---

## Pré-requisitos e Compilação

### 1. Dependências do sistema (Ubuntu 24.04 + ROS 2 Jazzy)

```bash
sudo apt update
sudo apt install -y \
  ros-jazzy-desktop \
  ros-jazzy-ros-gz \
  ros-jazzy-slam-toolbox \
  ros-jazzy-xacro \
  python3-colcon-common-extensions \
  python3-numpy \
  python3-matplotlib \
  ffmpeg
```

### 2. Clonar e compilar o workspace

```bash
git clone git@github.com:Vicky-Chip/Robotica_Movel_Simplificado.git
cd Robotica_Movel_Simplificado
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source setup_env.sh
```

> Sempre rode `source setup_env.sh` em cada novo terminal antes de lançar qualquer simulação ou playback.

---

## Como Executar Cada Parte (Ao Vivo no Gazebo + RViz2)

### Parte I — Controle de Trajetória (`rm_parte1_jean`)

* **Sequência completa das 5 trajetórias fechadas ($A = 3{,}0\;\mathrm{m}$, $d = 0{,}15\;\mathrm{m}$, $k_x = k_y = 2{,}0\;\mathrm{s}^{-1}$):**
  ```bash
  source setup_env.sh
  ros2 launch rm_parte1_jean parte1_jean.launch.py
  ```
* **Ensaio com condição inicial fora da trajetória (curva T3, $e_0 = 2{,}85\;\mathrm{m}$):**
  ```bash
  source setup_env.sh
  ros2 launch rm_parte1_jean parte1_jean.launch.py \
    trajectory_id:=2 loop_sequence:=false skip_go_to_start:=true
  ```
* **Parâmetros configuráveis:** `amplitude`, `control_point_d`, `kx`, `ky`, `trajectory_id` (`0` a `4`), `loop_sequence`, `skip_go_to_start`, `headless`, `rviz`.

### Parte II — Navegação em Ambientes Conhecidos (`rm_parte2_jean`)

* **Modo automático completo (SLAM autônomo + 10 pontos comparando $A^*$ e Wavefront):**
  ```bash
  source setup_env.sh
  ros2 launch rm_parte2_jean parte2_jean.launch.py \
    auto_points:=true num_auto_points:=10
  ```
* **Modo interativo (clique em metas no RViz2 ou GUI de cliques após o SLAM):**
  ```bash
  source setup_env.sh
  ros2 launch rm_parte2_jean parte2_jean.launch.py \
    auto_points:=false click_gui:=true
  ```
* **Parâmetros configuráveis:** `lidar_max_range` (`2.0`), `inflation_radius` (`0.37`), `control_point_d` (`0.15`), `kp_fl` (`2.2`), `auto_points`, `num_auto_points`, `headless`, `rviz`.

### Parte III — Navegação Sem Mapa com Nuvem de Pontos (`rm_parte3_jean`)

* **Ensaio 1 — Cenário A (Diagonal SO $\to$ NE):**
  ```bash
  source setup_env.sh
  ros2 launch rm_parte3_jean parte3_jean.launch.py \
    scenario:=A spawn_x:=-4.0 spawn_y:=-3.8 spawn_yaw:=0.7854 goal_x:=3.8 goal_y:=3.8
  ```
* **Ensaio 2 — Cenário A (Diagonal SE $\to$ NO):**
  ```bash
  source setup_env.sh
  ros2 launch rm_parte3_jean parte3_jean.launch.py \
    scenario:=A spawn_x:=3.8 spawn_y:=-3.5 spawn_yaw:=2.3562 goal_x:=-3.8 goal_y:=3.6
  ```
* **Ensaio 3 — Cenário B (Nova disposição com armadilha em U):**
  ```bash
  source setup_env.sh
  ros2 launch rm_parte3_jean parte3_jean.launch.py \
    scenario:=B spawn_x:=-3.8 spawn_y:=0.0 spawn_yaw:=0.0 goal_x:=3.8 goal_y:=0.0
  ```
* **Tópicos principais no RViz2:** `/scan` (LiDAR bruto), `/parte3_jean/cloud_local` (`PointCloud2` filtrada em `base_link`), `/parte3_jean/cloud_world` (`PointCloud2` transformada em $SE(2)$ para `odom`), `/parte3_jean/robot_path` e `/goal_pose` (aceita metas dinâmicas pelo botão *2D Goal Pose*).

---

## Como Rodar os Scripts Automatizados (Reprodução de Gráficos, Métricas e Vídeos)

Todos os scripts em `scripts/` executam as simulações de ponta a ponta, coletam telemetria, salvam métricas JSON, renderizam os gráficos PNG, geram vídeos MP4 e exportam os logs 3D `state.tlog`:

```bash
source setup_env.sh

# Parte I: 5 curvas fechadas
python3 scripts/run_parte1_jean.py

# Parte I: condição inicial fora da trajetória + gráfico de controles
python3 scripts/run_parte1_jean_fora_trajetoria.py

# Parte II: SLAM + 10 pontos (A* vs Wavefront)
python3 scripts/run_parte2_jean.py

# Parte III: os 3 ensaios (Cenário A e Cenário B / Armadilha em U) + nuvem bruta vs processada
python3 scripts/run_parte3_jean.py
```

---

## Como Rodar o Playback 3D Interativo no Gazebo

Para reproduzir em 3D no Gazebo Harmonic as gravações já incluídas em `resultados/gazebo_playback/` (sem precisar reexecutar toda a física):

```bash
source setup_env.sh

# Parte I — 5 trajetórias fechadas
gz sim -r --playback resultados/gazebo_playback/gz_log_parte1_jean

# Parte I — Ensaio fora da trajetória
gz sim -r --playback resultados/gazebo_playback/gz_log_parte1_jean_fora_trajetoria

# Parte II — SLAM + 10 pontos (A* vs Wavefront)
gz sim -r --playback resultados/gazebo_playback/gz_log_parte2_jean

# Parte III — Ensaio 1 (Cenário A, SO -> NE)
gz sim -r --playback resultados/gazebo_playback/gz_log_parte3_jean_ensaio1

# Parte III — Ensaio 2 (Cenário A, SE -> NO)
gz sim -r --playback resultados/gazebo_playback/gz_log_parte3_jean_ensaio2

# Parte III — Ensaio 3 (Cenário B, Armadilha em U)
gz sim -r --playback resultados/gazebo_playback/gz_log_parte3_jean_ensaio3
```

*(Remova a flag `-r` se preferir abrir o Gazebo pausado para ajustar a câmera antes de clicar em Play.)*

---

## Resumo dos Resultados Obtidos

| Etapa | Cenário / Ensaio | Principais Métricas | Colisões |
| :--- | :--- | :--- | :---: |
| **Parte I** | 5 curvas fechadas ($A = 3{,}0\;\mathrm{m}$) | RMSE global $P_d = \mathbf{6{,}68\;\mathrm{mm}}$; $0\%$ saturação | **0** |
| **Parte I** | Fora da trajetória ($e_0 = 2{,}85\;\mathrm{m}$) | Saturação $6{,}28\;\mathrm{s}$; acomodação $t_s = \mathbf{6{,}80\;\mathrm{s}}$; regime $5{,}08\;\mathrm{mm}$ | **0** |
| **Parte II** | 10 pontos ($A^*$ vs Wavefront) | $A^*$: $12.940$ cél ($9{,}8\times$ menos), $422{,}1\;\mathrm{ms}$ ($8{,}4\times$ mais rápido), $42{,}20\;\mathrm{m}$ ($-13{,}9\%$), RMSE $2{,}85\;\mathrm{cm}$ vs $4{,}74\;\mathrm{cm}$, folga $\ge 0{,}39\;\mathrm{m}$ | **0** |
| **Parte III** | E1 (Cenário A, SO $\to$ NE) | $27{,}1\;\mathrm{s}$, $11{,}26\;\mathrm{m}$ ($1{,}03\times$), folga LiDAR $0{,}47\;\mathrm{m}$ | **0** |
| **Parte III** | E2 (Cenário A, SE $\to$ NO) | $32{,}1\;\mathrm{s}$, $13{,}25\;\mathrm{m}$ ($1{,}27\times$), folga LiDAR $0{,}42\;\mathrm{m}$ | **0** |
| **Parte III** | E3 (Cenário B, Armadilha em U) | $38{,}2\;\mathrm{s}$, $15{,}37\;\mathrm{m}$ ($2{,}02\times$), $72{,}1\%$ contorno, folga LiDAR $0{,}46\;\mathrm{m}$ | **0** |

---

## Documentação e Mídia Incluídas

* **Relatório Técnico Final (26 páginas):** [`relatorio/relatorio_trabalho_final_rm.pdf`](relatorio/relatorio_trabalho_final_rm.pdf) e fonte LaTeX em [`relatorio/main.tex`](relatorio/main.tex).
* **Apresentação Beamer (15 min):** [`apresentacao/apresentacao_trabalho_final_rm.pdf`](apresentacao/apresentacao_trabalho_final_rm.pdf) e fonte em [`apresentacao/slides.tex`](apresentacao/slides.tex).
* **Vídeos MP4:** disponíveis em [`resultados/videos/`](resultados/videos/).
