#!/bin/bash
# Configura o ambiente ROS 2 Jazzy + Gazebo Harmonic para o repositório Robotica_Movel_Simplificado

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -f /opt/ros/jazzy/setup.bash ]; then
    source /opt/ros/jazzy/setup.bash
fi

if [ -f "${REPO_DIR}/install/setup.bash" ]; then
    source "${REPO_DIR}/install/setup.bash"
fi

export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export GZ_IP=127.0.0.1
export IGN_IP=127.0.0.1
unset GTK_PATH
unset GTK_MODULES

export GZ_SIM_RESOURCE_PATH="${REPO_DIR}/install/rm_bot_description/share:${REPO_DIR}/src:${GZ_SIM_RESOURCE_PATH}"
