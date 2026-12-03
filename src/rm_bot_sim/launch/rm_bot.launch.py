# Copyright 2026 rm_bot contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction, AppendEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, PythonExpression, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_rviz = LaunchConfiguration('rviz')
    world = LaunchConfiguration('world')
    record = LaunchConfiguration('record')
    record_path = LaunchConfiguration('record_path')
    xacro_file = PathJoinSubstitution([
        FindPackageShare('rm_bot_description'), 'urdf', 'rm_bot.urdf.xacro'])
    rviz_file = LaunchConfiguration('rviz_config')
    description = Command([FindExecutable(name='xacro'), ' ', xacro_file])

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py'])),
        launch_arguments={'gz_args': [
            PythonExpression(["'-r -s --headless-rendering -v 3 ' if '", LaunchConfiguration('headless'), "' == 'true' else '-r -v 3 '"]),
            PythonExpression(["'--record --log-overwrite --record-path ' + '", record_path, "' + ' ' if '", record, "' == 'true' else ''"]),
            world
        ], 'on_exit_shutdown': 'true'}.items())

    spawn = Node(package='ros_gz_sim', executable='create', output='screen',
                 arguments=['-name', 'rm_bot', '-topic', 'robot_description',
                            '-x', LaunchConfiguration('spawn_x'),
                            '-y', LaunchConfiguration('spawn_y'),
                            '-z', '0.04'])

    contact_sources = []
    contact_remappings = []
    contact_models = {
        'arena_obstaculos': [
            ('ground_plane', 'ground'),
            ('north_wall', 'wall'),
            ('south_wall', 'wall'),
            ('east_wall', 'wall'),
            ('west_wall', 'wall'),
            ('obstacle_north', 'box'),
            ('obstacle_east', 'box'),
            ('obstacle_south', 'box'),
            ('obstacle_west', 'box'),
        ],
        'arena_sem_caixas': [
            ('ground_plane', 'ground'),
            ('north_wall', 'wall'),
            ('south_wall', 'wall'),
            ('east_wall', 'wall'),
            ('west_wall', 'wall'),
        ],
    }
    for world_name, entities in contact_models.items():
        for model_name, link_name in entities:
            source = (
                f'/world/{world_name}/model/{model_name}/link/{link_name}'
                '/sensor/contact_sensor/contact')
            contact_sources.append(
                f'{source}@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts')
            contact_remappings.append((source, '/rm_bot/contacts'))

    bridge = Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
                  arguments=[
                      '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                      '/ultrasonic/front/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                      '/ultrasonic/right/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                      '/ultrasonic/left/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                      '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                      '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
                      '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
                      '/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
                      '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
                      '/rm_bot/contacts@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts',
                      '/model/rm_bot/pose@geometry_msgs/msg/PoseStamped[gz.msgs.Pose',
                      '/arena_camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
                      *contact_sources,
                  ],
                  remappings=[('/tf', '/tf'), *contact_remappings])

    return LaunchDescription([
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', PathJoinSubstitution([FindPackageShare('rm_bot_description'), '..'])),
        DeclareLaunchArgument('world', default_value=PathJoinSubstitution([FindPackageShare('rm_bot_sim'), 'worlds', 'classroom.sdf'])),
        DeclareLaunchArgument('spawn_x', default_value='0.0'),
        DeclareLaunchArgument('spawn_y', default_value='0.0'),
        DeclareLaunchArgument('rviz_config', default_value=PathJoinSubstitution([FindPackageShare('rm_bot_description'), 'rviz', 'rm_bot.rviz'])),
        DeclareLaunchArgument('headless', default_value='false', description='Executar sem interface gráfica'),
        DeclareLaunchArgument('rviz', default_value='true', description='Abrir RViz2'),
        DeclareLaunchArgument('record', default_value='false', description='Gravar estado da simulação no Gazebo (--record)'),
        DeclareLaunchArgument('record_path', default_value='/tmp/gz_log_recording', description='Pasta de destino da gravação do Gazebo'),
        gazebo,
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{'robot_description': description, 'use_sim_time': True}]),
        bridge,
        TimerAction(
            period=PythonExpression(["'2.0' if '", LaunchConfiguration('headless'), "' == 'true' else '6.0'"]),
            actions=[spawn]
        ),
        Node(package='rviz2', executable='rviz2', output='screen', arguments=['-d', rviz_file],
             parameters=[{'use_sim_time': True}],
             condition=__import__('launch').conditions.IfCondition(use_rviz)),
    ])
