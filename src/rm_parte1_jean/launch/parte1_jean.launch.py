from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare('rm_parte1_jean')

    return LaunchDescription([
        SetEnvironmentVariable(name='GTK_PATH', value=''),
        SetEnvironmentVariable(name='GTK_EXE_PREFIX', value=''),
        SetEnvironmentVariable(name='GTK_MODULES', value=''),
        SetEnvironmentVariable(name='GTK_IM_MODULE_FILE', value=''),
        SetEnvironmentVariable(name='GIO_MODULE_DIR', value=''),

        DeclareLaunchArgument(
            'world',
            default_value=PathJoinSubstitution([share, 'worlds', 'arena_10x10.sdf']),
        ),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('record', default_value='false'),
        DeclareLaunchArgument('record_path', default_value='/tmp/gz_log_parte1_jean'),
        DeclareLaunchArgument('amplitude', default_value='3.0'),
        DeclareLaunchArgument('control_point_d', default_value='0.15'),
        DeclareLaunchArgument('kx', default_value='2.0'),
        DeclareLaunchArgument('ky', default_value='2.0'),
        DeclareLaunchArgument('trajectory_id', default_value='0'),
        DeclareLaunchArgument('loop_sequence', default_value='true'),
        DeclareLaunchArgument('skip_go_to_start', default_value='false'),
        DeclareLaunchArgument('spawn_x', default_value='0.0'),
        DeclareLaunchArgument('spawn_y', default_value='0.0'),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution([
                FindPackageShare('rm_bot_sim'), 'launch', 'rm_bot.launch.py'
            ])),
            launch_arguments={
                'world': LaunchConfiguration('world'),
                'rviz_config': PathJoinSubstitution([share, 'rviz', 'parte1_jean.rviz']),
                'headless': LaunchConfiguration('headless'),
                'rviz': LaunchConfiguration('rviz'),
                'record': LaunchConfiguration('record'),
                'record_path': LaunchConfiguration('record_path'),
                'spawn_x': LaunchConfiguration('spawn_x'),
                'spawn_y': LaunchConfiguration('spawn_y'),
            }.items(),
        ),

        Node(
            package='rm_parte1_jean',
            executable='trajectory_follower',
            output='screen',
            parameters=[{
                'use_sim_time': True,
                'amplitude': LaunchConfiguration('amplitude'),
                'control_point_d': LaunchConfiguration('control_point_d'),
                'kx': LaunchConfiguration('kx'),
                'ky': LaunchConfiguration('ky'),
                'trajectory_id': LaunchConfiguration('trajectory_id'),
                'loop_sequence': LaunchConfiguration('loop_sequence'),
                'skip_go_to_start': LaunchConfiguration('skip_go_to_start'),
            }],
        ),
    ])
