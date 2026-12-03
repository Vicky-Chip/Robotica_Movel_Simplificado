import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _launch_setup(context, *args, **kwargs):
    pkg_share = get_package_share_directory('rm_parte3_jean')
    scenario = LaunchConfiguration('scenario').perform(context).strip().upper()
    world_override = LaunchConfiguration('world').perform(context).strip()
    headless = LaunchConfiguration('headless').perform(context).strip().lower() == 'true'
    use_rviz = LaunchConfiguration('rviz')
    record = LaunchConfiguration('record').perform(context).strip().lower() == 'true'
    record_path = LaunchConfiguration('record_path').perform(context).strip()

    spawn_x = LaunchConfiguration('spawn_x').perform(context).strip()
    spawn_y = LaunchConfiguration('spawn_y').perform(context).strip()
    spawn_yaw = LaunchConfiguration('spawn_yaw').perform(context).strip()

    if scenario == 'B':
        default_world = os.path.join(pkg_share, 'worlds', 'arena_parte3_cenario_B.sdf')
        world_name = 'arena_parte3_cenario_B'
        contact_entities = [
            ('north_wall', 'wall'),
            ('south_wall', 'wall'),
            ('east_wall', 'wall'),
            ('west_wall', 'wall'),
            ('obs_u_fundo', 'body'),
            ('obs_u_topo', 'body'),
            ('obs_u_base', 'body'),
            ('obs_b_cil_nw', 'body'),
            ('obs_b_cubo_sw', 'body'),
            ('obs_b_barreira_e', 'body'),
            ('obs_b_cil_se', 'body'),
        ]
    else:
        default_world = os.path.join(pkg_share, 'worlds', 'arena_parte3_cenario_A.sdf')
        world_name = 'arena_parte3_obstaculos'
        contact_entities = [
            ('north_wall', 'wall'),
            ('south_wall', 'wall'),
            ('east_wall', 'wall'),
            ('west_wall', 'wall'),
            ('obs_cilindro', 'body'),
            ('obs_cubo', 'body'),
            ('obs_barreira', 'body'),
            ('obs_losango', 'body'),
            ('obs_esfera', 'body'),
            ('obs_bloco_L', 'body'),
        ]

    world_file = world_override if world_override else default_world
    xacro_file = os.path.join(pkg_share, 'urdf', 'rm_bot_lidar2m.urdf.xacro')
    rviz_file = os.path.join(pkg_share, 'rviz', 'parte3_jean.rviz')
    description = Command([FindExecutable(name='xacro'), ' ', xacro_file])

    gz_flags = '-r -s --headless-rendering -v 3 ' if headless else '-r -v 3 '
    if record:
        gz_flags += f'--record --log-overwrite --record-path {record_path} '
    gz_args = gz_flags + world_file

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py'
        ])),
        launch_arguments={
            'gz_args': gz_args,
            'on_exit_shutdown': 'true',
        }.items(),
    )

    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        arguments=[
            '-name', 'rm_bot',
            '-topic', 'robot_description',
            '-x', spawn_x,
            '-y', spawn_y,
            '-z', '0.04',
            '-Y', spawn_yaw,
        ],
    )

    contact_args = []
    contact_remaps = []
    for model_name, link_name in contact_entities:
        src = f'/world/{world_name}/model/{model_name}/link/{link_name}/sensor/contact_sensor/contact'
        contact_args.append(f'{src}@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts')
        contact_remaps.append((src, '/rm_bot/contacts'))

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        output='screen',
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
            *contact_args,
        ],
        remappings=[('/tf', '/tf'), *contact_remaps],
    )

    return [
        gazebo,
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': description, 'use_sim_time': True}],
        ),
        bridge,
        TimerAction(
            period=2.5 if headless else 6.0,
            actions=[spawn],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            output='screen',
            arguments=['-d', rviz_file],
            parameters=[{'use_sim_time': True}],
            condition=IfCondition(use_rviz),
        ),
        Node(
            package='rm_parte3_jean',
            executable='parte3_jean_navigator',
            output='screen',
            parameters=[{
                'use_sim_time': True,
                'world_name': world_name,
                'goal_x': float(LaunchConfiguration('goal_x').perform(context)),
                'goal_y': float(LaunchConfiguration('goal_y').perform(context)),
                'lidar_max_range': float(LaunchConfiguration('lidar_max_range').perform(context)),
                'control_point_d': float(LaunchConfiguration('control_point_d').perform(context)),
                'kp_fl': float(LaunchConfiguration('kp_fl').perform(context)),
            }],
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        SetEnvironmentVariable(name='GTK_PATH', value=''),
        SetEnvironmentVariable(name='GTK_EXE_PREFIX', value=''),
        SetEnvironmentVariable(name='GTK_MODULES', value=''),
        SetEnvironmentVariable(name='GTK_IM_MODULE_FILE', value=''),
        SetEnvironmentVariable(name='GIO_MODULE_DIR', value=''),
        AppendEnvironmentVariable(
            'GZ_SIM_RESOURCE_PATH',
            PathJoinSubstitution([FindPackageShare('rm_bot_description'), '..']),
        ),

        DeclareLaunchArgument('scenario', default_value='A'),
        DeclareLaunchArgument('world', default_value=''),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('record', default_value='false'),
        DeclareLaunchArgument('record_path', default_value='/tmp/gz_log_parte3_jean'),
        DeclareLaunchArgument('spawn_x', default_value='-4.0'),
        DeclareLaunchArgument('spawn_y', default_value='-3.8'),
        DeclareLaunchArgument('spawn_yaw', default_value='0.7854'),
        DeclareLaunchArgument('goal_x', default_value='3.8'),
        DeclareLaunchArgument('goal_y', default_value='3.8'),
        DeclareLaunchArgument('lidar_max_range', default_value='2.0'),
        DeclareLaunchArgument('control_point_d', default_value='0.15'),
        DeclareLaunchArgument('kp_fl', default_value='1.8'),

        OpaqueFunction(function=_launch_setup),
    ])
