import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution, PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare('rm_parte2_jean')
    slam_share = get_package_share_directory('slam_toolbox')

    world = LaunchConfiguration('world')
    use_rviz = LaunchConfiguration('rviz')
    use_click_gui = LaunchConfiguration('click_gui')
    record = LaunchConfiguration('record')
    record_path = LaunchConfiguration('record_path')

    xacro_file = PathJoinSubstitution([share, 'urdf', 'rm_bot_lidar2m.urdf.xacro'])
    rviz_file = PathJoinSubstitution([share, 'rviz', 'parte2_jean.rviz'])
    slam_params = PathJoinSubstitution([share, 'config', 'slam.yaml'])
    description = Command([FindExecutable(name='xacro'), ' ', xacro_file])

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py'
        ])),
        launch_arguments={
            'gz_args': [
                PythonExpression([
                    "'-r -s --headless-rendering -v 3 ' if '",
                    LaunchConfiguration('headless'),
                    "' == 'true' else '-r -v 3 '",
                ]),
                PythonExpression([
                    "'--record --log-overwrite --record-path ' + '",
                    record_path,
                    "' + ' ' if '",
                    record,
                    "' == 'true' else ''",
                ]),
                world,
            ],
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
            '-x', '0.0',
            '-y', '0.0',
            '-z', '0.04',
        ],
    )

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
    contact_args = []
    contact_remaps = []
    for model_name, link_name in contact_entities:
        src = f'/world/arena_parte2_obstaculos/model/{model_name}/link/{link_name}/sensor/contact_sensor/contact'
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
            '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
            '/rm_bot/contacts@ros_gz_interfaces/msg/Contacts[gz.msgs.Contacts',
            *contact_args,
        ],
        remappings=[*contact_remaps],
    )

    slam_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(slam_share, 'launch', 'online_async_launch.py')
        ),
        launch_arguments={
            'use_sim_time': 'true',
            'slam_params_file': slam_params,
        }.items(),
    )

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

        DeclareLaunchArgument(
            'world',
            default_value=PathJoinSubstitution([share, 'worlds', 'arena_parte2_obstaculos.sdf']),
        ),
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('click_gui', default_value='false'),
        DeclareLaunchArgument('record', default_value='false'),
        DeclareLaunchArgument('record_path', default_value='/tmp/gz_log_parte2_jean'),
        DeclareLaunchArgument('lidar_max_range', default_value='2.0'),
        DeclareLaunchArgument('inflation_radius', default_value='0.37'),
        DeclareLaunchArgument('control_point_d', default_value='0.15'),
        DeclareLaunchArgument('kp_fl', default_value='2.2'),
        DeclareLaunchArgument('auto_points', default_value='false'),
        DeclareLaunchArgument('num_auto_points', default_value='10'),
        DeclareLaunchArgument('wait_pause_s', default_value='0.8'),
        DeclareLaunchArgument('start_always_origin', default_value='false'),

        gazebo,
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[{'robot_description': description, 'use_sim_time': True}],
        ),
        bridge,
        TimerAction(
            period=PythonExpression(["'2.5' if '", LaunchConfiguration('headless'), "' == 'true' else '6.0'"]),
            actions=[spawn],
        ),
        TimerAction(
            period=PythonExpression(["'3.5' if '", LaunchConfiguration('headless'), "' == 'true' else '7.0'"]),
            actions=[slam_launch],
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
            package='rm_parte2_jean',
            executable='click_goal_gui',
            output='screen',
            parameters=[{'use_sim_time': True}],
            condition=IfCondition(use_click_gui),
        ),
        Node(
            package='rm_parte2_jean',
            executable='parte2_jean_mission',
            output='screen',
            parameters=[{
                'use_sim_time': True,
                'lidar_max_range': LaunchConfiguration('lidar_max_range'),
                'inflation_radius': LaunchConfiguration('inflation_radius'),
                'control_point_d': LaunchConfiguration('control_point_d'),
                'kp_fl': LaunchConfiguration('kp_fl'),
                'auto_points': LaunchConfiguration('auto_points'),
                'num_auto_points': LaunchConfiguration('num_auto_points'),
                'wait_pause_s': LaunchConfiguration('wait_pause_s'),
                'start_always_origin': LaunchConfiguration('start_always_origin'),
            }],
        ),
    ])
