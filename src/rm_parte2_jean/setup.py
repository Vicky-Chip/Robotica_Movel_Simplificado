from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'rm_parte2_jean'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.xacro')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='victorya',
    maintainer_email='victorya@todo.todo',
    description='Parte 2 (Jean): SLAM 2m + A* vs Wavefront com Linearização por Ponto Deslocado d.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'parte2_jean_mission = rm_parte2_jean.mission_node:main',
            'click_goal_gui = rm_parte2_jean.click_goal_gui:main',
        ],
    },
)
