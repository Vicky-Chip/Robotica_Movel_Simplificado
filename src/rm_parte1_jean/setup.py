from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'rm_parte1_jean'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*.sdf')),
        (os.path.join('share', package_name, 'rviz'), glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='victorya',
    maintainer_email='victorya@todo.todo',
    description='Parte 1 (Jean): Rastreamento das 5 trajetórias com Linearização por Realimentação de Ponto Deslocado d.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'trajectory_follower = rm_parte1_jean.trajectory_follower:main',
        ],
    },
)
