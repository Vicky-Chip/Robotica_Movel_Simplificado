from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'rm_parte3_jean'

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
        (os.path.join('share', package_name, 'urdf'), glob('urdf/*.xacro')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='victorya',
    maintainer_email='victorya@todo.todo',
    description='Parte 3 (Jean): Navegação autônoma em ambiente desconhecido com nuvem de pontos LiDAR + linearização por ponto deslocado d.',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'parte3_jean_navigator = rm_parte3_jean.navigator_node:main',
        ],
    },
)
