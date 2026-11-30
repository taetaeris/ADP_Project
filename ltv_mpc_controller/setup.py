from setuptools import setup
import os
from glob import glob

package_name = 'ltv_mpc_controller'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='team5',
    maintainer_email='team5@example.com',
    description='Linear time-varying MPC tracking the local planner trajectory',
    license='MIT',
    entry_points={'console_scripts': ['ltv_mpc = ltv_mpc_controller.ltv_mpc_node:main']},
)
