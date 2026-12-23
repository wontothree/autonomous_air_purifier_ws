from glob import glob
import os
from pathlib import Path

from setuptools import find_packages, setup

package_name = 'self_drive_sim'


def small_house_files():
    """Share the portable archive's allowlist with the ROS installer."""
    data = []
    resources = {}
    entries = Path('small_house/deploy/source-files.txt').read_text().splitlines()
    for name in entries:
        path = Path(name)
        if path.parts[0] == package_name:
            if path.suffix != '.py' or name.endswith('.launch.py'):
                data.append(path.relative_to(package_name).as_posix())
        else:
            destination = str(Path('share') / package_name / path.parent)
            resources.setdefault(destination, []).append(name)
    return data, sorted(resources.items())


package_files, support_files = small_house_files()
launch_files = [f for f in glob('launch/*') if os.path.isfile(f)]

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    package_data={package_name: package_files},
    data_files=[
        *support_files,
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'agent'), glob('agent/*')),
        (os.path.join('share', package_name, 'launch'), launch_files),
        (os.path.join('share', package_name, 'worlds'), glob('worlds/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='ms.kang@elicer.com',
    description='TODO: Package description',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            f'actor_collision = {package_name}.actor_collision:main',
            f'train = {package_name}.train:main',
            f'test = {package_name}.test:main',
            f'nav2 = {package_name}.nav2:main',
            f'debug = {package_name}.debug:main',
        ],
    },
)
