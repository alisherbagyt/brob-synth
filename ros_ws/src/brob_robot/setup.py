"""brob_robot ament_python setup.

Installs URDFs, world, launch, config, and rviz files into the share directory
so ROS 2 can find them at runtime via `get_package_share_directory('brob_robot')`.
"""

from glob import glob

from setuptools import find_packages, setup

PACKAGE_NAME = "brob_robot"


def _files(folder: str) -> list[str]:
    return [p for p in glob(f"{folder}/*") if not p.endswith(".pyc")]


setup(
    name=PACKAGE_NAME,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
            [f"resource/{PACKAGE_NAME}"]),
        (f"share/{PACKAGE_NAME}", ["package.xml"]),
        (f"share/{PACKAGE_NAME}/urdf", _files("urdf")),
        (f"share/{PACKAGE_NAME}/worlds", _files("worlds")),
        (f"share/{PACKAGE_NAME}/launch", _files("launch")),
        (f"share/{PACKAGE_NAME}/config", _files("config")),
        (f"share/{PACKAGE_NAME}/rviz", _files("rviz")),
    ],
    install_requires=["setuptools", "pyyaml"],
    zip_safe=True,
    maintainer="Alisher",
    maintainer_email="alisherbagit17@gmail.com",
    description="Phase-6 TWIP description + urban arena + sim launch files.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            # No standalone Python nodes here; the package is description+launch only.
        ],
    },
)
