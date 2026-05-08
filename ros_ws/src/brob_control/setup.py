"""brob_control ament_python setup.

Exports two console scripts:
    balance_node     -- cascaded PID balance ROS node (full-physics TWIP)
    pid_smoke        -- offline smoke test for the PID classes
"""

from glob import glob

from setuptools import find_packages, setup

PACKAGE_NAME = "brob_control"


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
        (f"share/{PACKAGE_NAME}/config", _files("config")),
    ],
    install_requires=["setuptools", "pyyaml"],
    zip_safe=True,
    maintainer="Alisher",
    maintainer_email="alisherbagit17@gmail.com",
    description="Phase-6 cascaded-PID balance controller for the full-physics TWIP.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "balance_node = brob_control.balance_node:main",
            "pid_smoke    = brob_control.pid:_smoke_main",
        ],
    },
)
