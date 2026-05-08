"""brob_policy ament_python setup.

Exposes a single console script `policy_node` that boots the steering-policy
inference node implemented in `src/brob/ros/policy_node.py` (the diploma's
main brob package, installed editable in the brob venv).
"""

from glob import glob

from setuptools import find_packages, setup

PACKAGE_NAME = "brob_policy"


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
        (f"share/{PACKAGE_NAME}/launch", _files("launch")),
        (f"share/{PACKAGE_NAME}/config", _files("config")),
    ],
    install_requires=["setuptools", "pyyaml"],
    zip_safe=True,
    maintainer="Alisher",
    maintainer_email="alisherbagit17@gmail.com",
    description="Phase-6 ROS 2 wrapper for the steering policy.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "policy_node = brob_policy.policy_node_entry:main",
        ],
    },
)
