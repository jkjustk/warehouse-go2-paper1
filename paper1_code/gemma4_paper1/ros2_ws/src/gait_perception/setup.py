import os
from glob import glob
from setuptools import setup

package_name = "gait_perception"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages",
         ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Gemma 4.0 Team",
    maintainer_email="research@example.org",
    description="Gait-conditioned multi-view LiDAR visibility perception (Paper 1).",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "high_state_adapter = gait_perception.high_state_adapter:main",
            "deskew_node = gait_perception.deskew_node:main",
            "gait_phase_node = gait_perception.gait_phase_node:main",
            "visibility_field_node = gait_perception.visibility_field_node:main",
            "metrics_node = gait_perception.metrics_node:main",
        ],
    },
)
