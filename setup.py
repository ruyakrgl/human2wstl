#!/usr/bin/env python3
"""
Setup script for WSTL-GP: Weighted Signal Temporal Logic with Gurobi Programming
"""

import os

from setuptools import find_packages, setup

# Read the contents of README file
this_directory = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(this_directory, "README.md"), encoding="utf-8") as f:
    long_description = f.read()


# Read requirements
def read_requirements(filename):
    with open(filename) as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


requirements = read_requirements("requirements.txt")
dev_requirements = read_requirements("requirements-dev.txt")

setup(
    name="wstlgp",
    version="1.0.0",
    author="Ruya Karagulle",
    author_email="ruyakrgl@umich.edu",
    description="Weighted Signal Temporal Logic with Gurobi Programming",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/ruyakrgl/human2wstl",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": dev_requirements,
    },
    include_package_data=True,
    zip_safe=False,
)
