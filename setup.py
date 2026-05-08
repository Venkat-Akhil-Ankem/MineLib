from setuptools import setup, find_packages

setup(
    name="minelib-optimization",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Optimization framework for MineLib open-pit mine scheduling problems",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/YOUR_USERNAME/minelib-optimization",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "pulp>=2.7.0",
        "networkx>=3.1",
        "matplotlib>=3.7.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
        "click>=8.1.0",
        "loguru>=0.7.0",
        "rich>=13.0.0",
        "requests>=2.31.0",
        "joblib>=1.3.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Intended Audience :: Science/Research",
    ],
    entry_points={
        "console_scripts": [
            "minelib-upit=scripts.run_upit:main",
            "minelib-pcpsp=scripts.run_pcpsp:main",
            "minelib-benchmark=scripts.benchmark:main",
        ],
    },
)
