from setuptools import setup, find_packages

setup(
    name="thermal_engine",
    version="1.0.0",
    description="Baghewala Heavy Oil CSS Thermal/Reservoir Digital Twin Model",
    author="SIH 2026 Team",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "scipy",
        "matplotlib",
    ],
    python_requires=">=3.8",
)
