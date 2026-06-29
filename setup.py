from setuptools import setup, find_packages

setup(
    name="chem-collab",
    version="1.0.0",
    description="Large-Small Model Collaborative Architecture for Molecular Property Prediction",
    packages=find_packages(include=["chem_agent", "chem_agent.*"]),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.3.0",
        "rdkit>=2023.03.0",
        "joblib>=1.3.0",
        "matplotlib>=3.7.0",
        "openpyxl>=3.1.0",
    ],
)
