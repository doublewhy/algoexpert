"""Setup script for PyRIT-GCG package."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="pyrit-gcg",
    version="0.1.0",
    author="GCG-PyRIT Contributors",
    description="Greedy Coordinate Gradient attack implementation for PyRIT",
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Security",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    keywords="adversarial-attacks, gcg, pyrit, ai-security, red-teaming, language-models",
    project_urls={
        "Documentation": "https://github.com/yourusername/pyrit-gcg",
        "Source": "https://github.com/yourusername/pyrit-gcg",
        "PyRIT": "https://azure.github.io/PyRIT/",
        "Original nanoGCG": "https://github.com/GraySwanAI/nanoGCG",
    },
)
