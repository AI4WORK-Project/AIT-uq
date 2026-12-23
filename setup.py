from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements from Requirements.txt
with open("Requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="mccp-lib",
    version="0.1.0",
    author="Alexia Toumpa",
    author_email="alexia.toumpa@york.ac.uk",
    description="Monte Carlo Conformal Prediction Library for Computer Vision and Machine Learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/alexiatoumpa/mccp_lib",
    project_urls={
        "Bug Tracker": "https://github.com/alexiatoumpa/mccp_lib/issues",
        "Documentation": "https://github.com/alexiatoumpa/mccp_lib",
        "Source Code": "https://github.com/alexiatoumpa/mccp_lib",
    },
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
            "black>=22.0.0",
            "flake8>=5.0.0",
            "mypy>=1.0.0",
            "jupyter>=1.0.0",
        ],
    },
    include_package_data=True,
    package_data={
        "mccp_lib": [
            "configs/*.yaml",
            "configs/*.json",
        ],
    },
    entry_points={
        "console_scripts": [
            "mccp-run=mccp_lib.scripts.run_mccp:main",
            "mccp-vis=mccp_lib.scripts.vis_detection_outputs:main",
        ],
    },
)