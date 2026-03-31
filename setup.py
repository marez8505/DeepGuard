"""
DeepGuard setup.py
"""

from setuptools import setup, find_packages
import os

# Read README for long description
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(here, "README.md"), encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="deepguard",
    version="1.0.0",
    author="Edward Marez",
    author_email="edward.marez@example.com",
    description=(
        "AI-Generated Content Detection Toolkit — identifies LLM-generated phishing text, "
        "deepfake audio signatures, AI-generated images, and synthetic social media profiles."
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/edwardmarez/deepguard",
    packages=find_packages(exclude=["tests", "tests.*", "sample_data"]),
    package_data={
        "deepguard": ["*.py"],
        "models": ["*.json", "README.md"],
    },
    include_package_data=True,
    python_requires=">=3.8",
    install_requires=[
        # All core dependencies are Python stdlib
        # No required external packages
    ],
    extras_require={
        "reports": ["jinja2>=3.1.0"],
        "images": ["Pillow>=9.0.0"],
        "full": ["jinja2>=3.1.0", "Pillow>=9.0.0"],
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "deepguard=deepguard.main:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Information Technology",
        "Intended Audience :: Science/Research",
        "Topic :: Security",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Text Processing :: Linguistic",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
    ],
    keywords=[
        "deepfake", "AI detection", "phishing", "LLM detection",
        "synthetic media", "cybersecurity", "forensics",
        "text analysis", "audio analysis", "image analysis",
        "fake profile detection", "disinformation"
    ],
    project_urls={
        "Bug Reports": "https://github.com/edwardmarez/deepguard/issues",
        "Source": "https://github.com/edwardmarez/deepguard",
        "Documentation": "https://github.com/edwardmarez/deepguard#readme",
    },
)
