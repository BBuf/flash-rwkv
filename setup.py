import os
import sys
import sysconfig
import shutil
from setuptools import setup, find_packages

setup(
    name="flash_rwkv",
    version="0.3.0",
    description="RWKV5 and RWKV6 CUDA linear attention operators for PyTorch",
    long_description=(
        "Install with `python -m pip install flash-rwkv` in a CUDA-enabled PyTorch "
        "environment with a matching CUDA toolkit, a C++ compiler and Ninja. "
        "Import `rwkv5_cuda_linear_attention` or `rwkv6_cuda_linear_attention` "
        "from `flash_rwkv`. See the [tensor layouts, working calls and archived "
        "profiles](https://github.com/BBuf/flash-rwkv#install-and-call-an-operator)."
    ),
    long_description_content_type="text/markdown",
    url="https://github.com/BBuf/flash-rwkv",
    packages=find_packages(),
    package_data={
        'flash_rwkv': ['rwkv5/*.cu', 'rwkv5/*.cpp', 'rwkv6/*.cu', 'rwkv6/*.cpp'],
    },
    ext_modules=[],
    install_requires=[
        "torch>=1.13.0"
    ]
)
