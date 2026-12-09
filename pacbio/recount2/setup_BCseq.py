#to run setup, use the following command:
#python setup_BCseq.py build_ext --inplace
#https://cython.readthedocs.io/en/latest/src/quickstart/build.html

from setuptools import setup
from distutils.core import setup
from distutils.extension import Extension
from Cython.Build import cythonize
import numpy

setup(
   name="BCseq",
   ext_modules=cythonize(
       Extension(
           "BCseq", ["BCseq.pyx"],
           extra_compile_args=["-O3"],
           language="c++",
       ),
   ),
)
