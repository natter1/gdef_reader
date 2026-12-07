import pathlib
from setuptools import setup

# The directory containing this file
root_path = pathlib.Path(__file__).parent
long_description = (root_path / "README.rst").read_text()

setup(
    name='GDEFReader',
    version='0.0.1a42',
    packages=['gdef_reader', 'gdef_reporter', 'afm_tools'],
    url='https://github.com/natter1/gdef_reader',
    license='MIT',
    author='Nathanael Jöhrmann',
    author_email='',
    description='Tool to read/process *.gdf AFM measurement files',
    long_description=long_description,
    install_requires=[
        'matplotlib>=3.9',
        'numpy>=2.1',
        'scipy>=1.14',
        'pypng',
        'python-pptx-interface',
    ],
    python_requires=">=3.13"
)
# python-pptx-interface