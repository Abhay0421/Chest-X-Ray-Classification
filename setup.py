from setuptools import setup, find_packages

setup(
    name='mini_project',
    version='0.1.0',
    packages=find_packages(),
    py_modules=['mini_project'],
    install_requires=[
        # Dependencies from requirements.txt will be read automatically if needed
    ],
    entry_points={
        'console_scripts': [
            'mini_project=mini_project:main',
        ],
    },
    author='Your Name',
    description='A mini project converted from Jupyter Notebook',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    url='https://github.com/yourusername/mini_project',
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
    ],
)
