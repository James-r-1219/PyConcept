from setuptools import setup, find_packages

# 读取 README.md 作为 long_description
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# 读取 requirements.txt 中的依赖
def read_requirements():
    with open('requirements.txt', 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip() and not line.startswith('#')]

setup(
    name='pyconcept',
    version='0.1.0',
    author='[James-r-1219]',
    author_email='[jxchen6854@163.com]',
    description='A Python package for research concept evolution analysis and causal relationship mining using OpenAlex data.',
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/James-r-1219/PyConcept',
    packages=find_packages(include=['pyConcept', 'pyConcept.*', 'pyConcept.basic']),
    install_requires=read_requirements(),
    classifiers=[
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Information Analysis',
        'Topic :: Scientific/Engineering :: Artificial Intelligence'
    ],
    python_requires='>=3.8',
    include_package_data=True,

    package_data={
         'pyConcept': ['concept_cache.pkl','LICENSE']
     }
)

