from setuptools import setup, find_packages

def get_requirements(file_path:str) -> list:
    with open(file_path) as file:
        requirements = file.readlines()
        requirements = [req.strip() for req in requirements if req.strip() and not req.startswith('-e .')]
    return requirements

setup(
    name="mlproject",
    version="0.1",
    author="Khumo",
    author_email="maropekhumoetsile@gmail.com",
    packages=find_packages(),
    install_requires=get_requirements('requirements.txt'),

)