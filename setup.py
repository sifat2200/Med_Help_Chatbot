from setuptools import find_packages, setup

setup(
    name="MedHelp",
    version="0.1.0",
    author="Md. Shefatullah Bin Sadik",
    author_email="shefatullah.sadik@northsouth.edu",
    packages=find_packages(exclude=("tests", "tests.*", "evaluation", "evaluation.*")),
    python_requires=">=3.10",
    install_requires=[
        "langchain==0.2.3",
        "langchain-community>=0.2.4,<0.3",
        "pinecone-client==3.1.0",
        "python-dotenv",
        "sentence-transformers==2.6.1",
        "ctransformers==0.2.27",
        "flask>=3.0,<4",
        "pypdf",
    ],
)
