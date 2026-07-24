from setuptools import setup, find_packages

setup(
    name="factcheck-pipeline",
    version="0.1",
    packages=find_packages(),
    install_requires=[
        "datasets==3.6.0",
        "huggingface_hub==0.36.2",
        "transformers==4.46.3",
        "torch>=2.0",
        "scikit-learn>=1.3",
        "scipy>=1.10",
        "numpy>=1.24",
        "accelerate>=0.30",
        "spacy>=3.7",
        "sentence-transformers>=2.2",
        "lightgbm>=4.0",
    ],
)
