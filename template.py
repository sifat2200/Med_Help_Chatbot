"""Project scaffolding helper (original utility, updated to match the real layout).

Creates any missing project folders/files without overwriting existing content.
"""
import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(asctime)s]: %(message)s:")

list_of_files = [
    "src/__init__.py",
    "src/config.py",
    "src/helper.py",
    "src/prompt.py",
    "src/safety.py",
    "src/memory.py",
    "src/retrieval.py",
    "src/citations.py",
    "src/llm.py",
    "src/rag.py",
    "src/logging_setup.py",
    "app.py",
    "store_index.py",
    "setup.py",
    ".env.example",
    "data/.gitkeep",
    "model/.gitkeep",
    "static/.gitkeep",
    "templates/chat.html",
    "tests/__init__.py",
    "evaluation/__init__.py",
    "research/trials.ipynb",
]

for filepath in list_of_files:
    filepath = Path(filepath)
    filedir, filename = os.path.split(filepath)
    if filedir != "":
        os.makedirs(filedir, exist_ok=True)
    if not os.path.exists(filepath):
        with open(filepath, "w", encoding="utf-8"):
            pass
        logging.info(f"Creating empty file: {filepath}")
    else:
        logging.info(f"{filename} already exists")
