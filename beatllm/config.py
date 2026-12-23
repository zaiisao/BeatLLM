"""Experiment settings are ordinary YAML files."""
import os
from pathlib import Path
import yaml


def load_config(path):
    return yaml.safe_load(os.path.expandvars(Path(path).read_text()))
