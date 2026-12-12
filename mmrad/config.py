"""Loading and basic validation of config.yaml."""
from pathlib import Path

import yaml

REQUIRED = ["paths", "reconstructions", "roi", "extraction", "robustness", "clinical"]
KNOWN_RECONSTRUCTIONS = {"conventional", "VMI40", "VMI80", "VMI120",
                         "CaSupp25", "CaSupp50", "CaSupp75", "CaSupp100"}


def load(path):
    """Read the YAML configuration and check required sections and reconstruction names."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Configuration {path} does not exist.")
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    missing = [key for key in REQUIRED if key not in cfg]
    if missing:
        raise SystemExit(f"Missing sections in {path}: {', '.join(missing)}")
    unknown = set(cfg["reconstructions"]) - KNOWN_RECONSTRUCTIONS
    if unknown:
        raise SystemExit(f"Unknown reconstructions in config: {', '.join(sorted(unknown))}")
    return cfg
