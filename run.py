"""Single entry point of the mm-radiomics pipeline.

    python run.py --config config.yaml            # full run
    python run.py --config config.yaml --check    # check inputs only
    python run.py --config config.yaml --step extract
"""
import argparse
import sys

from mmrad import clinical, config, extract, implants, inventory, report, robustness

STEPS = {
    "inventory": inventory.run,
    "implants": implants.run,
    "extract": extract.run,
    "robustness": robustness.run,
    "clinical": clinical.run,
    "report": report.run,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Radiomics pipeline for Spinal-Multiple-Myeloma-SEG")
    parser.add_argument("--config", default="config.yaml", help="path to the configuration (default config.yaml)")
    parser.add_argument("--check", action="store_true", help="only check the inputs, compute nothing")
    parser.add_argument("--step", choices=list(STEPS), help="run a single step")
    args = parser.parse_args(argv)

    cfg = config.load(args.config)

    if args.check:
        inventory.run(cfg, check_only=True)
        return 0

    steps = [args.step] if args.step else list(STEPS)
    for name in steps:
        print(f"== step: {name}")
        STEPS[name](cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
