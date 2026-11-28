"""Inspect the same locally registered strategies offered by the workbench."""
import argparse
import json

from . import list_policies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List registered policy IDs, labels, and fingerprints.")
    show = commands.add_parser("show", help="Show one policy's public catalog entry.")
    show.add_argument("policy_id")
    args = parser.parse_args()
    policies = list_policies()
    if args.command == "list":
        result = [{key: item[key] for key in ("id", "label", "fingerprint")} for item in policies]
    else:
        result = next((item for item in policies if item["id"] == args.policy_id), None)
        if result is None:
            parser.error(f"Unknown registered policy: {args.policy_id}")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
