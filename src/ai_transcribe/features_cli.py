"""Offline discovery of dated native feature support, without dispatch."""
from __future__ import annotations

import argparse
import json

from .catalog import catalog_digest
from .catalog.features import support_matrix


def main(argv=None):
    from . import keys
    keys.adopt_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Exact backend:model or local:engine:model catalog identity")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    routes = support_matrix()
    if args.model:
        if args.model not in routes:
            parser.error("model is absent from the feature catalog")
        routes = {args.model: routes[args.model]}
    result = {"schema": "ai-transcribe-feature-catalog/1", "catalog_sha256": str(catalog_digest()), "routes": routes}
    if args.json:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    else:
        for route, features in routes.items():
            print(route)
            for name, value in features.items():
                print(f"  {name:16} {value['status']:12} {value['output_scope'] or ''}")
        print("Qualified describes only the retained request shape; documented options are unavailable.")
        print("Contract features follow ai-transcribe's own request or engine contract.")
    return 0
