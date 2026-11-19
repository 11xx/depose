"""Inspect transcription models and refresh public prices."""
from __future__ import annotations

import json
import sys

from .commands import Parser, emit, respond
from .domain import Processing, ProviderEnvelope, Status
from .provider import ProviderBounds, ProviderPolicy, provider_list
from .request import add_flags, flag_values
from .result import envelope_exit_code
from .setups import resolve
from .stage_tools import invalid

# The request fields `model list` prices and filters its routes by.
LISTING_FIELDS = ("routing.prefer", "routing.fallback", "routing.cloud", "routing.zdr", "routing.offline",
                  "cloud.max_cost_usd", "cloud.price_max_age_days", "local.gpu_memory_margin_mb")


def add_listing_flags(parser):
    parser.add_argument("--json", action="store_true", help="Print the route inventory as JSON")
    parser.add_argument("--duration-seconds", type=float, default=0, help="Audio duration used for estimates")
    add_flags(parser, only=LISTING_FIELDS)
    parser.add_argument("--limit", type=int, default=20, help="Maximum routes per page")
    parser.add_argument("--cursor", help="Continue a previous page in the same scope")


def listing(args, *, operation="model list"):
    policy = ProviderPolicy(resolve(setup="cli", call=flag_values(args)))
    return provider_list(policy, args.duration_seconds, bounds=ProviderBounds(args.limit, args.cursor), operation=operation)


def render_listing(result):
    data = result.data
    lines = [f"{result.counts['returned']} of {result.counts['total']} routes ({result.counts['eligible']} eligible)"]
    for route in data["routes"]:
        status = "eligible" if route["eligible"] else ", ".join(route["reasons"])
        lines.append(f"{route['id']}  {status}")
    if data["next_cursor"]:
        lines.append(f"Next page: --cursor {data['next_cursor']}")
    return "\n".join(lines)


def show(args):
    from .catalog import catalog_digest, read_view
    from .catalog.features import support_matrix

    matrix = support_matrix()
    identity = args.id
    parts = identity.split(":", 3)
    if len(parts) == 4 and parts[0] == "local" and parts[2] in ("cpu", "cuda"):
        identity = ":".join((parts[0], parts[1], parts[3]))
    if identity not in matrix:
        raise invalid("model", "Use an exact catalog model ID shown by model list or model compare")
    features = matrix[identity]
    document = {"schema": "ai-transcribe-feature-catalog/1", "catalog_sha256": str(catalog_digest()),
                "routes": {args.id: features}}
    candidate = next((row for row in read_view().rows if f"{row.backend}:{row.model}" == args.id), None)
    if candidate is not None:
        document["price"] = {"usd_per_1000min": candidate.usd_per_1000min, "observed_on": candidate.price_observed_on}
    if args.json:
        print(json.dumps(document, ensure_ascii=False, allow_nan=False))
    else:
        print(next(iter(document["routes"])))
        if price := document.get("price"):
            amount = price["usd_per_1000min"]
            if amount is not None:
                print(f"  Standard price  ${amount:g}/1000 min ({price['observed_on']})")
        for name, value in features.items():
            print(f"  {name:16} {value['status']:12} {value['output_scope'] or ''}")
    return 0


def compare(args):
    from .catalog.presets import comparison, format_presets

    document = comparison()
    print(json.dumps(document, ensure_ascii=False, allow_nan=False) if args.json else format_presets(document))
    return 0


def main(argv):
    from .keys import adopt_environment

    adopt_environment()

    def action():
        parser = Parser(prog="ai-transcribe model", description="Transcription models and public prices.")
        commands = parser.add_subparsers(dest="command")
        add_listing_flags(commands.add_parser("list", help="List routes and their local eligibility"))
        details = commands.add_parser("show", help="Show one exact catalog model's capabilities")
        details.add_argument("id")
        details.add_argument("--json", action="store_true", help="Print the model's capabilities as JSON")
        comparison = commands.add_parser("compare", help="Compare catalog prices, benchmarks and presets")
        comparison.add_argument("--json", action="store_true", help="Print the comparison as JSON")
        commands.add_parser("refresh", help="Verify public OpenRouter duration prices and update local state")
        args = parser.parse_args(argv)
        if args.command is None:
            parser.print_help()
            return 0
        if args.command == "refresh":
            from .catalog.refresh import refresh
            return refresh()
        return {"list": listing, "show": show, "compare": compare}[args.command](args)

    verb = argv[0] if argv and argv[0] in ("list", "show", "compare", "refresh") else None
    result = respond(f"model {verb}" if verb else "model", action)
    if isinstance(result, int):
        return result
    if not isinstance(result, ProviderEnvelope):
        if verb != "list" or "--json" not in argv:
            return emit(result, "--json" in argv)
        status = Processing.CANCELLED if result.status == "cancelled" else Processing.FAILED
        result = ProviderEnvelope(result.operation, status=Status(status), problems=result.problems)
    code = envelope_exit_code(result)
    if "--json" in argv:
        print(result.to_bytes().decode(), end="")
    elif code == 0:
        print(render_listing(result))
    else:
        for problem in result.problems:
            print(f"ai-transcribe: {problem.code.value}: {problem.message}", file=sys.stderr)
    return code
