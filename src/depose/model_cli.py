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


def listing(args):
    if getattr(args, "published", False):
        from .catalog.published import format_inventory, inventory

        if args.cursor or args.duration_seconds or args.limit != 20 or flag_values(args):
            raise invalid("published", "The complete published inventory takes no eligibility filters or pagination")
        rows = inventory()
        print(json.dumps(rows, ensure_ascii=False) if args.json else "\n".join(format_inventory(rows)))
        return 0
    policy = ProviderPolicy(resolve(setup="cli", call=flag_values(args)))
    return provider_list(policy, args.duration_seconds, bounds=ProviderBounds(args.limit, args.cursor))


def render_listing(result):
    data = result.data
    lines = [f"{result.counts['returned']} of {result.counts['total']} routes ({result.counts['eligible']} eligible)"]
    for route in data["routes"]:
        status = "eligible" if route["eligible"] else ", ".join(route["reasons"])
        lines.append(f"{route['id']}  {status}")
    if data["next_cursor"]:
        lines.append(f"Next page: --cursor {data['next_cursor']}")
    lines.append("OpenRouter file and live models: depose model list --published")
    lines.append("Local setup and downloads: depose model local")
    return "\n".join(lines)


def show(args):
    from .catalog import LOCAL_CANDIDATES, catalog_digest, read_view
    from .catalog.features import support_matrix
    from .catalog.install import RELEASES, WEIGHT_BYTES
    from .local.families import FAST_MODEL, profiles

    matrix = support_matrix()
    name = FAST_MODEL if args.id == "fast" else args.id
    identity = f"local:{RELEASES[name][0]}:{name}" if name in RELEASES else name
    parts = identity.split(":", 3)
    if len(parts) == 4 and parts[0] == "local" and parts[2] in ("cpu", "cuda"):
        identity = ":".join((parts[0], parts[1], parts[3]))
        if parts[2] not in profiles(parts[1]):
            raise invalid("model", f"{parts[1]} requires CUDA")
    from .catalog.published import format_inventory, inventory
    published = next((row for row in inventory() if row["id"] == identity), None)
    if published and identity not in matrix:
        print(json.dumps(published, ensure_ascii=False) if args.json else "\n".join(format_inventory([published])))
        return 0
    if identity not in matrix:
        raise invalid("model", "Use an exact catalog model ID shown by model list or model compare")
    features = matrix[identity]
    document = {"schema": "ai-transcribe-feature-catalog/1", "catalog_sha256": str(catalog_digest()),
                "routes": {args.id: features}}
    local = next((row for row in LOCAL_CANDIDATES if identity == f"local:{row.engine}:{row.model}"), None)
    if local and local.model in RELEASES:
        engine, repo, revision = RELEASES[local.model]
        document["local"] = {"model": local.model, "engine": engine, "repo": repo, "revision": revision,
                             "model_bytes": WEIGHT_BYTES[local.model], "profiles": profiles(engine),
                             "languages": local.languages, "qualification": local.qualification,
                             "provider_cost_usd": 0, "auto_select": local.auto_select}
    candidate = next((row for row in read_view().rows if f"{row.backend}:{row.model}" == args.id), None)
    if candidate is not None:
        document["price"] = {"usd_per_1000min": candidate.usd_per_1000min, "observed_on": candidate.price_observed_on}
    if published:
        document["published"] = published
    if args.json:
        print(json.dumps(document, ensure_ascii=False, allow_nan=False))
    else:
        print(next(iter(document["routes"])))
        if published:
            print("\n".join(format_inventory([published])))
        if release := document.get("local"):
            print(f"  {local.label} ({', '.join(release['profiles'])}), no provider fee")
            print(f"  {release['repo']} @ {release['revision']}")
            print(f"  Catalog languages: {', '.join(local.languages or ())}")
            profile = f" --profile {parts[2]}" if len(parts) == 4 else ""
            print(f"  Install: depose model install {local.model}{profile}")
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
    from .local.install import add_commands, manage

    adopt_environment()

    def action():
        parser = Parser(prog="depose model", description="Transcription models and public prices.")
        commands = parser.add_subparsers(dest="command")
        add_commands(commands)
        routes = commands.add_parser("list", help="List routes and their local eligibility")
        add_listing_flags(routes)
        routes.add_argument("--published", action="store_true", help="Show the published OpenRouter file and live rankings")
        details = commands.add_parser("show", help="Show a local name or exact catalog route and its capabilities")
        details.add_argument("id")
        details.add_argument("--json", action="store_true", help="Print the model's capabilities as JSON")
        comparison = commands.add_parser("compare", help="Compare catalog prices, benchmarks and presets")
        comparison.add_argument("--json", action="store_true", help="Print the comparison as JSON")
        commands.add_parser("refresh", help="Verify public OpenRouter duration prices and update local state")
        args = parser.parse_args(argv)
        if args.command is None:
            parser.print_help()
            return 0
        if args.command in ("local", "install", "update"):
            return manage(args)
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
            print(f"depose: {problem.code.value}: {problem.message}", file=sys.stderr)
    return code
