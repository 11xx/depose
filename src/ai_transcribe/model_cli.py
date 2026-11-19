"""Inspect transcription models and refresh public prices."""
from __future__ import annotations

from .commands import Parser, respond
from .domain import ProviderEnvelope, Status, Processing
from .provider import ProviderBounds, ProviderPolicy, provider_list
from .request import add_flags, flag_values
from .result import envelope_exit_code
from .setups import resolve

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


def main(argv):
    from .commands import emit
    from .keys import adopt_environment

    adopt_environment()

    def action():
        parser = Parser(prog="ai-transcribe model", description="Transcription models and public prices.")
        commands = parser.add_subparsers(dest="command")
        add_listing_flags(commands.add_parser("list", help="List routes and their local eligibility"))
        commands.add_parser("refresh", help="Verify public OpenRouter duration prices and update local state")
        args = parser.parse_args(argv)
        if args.command is None:
            parser.print_help()
            return 0
        if args.command == "refresh":
            from .catalog.refresh import refresh
            return refresh()
        return listing(args)

    result = respond("model list" if argv[:1] == ["list"] else "model", action)
    if isinstance(result, int):
        return result
    if not isinstance(result, ProviderEnvelope):
        if "--json" not in argv:
            return emit(result, False)
        status = Processing.CANCELLED if result.status == "cancelled" else Processing.FAILED
        result = ProviderEnvelope(result.operation, status=Status(status), problems=result.problems)
    code = envelope_exit_code(result)
    if "--json" in argv:
        print(result.to_bytes().decode(), end="")
    elif code == 0:
        print(render_listing(result))
    else:
        import sys
        for problem in result.problems:
            print(f"ai-transcribe: {problem.code.value}: {problem.message}", file=sys.stderr)
    return code
