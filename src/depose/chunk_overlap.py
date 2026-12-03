"""Conservative text ownership over shared chunk input context."""
from __future__ import annotations

import math
import unicodedata

RULE = "normalized-local-boundary-alignment/2"
NUMBERS = {
    "en": dict(zip(("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                    "fourteen fifteen sixteen seventeen eighteen nineteen twenty").split(), map(str, range(21)))),
    "pt": dict(zip(("zero um dois três quatro cinco seis sete oito nove dez onze doze treze catorze "
                    "quinze dezesseis dezessete dezoito dezenove vinte").split(), map(str, range(21)))),
}
NUMBERS["en"].update(zip("thirty forty fifty sixty seventy eighty ninety".split(), map(str, range(30, 100, 10))))
NUMBERS["pt"].update(zip("trinta quarenta cinquenta sessenta setenta oitenta noventa".split(), map(str, range(30, 100, 10))))
NUMBERS["pt"].update(uma="1", duas="2", quatorze="14", dezasseis="16", dezassete="17", dezanove="19")
COMMON = set(("a an the and or but is are was be it its this that what you your to of in on for with as at "
              "we they he she i do not where can how o os a as um uma e ou mas é são de da do das dos em no na nos nas "
              "que se eu tu você ele ela eles elas nós para por com isso isto como").split())


def _cjk(char):
    code = ord(char)
    return (0x3400 <= code <= 0x9fff or 0x20000 <= code <= 0x323af or 0xf900 <= code <= 0xfaff
            or 0x3040 <= code <= 0x30ff or 0xff66 <= code <= 0xff9d or 0xac00 <= code <= 0xd7af)


def tokens(text, language=None):
    units, start = [], None

    def word(end):
        if start is not None:
            units.append((unicodedata.normalize("NFKC", text[start:end]).casefold(), start, end))

    for index, char in enumerate(text):
        if _cjk(char):
            word(index)
            start = None
            units.append((unicodedata.normalize("NFKC", char).casefold(), index, index + 1))
        elif unicodedata.category(char)[0] in "LNM":
            if start is None:
                start = index
        else:
            word(index)
            start = None
    word(len(text))
    numbers = NUMBERS.get((language or "").split("-")[0], {})
    return [(numbers.get(unit, (unit.lstrip("0") or "0") if unit.isascii() and unit.isdigit() else unit), start, end)
            for unit, start, end in units]


def _duration(units):
    return sum(1 / (16 if any(_cjk(char) for char in unit) else 8) for unit, _, _ in units)


def _search_limit(shared, cjk):
    return min(64 if cjk else 32, math.floor(shared * (16 if cjk else 8)))


def _runs(tail, head, limit):
    candidates = []
    for trailing in range(min(2, len(tail))):
        end = len(tail) - trailing
        for leading in range(min(4, len(head))):
            size = 0
            for width in range(1, min(limit - leading, end, len(head) - leading) + 1):
                if tail[end - width:end] == head[leading:leading + width]:
                    size = width
            if size:
                candidates.append((size, -trailing, -leading))
    return sorted(candidates, reverse=True)


def _repetitive(phrase, tail, head, cjk):
    def occurrences(units, motif):
        starts = [i for i in range(len(units) - len(motif) + 1) if units[i:i + len(motif)] == motif]
        return bool(starts) and starts[-1] - starts[0] >= len(motif)

    for width in (range(4, 5) if cjk else range(3, min(6, len(phrase)) + 1)):
        for index in range(len(phrase) - width + 1):
            motif = phrase[index:index + width]
            if not cjk and sum(unit not in COMMON and not unit.isdigit() for unit in motif) < 2:
                continue
            if occurrences(tail, motif) or occurrences(head, motif):
                return True
    if not cjk:
        return any(all(unit not in COMMON and not unit.isdigit() for unit in phrase[i:i + 2])
                   and occurrences(tail, phrase[i:i + 2]) and occurrences(head, phrase[i:i + 2])
                   for i in range(len(phrase) - 1))
    return False


def _replay_recorded_cut(left, right, a, b, shared, prior, fallback_language):
    if (not isinstance(prior, dict) or prior.get("merged") is not True
            or prior.get("reason") != "bounded-local-alignment"
            or prior.get("owner") != left.id
            or prior.get("left") not in (None, left.id)
            or prior.get("right") not in (None, right.id)
            or prior.get("retained_left_units") is not None):
        return None
    if "shared_input_seconds" in prior and prior["shared_input_seconds"] != shared:
        return None
    phrase = prior.get("normalized_units")
    if not isinstance(phrase, (list, tuple)) or not phrase or not all(isinstance(u, str) and u for u in phrase):
        return None
    phrase = list(phrase)
    trailing = prior.get("left_trailing_units", 0)
    leading = prior.get("right_leading_units", 0)
    cut = prior.get("right_prefix_characters")
    removed = prior.get("removed_right_prefix")
    if (type(trailing) is not int or trailing < 0
            or type(leading) is not int or leading < 0
            or type(cut) is not int or not (0 < cut < len(b))
            or not isinstance(removed, str) or len(removed) != cut
            or not b.startswith(removed) or not b[cut:].strip()):
        return None
    boundary_language = prior["language"] if "language" in prior else fallback_language
    tail, head = tokens(a, boundary_language), tokens(b, boundary_language)
    matched = len(phrase)
    left_end = len(tail) - trailing
    left_start = left_end - matched
    right_end = leading + matched
    if (left_start <= 0 or right_end >= len(head)
            or [t[0] for t in tail[left_start:left_end]] != phrase
            or [t[0] for t in head[leading:right_end]] != phrase
            or head[right_end][1] != cut):
        return None
    left_tail = a[tail[left_start][1]:]
    if "left_tail" in prior and left_tail != prior["left_tail"]:
        return None
    cjk = any(_cjk(char) for unit, _, _ in (*tail[-48:], *head[:48]) for char in unit)
    limit = _search_limit(shared, cjk)
    recorded_limit = prior.get("recorded_max_units", prior.get("max_units", limit))
    if (type(recorded_limit) is not int or recorded_limit not in (_search_limit(shared, False), _search_limit(shared, True))
            or matched + trailing > recorded_limit or right_end > recorded_limit):
        return None
    density = (len(tail) / (left.input_end - left.input_start)
               + len(head) / (right.input_end - right.input_start)) / 2
    expected = shared * min(16 if cjk else 8, density)
    required = max(4 if cjk else 3, math.ceil(.55 * expected))
    tail_window, head_window = tail[-limit:], head[:limit]
    decision = dict(prior)
    if recorded_limit != limit:
        decision["recorded_max_units"] = recorded_limit
    else:
        decision.pop("recorded_max_units", None)
    decision.update(
        left=left.id, right=right.id, rule=RULE, shared_input_seconds=shared,
        merged=True, reason="bounded-local-alignment", owner=left.id,
        language=boundary_language,
        unit_kind="cjk-character" if cjk else "word", max_units=limit,
        expected_shared_units=expected, required_units=required, threshold_fraction=.55,
        left_window=a[tail_window[0][1]:] if tail_window else "",
        right_window=b[:head_window[-1][2]] if head_window else "",
        matched_units=matched, left_trailing_units=trailing, right_leading_units=leading,
        normalized_units=phrase, left_tail=left_tail,
        removed_right_prefix=removed, right_prefix_characters=cut,
    )
    return cut, decision


def own_chunk_text(chunks, texts, *, language=None, prior_boundaries=None):
    """Return prefix character cuts and a decision for every adjacent core.

    A null text excludes a chunk whose output is missing, incomplete or timed.
    Cuts refer to the supplied strings; those strings remain untouched.
    When ``prior_boundaries`` supplies a proven coarse cut for an eligible pair,
    that cut is replayed in its original decision language if its offsets,
    recorded phrase ownership, and surrounding text remain valid.
    """
    cuts, decisions = {}, []
    for left, right in zip(chunks, chunks[1:]):
        shared = max(0, min(left.input_end, right.input_end) - max(left.input_start, right.input_start))
        decision = {"left": left.id, "right": right.id, "rule": RULE,
                    "shared_input_seconds": shared, "merged": False}
        decisions.append(decision)
        a, b = texts.get(left.id), texts.get(right.id)
        if left.core_end != right.core_start:
            decision["reason"] = "nonadjacent-cores"
            continue
        if not shared:
            decision["reason"] = "no-shared-input"
            continue
        if a is None or b is None:
            decision["reason"] = "missing-incomplete-or-timed-output"
            continue
        a = a[cuts.get(left.id, 0):]
        if not a.strip() or not b.strip():
            decision["reason"] = "empty-output"
            continue
        replayed = _replay_recorded_cut(
            left, right, a, b, shared,
            prior_boundaries.get((left.id, right.id)) if prior_boundaries else None,
            language,
        )
        if replayed is not None:
            cut, replayed_decision = replayed
            cuts[right.id] = cut
            decisions[-1] = replayed_decision
            continue
        tail, head = tokens(a, language), tokens(b, language)
        cjk = any(_cjk(char) for unit, _, _ in (*tail[-48:], *head[:48]) for char in unit)
        limit = _search_limit(shared, cjk)
        density = (len(tail) / (left.input_end - left.input_start)
                   + len(head) / (right.input_end - right.input_start)) / 2
        expected = shared * min(16 if cjk else 8, density)
        required = max(4 if cjk else 3, math.ceil(.55 * expected))
        tail_window, head_window = tail[-limit:] if limit else [], head[:limit]
        decision.update(unit_kind="cjk-character" if cjk else "word", max_units=limit,
                        language=language, expected_shared_units=expected, required_units=required,
                        threshold_fraction=.55, left_window=a[tail_window[0][1]:] if tail_window else "",
                        right_window=b[:head_window[-1][2]] if head_window else "")
        runs = _runs([t[0] for t in tail_window], [t[0] for t in head_window], limit)
        matched, trailing, leading = runs[0] if runs else (0, 0, 0)
        trailing, leading = -trailing, -leading
        left_end, right_end = len(tail) - trailing, leading + matched
        phrase = [t[0] for t in head[leading:right_end]]
        decision.update(matched_units=matched, left_trailing_units=trailing, right_leading_units=leading)
        left_start = left_end - matched
        if _duration(head[:right_end]) > shared or _duration(tail[left_start:]) > shared:
            decision["reason"] = "alignment-exceeds-window"
            continue
        if (matched and (leading and left_start and tail[left_start - 1][0] == head[leading - 1][0]
                         or trailing and right_end < len(head) and tail[left_end][0] == head[right_end][0])):
            decision["reason"] = "alignment-exceeds-window"
            continue
        if matched < required + bool(trailing or leading) or len(set(phrase)) < 3:
            decision["reason"] = "weak-local-alignment"
            continue
        if not any(_cjk(char) for unit in phrase for char in unit) and sum(
                unit not in COMMON and not unit.isdigit() for unit in phrase) < 2:
            decision["reason"] = "common-short-phrase"
            continue
        if left_end - matched == 0 or right_end == len(head):
            decision["reason"] = "no-distinct-surrounding-text"
            continue
        if any(size == matched and (t != -trailing or h != -leading) for size, t, h in runs[1:]):
            decision["reason"] = "ambiguous-local-alignment"
            continue
        if (phrase == [t[0] for t in tail[max(0, left_end - 2 * matched):left_end - matched]]
                or phrase == [t[0] for t in head[right_end:right_end + matched]]):
            decision["reason"] = "repeated-phrase"
            continue
        if _repetitive(phrase, [t[0] for t in tail_window], [t[0] for t in head_window], cjk):
            decision["reason"] = "repetitive-context"
            continue
        cut = head[right_end][1]
        cuts[right.id] = cut
        decision.update(merged=True, reason="bounded-local-alignment", owner=left.id,
                        normalized_units=phrase, left_tail=a[tail[left_end - matched][1]:],
                        removed_right_prefix=b[:cut], right_prefix_characters=cut)
    return cuts, decisions
