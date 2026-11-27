# Moving an ai-transcribe installation to depose

The `depose` wheel installs both `depose` and `ai-transcribe` console scripts.
Both use the same settings, keys, admission rules, transcripts and ledger.
The Python distribution and import are `depose`. Existing `ai-transcribe-*`
public JSON wire schema families and receipt identifiers keep their original
spelling; fresh Mediahold custody writes use `caller_id: "depose"` and
`depose/*` subject namespaces while remaining compatible with existing
`ai-transcribe/sources/*` holdings and persisted operations.

## Before switching

1. Keep a rollback copy of the previous package and the contents of its unit
   files. The old unit links may point into the old package. Stage the depose
   wheel in a separate environment and verify both console scripts there.
   Install the new commands together. If the previous installer owns the old
   executable path, hand that path over to the new wheel's compatibility script
   during the switch.
2. Check the four XDG homes. Within each, depose chooses a real `depose`
   directory for new state, or the real `ai-transcribe` directory if it is the
   only one present. The XDG homes can be in different stages of the move.
   A sibling symlink connecting the two names to one directory is also accepted. Other
   pairs of entries are conflicts, including an empty destination alongside a
   populated old directory. Resolve those conflicts manually before using that
   root. A lookup never creates, combines or moves directories. Run `depose doctor`
   (or `depose doctor --json`) for a read-only report of any unmigrated
   `$XDG_CACHE_HOME/ai-transcribe` directory with contents, conflicting XDG roots,
   or legacy pre-`transcripts/` exports directly under `$XDG_DATA_HOME/depose/`.
3. Stop the old dictation socket, its service, and any transcriptions using
   the shared directories before renaming a directory or switching executables.
   If you choose to migrate an old-only directory, rename it within the same
   XDG home after checking that the destination name is absent. Then create the
   relative link `ai-transcribe -> depose` in that home. Keep these links for
   historical absolute paths and wait until both console scripts resolve to
   depose before resuming the callers. Leave registrations and evidence bytes
   in place.

The data directory includes the existing dictation bearer and key registry.
The Secret Service item still uses `service ai-transcribe provider BACKEND`.
The client keeps its current bearer and endpoint. For one-off keys and the
private fixture adapter, `DEPOSE_*` settings take precedence when both
spellings are present. The corresponding `AI_TRANSCRIBE_*` inputs still
work. The command removes both spellings of the one-off keys from the
environment before parsing arguments or starting children.

## Socket, runtimes and callers

Use `depose serve --units` to locate the installed unit files. Copy them to
the user unit directory, reload the user manager and start
`depose.socket` after stopping and disabling the old socket. The sockets use
the same loopback address and port. Check activation with a local client,
verify that the service exits when idle, and check replay and usage from
the new executable. See [Local dictation service](dictation-service.md).

An owned runtime from the compatible legacy worker revision keeps its
registered module until reinstalled. `depose local runtime install ENGINE
--profile PROFILE` stages the depose worker using the existing runtime lock
and backs out the replacement if installation fails. Verify each required
runtime before relying on it. External executable registrations still pin
their executable path and bytes. Keep that target in place at cutover.

New tray and ytev configurations can use `depose`. Explicit
`ai-transcribe` configurations can keep their executable setting as long as
it resolves to the compatibility entry. Check absolute executable paths
when the previous installation used a separate virtual environment.

## Mediahold custody and wire schemas

Fresh `mediahold` writes use `caller_id: "depose"` and segregated `depose`
subject namespaces:

- Opt-in source custody deposits use `depose/sources/<sha256>` (keyed by the
  SHA-256 of the acquired source bytes).
- Opt-in transcript export deposits (`depose evidence custody
  deposit-transcripts <BUNDLE> --hold <HOLD_ROOT>`) use
  `depose/transcripts/<consumed-input-sha256>`, never bare top-level
  `transcripts/` and never source video subjects such as `youtube/videos/<id>`.

Compatibility guarantees across mixed archives and upgrades:

- Read-only source lookup checks `depose/sources/<sha256>` first and
  `ai-transcribe/sources/<sha256>` second, verifying archive UUID, subject and
  managed locator prefixes, symlink-free containment, byte length and streaming
  SHA-256.
- A source already held and verified under `ai-transcribe/sources/<sha256>` is
  cited directly on lookup and keep operations and is never re-deposited under
  `depose/sources/<sha256>`.
- Because `mediahold` keys operation idempotency on `(caller_id,
  operation_key)`, `depose` durably persists each write's `(caller_id,
  operation_key, subject)` identity before dispatch. Interrupted, indeterminate
  and historical `ai-transcribe` write intents replay verbatim under their
  original `caller_id: "ai-transcribe"` and `ai-transcribe/sources/<sha256>`.
- Existing `ai-transcribe-*` wire schema families (`ai-transcribe-evidence/1`,
  `ai-transcribe-transcript/1`, `ai-transcribe-provider/1`,
  `ai-transcribe-view/1`, `ai-transcribe-conversion/1` and their version bumps)
  retain their original prefix; only newly introduced schema families use
  `depose-*/1`.
- Legacy `$XDG_CACHE_HOME/ai-transcribe` (default `~/.cache/ai-transcribe`)
  contents and pre-`transcripts/` exports directly under
  `$XDG_DATA_HOME/depose/` are reported read-only by `depose doctor` without
  automatic moves or deletions.

## Rollback

Quiesce both clients and the active socket and service. Restore the previous
executables and packaged unit files. If a directory was moved, remove its
old-name symlink after checking that it points to the expected sibling.
Rename the new directory back to the now-vacant old name and leave the relative
link `depose -> ai-transcribe` for any explicit absolute paths created during
the switch. Jobs and receipts stay in the same directory. On a later cutover,
remove that link after checking its target and repeat the move. If the new name
holds separate state, preserve both and resolve the collision before retrying.
Restore any replaced runtime through the previous package's installer and
restore the old socket after reloading the user manager.
