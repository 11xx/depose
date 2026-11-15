# Toolchain-independent entry points. `make install` picks the best available
# Python tool installer; override with `make install INSTALLER=pipx|pip|uv`.

INSTALLER ?= $(shell command -v uv >/dev/null 2>&1 && echo uv \
	|| (command -v pipx >/dev/null 2>&1 && echo pipx) \
	|| echo pip)

.PHONY: help install uninstall dev test check-deps

help:
	@echo "Targets:"
	@echo "  install     Install the ai-transcribe command on PATH (editable, via $(INSTALLER))"
	@echo "  uninstall   Remove the installed ai-transcribe command"
	@echo "  dev         Sync the development environment (uv)"
	@echo "  test        Run the test suite with no network reachable"
	@echo "  check-deps  Verify required system commands (yt-dlp, ffmpeg, ffprobe)"

install: check-deps
ifeq ($(INSTALLER),uv)
	uv tool install -e .
else ifeq ($(INSTALLER),pipx)
	pipx install --editable .
else
	python3 -m pip install --user --editable .
endif
	@command -v ai-transcribe >/dev/null 2>&1 \
		|| echo "note: ai-transcribe is installed but not on PATH yet (try 'uv tool update-shell' or add the installer's bin dir to PATH)"

uninstall:
ifeq ($(INSTALLER),uv)
	uv tool uninstall ai-transcribe
else ifeq ($(INSTALLER),pipx)
	pipx uninstall ai-transcribe
else
	python3 -m pip uninstall -y ai-transcribe
endif

dev:
	uv sync

# The whole tree with no network reachable, as the gates in .arc/gates.toml run it.
test:
	unshare --map-current-user --net uv run --offline pytest

check-deps:
	@missing=0; \
	for cmd in yt-dlp ffmpeg ffprobe; do \
		command -v $$cmd >/dev/null 2>&1 || { echo "missing required command: $$cmd"; missing=1; }; \
	done; \
	[ $$missing -eq 0 ] || { echo "install the missing commands with your system package manager"; exit 1; }
