# benchtest — convenience targets. Everything is stdlib Python; no build step.
#
#   make setup   check prerequisites + seed config.json
#   make run     start the benchmark server on :7090 (foreground)
#   make start   start it in the BACKGROUND (survives closing the terminal;
#                output in logs/backend.log)
#   make stop    stop the background server (engines it started stop too)
#   make restart reload the running server with the code on disk
#                (same as the dashboard's Restart backend button)
#   make run PORT=7100
#   make check   byte-compile the Python (fast syntax check) + run the tests
#   make lint    ruff check with the repo's configured rule set
#   make prune   delete /output artifacts no surviving run references
#   make models  list every model on disk and whether benchtest uses it
#   make migrate-mtplx  dry-run moving MTPLX models into the HF cache
#   make llama-unsloth  install Unsloth's llama.cpp (MTP for Flash-Next) into
#                engines/llama-unsloth; LLAMA_UNSLOTH_TAG=<tag> for a newer one
#   make clean   remove runtime artifacts (runs, outputs, logs, work, configs)

PORT ?= 7090
PY   ?= python3

SHELL := /bin/bash

.PHONY: setup run start stop restart check proof clean-work energy-setup energy-remove lint prune models migrate-mtplx llama-unsloth clean

setup:
	@bash install.sh

run:
	@$(PY) server.py $(PORT)

start:
	@mkdir -p logs
	@if [ -f .benchtest.lock ] && kill -0 $$(cat .benchtest.lock) 2>/dev/null; then \
		echo "benchtest already running (pid $$(cat .benchtest.lock)) — make restart to reload"; \
	else \
		nohup $(PY) server.py $(PORT) --force >> logs/backend.log 2>&1 & \
		sleep 2; echo "benchtest started in the background (pid $$(cat .benchtest.lock 2>/dev/null)) — http://localhost:$(PORT)"; \
	fi

stop:
	@if [ -f .benchtest.lock ] && kill -0 $$(cat .benchtest.lock) 2>/dev/null; then \
		kill $$(cat .benchtest.lock) && echo "benchtest stopped"; \
	else echo "benchtest is not running"; fi

restart:
	@curl -s -X POST -H 'Content-Type: application/json' -d '{}' \
		http://127.0.0.1:$(PORT)/api/restart || echo "backend not reachable — make start"
	@echo

# run a test module: print the summary, and every failure in full when one fails
UT = out=$$($(1) 2>&1); rc=$$?; \
	if [ $$rc -ne 0 ]; then echo "$$out" | grep -E -A40 "^(ERROR|FAIL):"; fi; \
	echo "$$out" | tail -3; exit $$rc

check:
	@$(PY) -m py_compile server.py discovery.py qa.py setup_wizard.py mcp/benchtest_mcp.py \
		scripts/register_mcp.py scripts/prune_outputs.py scripts/model_inventory.py \
		scripts/migrate_mtplx_to_hf_cache.py tests/mcp_monitor.py tests/test_pure.py tests/test_graders.py \
		&& echo "syntax OK"
	@$(call UT,$(PY) -m unittest tests.test_pure)
	@$(call UT,BENCHTEST_NO_STARTUP=1 $(PY) -m unittest tests.03_test_review_regressions)
	@$(call UT,$(PY) -m unittest tests.test_graders)

# energy per token: allow this user to run ONLY /usr/bin/powermetrics as root
# without a password (asks for your password once; `make energy-remove` undoes it)
SUDOERS_POWER := /etc/sudoers.d/benchtest-powermetrics
energy-setup:
	@echo "$$(id -un) ALL=(root) NOPASSWD: /usr/bin/powermetrics" > /tmp/benchtest-powermetrics
	@sudo visudo -cf /tmp/benchtest-powermetrics >/dev/null \
		&& sudo install -m 0440 -o root -g wheel /tmp/benchtest-powermetrics $(SUDOERS_POWER) \
		&& echo "energy measurement enabled — runs now record joules per token"
	@rm -f /tmp/benchtest-powermetrics

energy-remove:
	@sudo rm -f $(SUDOERS_POWER) && echo "energy measurement disabled"

# delete every agent scratch folder and temp file (safe whenever no run is active)
clean-work:
	@rm -rf work && echo "removed work/"

# grader proof suite with all 164 HumanEval problems (slower; run before a release)
proof:
	@BENCHTEST_PROOF_FULL=1 $(PY) -m unittest -v tests.test_graders
	@set -o pipefail; BENCHTEST_NO_STARTUP=1 $(PY) -m unittest tests.test_engine_startup 2>&1 | tail -3

lint:
	@ruff check .

prune:
	@$(PY) scripts/prune_outputs.py

models:
	@$(PY) scripts/model_inventory.py

migrate-mtplx:
	@$(PY) scripts/migrate_mtplx_to_hf_cache.py

llama-unsloth:
	@bash scripts/get-llama-unsloth.sh

clean:
	@rm -rf runs outputs logs work harness-configs/*
	@touch harness-configs/.gitkeep
	@find . -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null
	@echo "cleaned runtime artifacts (config.json kept)"
