# Works without activating the venv: everything runs through .venv/bin/python.
#   make launch            server (+ chat UI) and wait until healthy
#   make launch ARGS="--kv-cache-dtype bfloat16"   extra launch_server args; MEM= CTX= REQS= PAGED= TEXT_ONLY=1 also apply
#   make stop | status | logs | ui | bench | check
#   make sweep SWEEP="--each int8ck,nvfp4"   per-part quantization loss, GPU, no server (stop the server first)
#   make download          weights from the Hub into $(MODELS) and the default variant composed there
# local.mk (untracked) may set MODELS / MODEL for this checkout.
SHELL := /bin/bash
PY    := $(CURDIR)/.venv/bin/python
-include local.mk
MODELS ?= $(CURDIR)/models
MODEL ?= $(MODELS)/qwen4-35b-a3b-nvfp4-int8
PORT  ?= 30000
UI_PORT ?= 30080
ARGS  ?=
RUNS  := $(CURDIR)/runs

SWEEP ?= --each int8ck,nvfp4

.PHONY: launch server ui wait stop stop-ui status logs bench check sweep yasumi download

launch: server ui wait

download:
	$(PY) scripts/download.py $(MODELS)

server:
	@if [ -f $(RUNS)/server.pid ] && kill -0 $$(cat $(RUNS)/server.pid) 2>/dev/null; then \
	  echo "server already running (pid $$(cat $(RUNS)/server.pid))"; \
	else PORT=$(PORT) ./serve.sh $(MODEL) $(ARGS); fi

ui:
	@if [ -f $(RUNS)/ui.pid ] && kill -0 $$(cat $(RUNS)/ui.pid) 2>/dev/null; then \
	  echo "ui already running: http://127.0.0.1:$(UI_PORT)"; \
	else nohup $(PY) ui.py --port $(UI_PORT) --backend http://127.0.0.1:$(PORT) > $(RUNS)/ui.log 2>&1 & echo $$! > $(RUNS)/ui.pid; \
	  echo "ui: http://127.0.0.1:$(UI_PORT)"; fi

wait:
	@P=$$(cat $(RUNS)/server.pid); T0=$$(date +%s); \
	until curl -sf http://127.0.0.1:$(PORT)/health >/dev/null; do \
	  if ! kill -0 $$P 2>/dev/null; then echo "server died; see $(RUNS)/server-$$(basename $(MODEL)).log"; \
	    grep -A6 Traceback $(RUNS)/server-$$(basename $(MODEL)).log | tail -8; exit 1; fi; \
	  printf "\rwaiting for server... %ss" $$(( $$(date +%s) - T0 )); sleep 2; done; \
	echo; echo "server ready on :$(PORT) after $$(( $$(date +%s) - T0 ))s; chat UI http://127.0.0.1:$(UI_PORT)"

stop: stop-ui
	@if [ -f $(RUNS)/server.pid ] && kill -0 $$(cat $(RUNS)/server.pid) 2>/dev/null; then \
	  P=$$(cat $(RUNS)/server.pid); kill $$P; while kill -0 $$P 2>/dev/null; do sleep 1; done; echo "server stopped"; \
	else echo "server not running"; fi

stop-ui:
	@if [ -f $(RUNS)/ui.pid ] && kill -0 $$(cat $(RUNS)/ui.pid) 2>/dev/null; then kill $$(cat $(RUNS)/ui.pid); echo "ui stopped"; fi

status:
	@for n in server ui; do \
	  if [ -f $(RUNS)/$$n.pid ] && kill -0 $$(cat $(RUNS)/$$n.pid) 2>/dev/null; then echo "$$n: running (pid $$(cat $(RUNS)/$$n.pid))"; \
	  else echo "$$n: stopped"; fi; done; \
	curl -sf http://127.0.0.1:$(PORT)/health >/dev/null && echo "health: ok" || echo "health: not ready"

logs:
	@tail -f $(RUNS)/server-$$(basename $(MODEL)).log

bench:
	$(PY) bench_decode.py --out $(RUNS)/bench-$$(date +%m%d-%H%M).json

# Comic-explanation bench (yasumi/q*.png) at reasoning effort high: answers next to answer.md.
yasumi:
	$(PY) scripts/yasumi_bench.py --effort high --out $(RUNS)/yasumi-high-$$(date +%m%d-%H%M).json

check:
	$(PY) tests/check_client.py $(RUNS)/check-$$(date +%m%d-%H%M).jsonl

sweep:
	$(PY) scripts/quant_sweep.py $(SWEEP) --out $(RUNS)/sweep-$$(date +%m%d-%H%M).json 2>&1 | grep -v "^\[transformers\]" | tee $(RUNS)/sweep-$$(date +%m%d-%H%M).log
