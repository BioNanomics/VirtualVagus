# Every target delegates to the CLI. There is one implementation of each
# operation (RESEARCH_PLAN.md section 6.1).
UV ?= uv
RUN := $(UV) run

.PHONY: setup check test data smoke calibrate experiment gate report reproduce clean

setup:
	$(UV) sync --extra lens

check:
	$(RUN) ruff format --check src tests
	$(RUN) ruff check src tests
	$(RUN) mypy
	./scripts/check-no-notebooks.sh

test:
	$(RUN) pytest -q -m "not slow"

test-all:
	$(RUN) pytest -q

data:
	$(RUN) vi data generate
	$(RUN) vi data stats

smoke:
	$(RUN) vi smoke --model tiny-fixture

calibrate:
	$(RUN) vi calibrate filler --model $(MODEL)

experiment:
	$(RUN) vi experiment --exp $(EXP) $(if $(MODEL),--model $(MODEL)) $(if $(SPLIT),--split $(SPLIT))

gate:
	$(RUN) vi gate --gate $(GATE)

report:
	$(RUN) vi report --gate $(GATE)

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache
