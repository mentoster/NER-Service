SHELL := /bin/bash

DOCKER ?= docker
REMOTE_COMPOSE_FILE ?= docker.compose.yml
CASAOS_COMPOSE_FILE ?= docker-compose.casaos.yml

REMOTE_COMPOSE := $(DOCKER) compose -f $(REMOTE_COMPOSE_FILE)
CASAOS_COMPOSE := $(DOCKER) compose -f $(CASAOS_COMPOSE_FILE)

.PHONY: help
help:
	@echo "Available targets:"
	@echo "  help                 Show this help message"
	@echo "  remote-build         Build the remote deployment image"
	@echo "  remote-up            Start the remote deployment stack"
	@echo "  remote-down          Stop the remote deployment stack"
	@echo "  remote-logs          Follow logs from the remote stack"
	@echo "  remote-restart       Recreate and restart the remote deployment"
	@echo "  remote-config        Validate the remote compose configuration"
	@echo "  casaos-build         Build the CasaOS deployment image"
	@echo "  casaos-up            Start the CasaOS deployment stack"
	@echo "  casaos-down          Stop the CasaOS deployment stack"
	@echo "  casaos-logs          Follow logs from the CasaOS stack"
	@echo "  casaos-config        Validate the CasaOS compose configuration"
	@echo "  docs-ru-ref          Generate Russian developer reference via pdoc"

.PHONY: remote-build
remote-build:
	$(REMOTE_COMPOSE) build

.PHONY: remote-up
remote-up:
	$(REMOTE_COMPOSE) up -d

.PHONY: remote-down
remote-down:
	$(REMOTE_COMPOSE) down

.PHONY: remote-logs
remote-logs:
	$(REMOTE_COMPOSE) logs -f

.PHONY: remote-restart
remote-restart:
	$(REMOTE_COMPOSE) up -d --force-recreate

.PHONY: remote-config
remote-config:
	$(REMOTE_COMPOSE) config

.PHONY: casaos-build
casaos-build:
	$(CASAOS_COMPOSE) build

.PHONY: casaos-up
casaos-up:
	$(CASAOS_COMPOSE) up -d

.PHONY: casaos-down
casaos-down:
	$(CASAOS_COMPOSE) down

.PHONY: casaos-logs
casaos-logs:
	$(CASAOS_COMPOSE) logs -f

.PHONY: casaos-config
casaos-config:
	$(CASAOS_COMPOSE) config

.PHONY: casaos-restart
casaos-restart:
	$(CASAOS_COMPOSE) down
	$(CASAOS_COMPOSE) up -d --build

.PHONY: docs-ru-ref
docs-ru-ref:
	@echo "[docs] Generating Russian developer reference"
	python scripts/generate_ru_docs.py
