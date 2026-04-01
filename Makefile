SHELL := /bin/bash

SUDO ?= sudo
WHISPER_SERVICE ?= whisper-api.service
WHISPER_HEALTH_URL ?= http://127.0.0.1:8000/health
WHISPER_TRANSCRIBE_URL ?= http://127.0.0.1:8000/transcribe
WHISPER_TRANSCRIBE_ASYNC_URL ?= http://127.0.0.1:8000/transcribe-async
WHISPER_JOB_URL ?= http://127.0.0.1:8000/jobs
AUDIO ?=
JOB ?=

.PHONY: help \
	whisper-install whisper-start whisper-stop whisper-restart whisper-status whisper-logs whisper-health whisper-run whisper-test whisper-submit-async whisper-job

help:
	@echo "Targets disponiveis:"
	@echo "  make whisper-install         # Instala e habilita o service do whisper"
	@echo "  make whisper-start           # Inicia o whisper via systemd"
	@echo "  make whisper-stop            # Para o whisper via systemd"
	@echo "  make whisper-restart         # Reinicia o whisper via systemd"
	@echo "  make whisper-status          # Mostra status do service do whisper"
	@echo "  make whisper-logs            # Segue os logs do whisper"
	@echo "  make whisper-health          # Testa o endpoint /health local"
	@echo "  make whisper-run             # Roda o app manualmente em foreground"
	@echo "  make whisper-test AUDIO=./arquivo.mp3 # Envia um audio de teste para /transcribe"
	@echo "  make whisper-submit-async AUDIO=./arquivo.mp3 # Envia audio grande e retorna job_id"
	@echo "  make whisper-job JOB=<job_id> # Consulta status/result local de um job"
	@echo "  make -f .local/Makefile help # Comandos locais de cloudflared, LM Studio e URLs publicas"

whisper-install:
	$(SUDO) ./scripts/install-systemd-service.sh

whisper-start:
	$(SUDO) systemctl start $(WHISPER_SERVICE)

whisper-stop:
	$(SUDO) systemctl stop $(WHISPER_SERVICE)

whisper-restart:
	$(SUDO) systemctl restart $(WHISPER_SERVICE)

whisper-status:
	$(SUDO) systemctl status --no-pager $(WHISPER_SERVICE)

whisper-logs:
	$(SUDO) journalctl -u $(WHISPER_SERVICE) -f

whisper-health:
	curl -fsS $(WHISPER_HEALTH_URL)

whisper-run:
	./venv/bin/python app.py

whisper-test:
	@if [[ -z "$(AUDIO)" ]]; then \
		echo "Uso: make whisper-test AUDIO=./arquivo.mp3"; \
		exit 1; \
	fi
	curl -fsS -X POST $(WHISPER_TRANSCRIBE_URL) -F "file=@$(AUDIO)"

whisper-submit-async:
	@if [[ -z "$(AUDIO)" ]]; then \
		echo "Uso: make whisper-submit-async AUDIO=./arquivo.mp3"; \
		exit 1; \
	fi
	curl -fsS -X POST $(WHISPER_TRANSCRIBE_ASYNC_URL) -F "file=@$(AUDIO)"

whisper-job:
	@if [[ -z "$(JOB)" ]]; then \
		echo "Uso: make whisper-job JOB=<job_id>"; \
		exit 1; \
	fi
	curl -fsS $(WHISPER_JOB_URL)/$(JOB)
