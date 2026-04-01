# Whisper API

API em FastAPI para transcricao de audio com `faster-whisper`, com suporte a:
- preprocessamento opcional de audio via `ffmpeg`
- transcricao sincrona para audios curtos
- transcricao assincrona para audios longos
- deploy via `systemd`

## Requisitos

- Python 3.11+
- `ffmpeg` instalado no sistema
- GPU NVIDIA com CUDA se quiser usar `device=cuda`

## Instalacao

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Configuracao

Copie o exemplo de ambiente:

```bash
cp .env.example .env
```

Principais variaveis:

- `APP_HOST`: host da API
- `APP_PORT`: porta da API
- `WHISPER_MODEL`: modelo do Whisper, ex. `large-v3`
- `WHISPER_DEVICE`: `cuda`, `cpu` ou `auto`
- `WHISPER_COMPUTE_TYPE`: ex. `float16`
- `WHISPER_BATCH_SIZE`: batch de inferencia
- `AUDIO_PREPROCESS_ENABLED`: liga ou desliga preprocessamento
- `AUDIO_PREPROCESS_PROFILE`: `voice_light`, `voice_clean` ou `voice_focus`
- `ASYNC_MAX_WORKERS`: quantidade de jobs assincronos em paralelo

## Rodando localmente

```bash
source venv/bin/activate
python app.py
```

Ou com `make`:

```bash
make whisper-run
```

## Endpoints

### Health

```bash
curl http://127.0.0.1:8000/health
```

### Transcricao sincrona

Indicada para audios curtos.

```bash
curl -X POST "http://127.0.0.1:8000/transcribe" \
  -F "file=@/caminho/para/audio.mp3"
```

### Transcricao assincrona

Indicada para audios longos.

1. Envie o audio:

```bash
curl -X POST "http://127.0.0.1:8000/transcribe-async" \
  -F "file=@/caminho/para/audio.mp3"
```

2. Consulte o job:

```bash
curl "http://127.0.0.1:8000/jobs/<job_id>"
```

3. Busque o resultado:

```bash
curl "http://127.0.0.1:8000/jobs/<job_id>/result"
```

O resultado final inclui `processing_seconds`, `started_at` e `completed_at`.

## Makefile

Comandos da aplicacao:

```bash
make help
make whisper-health
make whisper-submit-async AUDIO=./audio.mp3
make whisper-job JOB=<job_id>
```

## systemd

Arquivo de servico do Whisper:

- `deploy/systemd/whisper-api.service`

Instalacao:

```bash
sudo ./scripts/install-systemd-service.sh
```

## Observacoes

- `.env`, `venv/` e `.local/` estao ignorados no Git.
- A pasta `.local/` pode ser usada para infraestrutura local nao versionada, como `cloudflared` e atalhos do LM Studio.
