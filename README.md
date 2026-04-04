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
- `FFPROBE_BIN`: binario do `ffprobe` usado para inspecionar canais
- `CALLCENTER_KEEP_CHANNEL_FILES`: se `true`, guarda os arquivos separados por canal e retorna os caminhos
- `CALLCENTER_OUTPUT_DIR`: pasta base para salvar os canais separados
- `CALLCENTER_TRANSCRIPTION_BACKEND`: `faster-whisper` ou `whisperx`
- `CALLCENTER_LLM_ENABLED`: habilita enriquecimento opcional com LLM para nomes/papeis
- `CALLCENTER_LLM_URL`: base da API OpenAI-compatible, ex. `http://127.0.0.1:1234` ou `https://lm.rrocha.dev`
- `CALLCENTER_LLM_MODEL`: nome do modelo exposto pelo LM Studio
- `CALLCENTER_REVIEW_LLM_URL`: endpoint da LLM usada no review de monitoria
- `CALLCENTER_REVIEW_LLM_MODEL`: modelo usado na rota de monitoria/resumo
- `CALLCENTER_REVIEW_EXTRA_INSTRUCTIONS`: instrucoes extras para endurecer ou especializar a monitoria
- `CALLCENTER_OPERATOR_DELAY_THRESHOLD_SEC`: threshold para destacar demora do operador
- `WHISPERX_MODEL`: modelo usado pelo backend WhisperX
- `WHISPERX_ALIGN_ENABLED`: liga alinhamento por palavra do WhisperX
- `WHISPERX_DIARIZATION_ENABLED`: tenta diarizacao em audio mono/misto
- `WHISPERX_HF_TOKEN`: token do Hugging Face necessario para diarizacao do pyannote

### Exemplo de `.env` para `lm.rrocha.dev`

Se voce quiser usar o backend atual de transcricao com review de monitoria em um modelo remoto OpenAI-compatible, um baseline util e:

```dotenv
CALLCENTER_TRANSCRIPTION_BACKEND=faster-whisper
CALLCENTER_LLM_ENABLED=true
CALLCENTER_LLM_URL=https://lm.rrocha.dev
CALLCENTER_LLM_MODEL=qwen2.5-14b-instruct
CALLCENTER_REVIEW_LLM_URL=https://lm.rrocha.dev
CALLCENTER_REVIEW_LLM_MODEL=qwen2.5-14b-instruct
CALLCENTER_OPERATOR_DELAY_THRESHOLD_SEC=20
CALLCENTER_REVIEW_EXTRA_INSTRUCTIONS=Se nao houver evidencia suficiente, marque unknown e aponte explicitamente a lacuna de evidencia. Priorize risco operacional, risco de compliance e atraso de resposta do operador.
```

Se voce quiser forcar mais separacao de falantes em audio mono/misto:

```dotenv
CALLCENTER_TRANSCRIPTION_BACKEND=whisperx
WHISPERX_ALIGN_ENABLED=true
WHISPERX_DIARIZATION_ENABLED=true
WHISPERX_HF_TOKEN=seu_token_huggingface
```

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

### Analise de call center

Indicada para ligacoes onde voce precisa:
- tentar separar operador e cliente por canal com `ffmpeg`
- receber timeline por fala com `start` e `end`
- retornar participantes separados, com nome quando detectado
- medir latencia entre turnos com `response_delay_from_previous_other_speaker_seconds`

```bash
curl -X POST "http://127.0.0.1:8000/transcribe-callcenter" \
  -F "file=@/caminho/para/ligacao.mp3" \
  -F "keep_channel_files=true" \
  -F "use_llm=false" \
  -F "transcription_backend=faster-whisper" \
  -F "use_diarization=false"
```

Campos principais do retorno:
- `callcenter.mode`: `multichannel` quando os canais foram aproveitados, ou `single_track` quando a rota caiu para a trilha mista
- `callcenter.transcription_backend`: backend efetivamente usado, `faster-whisper` ou `whisperx`
- `callcenter.diarization_used`: indica se a diarizacao do WhisperX entrou de fato
- `callcenter.channel_split.channels`: lista com cada canal separado, incluindo `path`, `role`, `name` e `text`
- `callcenter.participants`: participantes agregados com texto separado, segundos falados e quantidade de turnos
- `callcenter.segments`: timeline da chamada com `start`, `end`, `speaker_role`, `speaker_name` e tempos de resposta
- `callcenter.notes`: observacoes sobre fallback, duplicidade de canais ou limitacoes

Observacoes importantes:
- se o audio vier em dois canais reais, a API tenta mapear um canal para operador e outro para cliente
- se o arquivo for mono ou os dois canais forem duplicados, a rota ainda devolve os tempos por segmento, mas a atribuicao operador x cliente vira heuristica
- com `transcription_backend=whisperx`, a API pode usar alinhamento mais preciso e diarizacao para audio mono/misto
- para habilitar diarizacao do WhisperX voce precisa instalar `whisperx` e configurar `WHISPERX_HF_TOKEN`

### Analise de call center assincrona

Indicada para ligacoes maiores, ou quando a resposta completa da monitoria pode demorar.

1. Envie o audio:

```bash
curl -X POST "http://127.0.0.1:8000/transcribe-callcenter-async" \
  -F "file=@/caminho/para/ligacao.mp3" \
  -F "keep_channel_files=true" \
  -F "use_llm=false" \
  -F "transcription_backend=faster-whisper" \
  -F "use_diarization=false"
```

2. Consulte o job:

```bash
curl "http://127.0.0.1:8000/jobs/<job_id>"
```

3. Busque o resultado:

```bash
curl "http://127.0.0.1:8000/jobs/<job_id>/result"
```

O status agora inclui `job_type`, e para call center o valor sera `callcenter`.

### Review de monitoria

Essa rota usa a analise de call center mais um LLM OpenAI-compatible para devolver um pacote estruturado de monitoria:
- resumo da ligacao
- intencao do cliente
- desfecho da chamada
- pontos positivos e pontos de atencao
- frases positivas e negativas com evidencias
- sinais de demora do operador
- oportunidades de melhoria e proximos passos

```bash
curl -X POST "http://127.0.0.1:8000/transcribe-callcenter-review" \
  -F "file=@/caminho/para/ligacao.mp3" \
  -F "transcription_backend=whisperx" \
  -F "use_diarization=true" \
  -F "review_model=qwen2.5-14b-instruct" \
  -F "operator_delay_threshold_seconds=20"
```

O retorno inclui:
- `quality_review.metrics`: sinais deterministicos, incluindo `slow_operator_responses`
- `quality_review.llm_review`: JSON estruturado da monitoria
- `quality_review.llm_review.quality_score_overall`: nota geral de qualidade
- `quality_review.llm_review.score_breakdown`: notas por dimensao, como abertura, empatia, clareza, responsividade e compliance
- `quality_review.llm_review.checklist`: checklist evidenciado com status `yes|partial|no|unknown`
- `quality_review.llm_review.critical_alerts`: riscos altos que merecem priorizacao
- `quality_review.notes`: observacoes sobre fallback do review

O prompt de review foi endurecido para:
- nao assumir cordialidade, resolucao ou compliance sem evidencia
- exigir evidencias objetivas quando houver ponto positivo, ponto de atencao ou alerta
- avaliar dimensoes tipicas de monitoria de qualidade de call center

### Review de monitoria assincrono

```bash
curl -X POST "http://127.0.0.1:8000/transcribe-callcenter-review-async" \
  -F "file=@/caminho/para/ligacao.mp3" \
  -F "transcription_backend=whisperx" \
  -F "use_diarization=true" \
  -F "review_model=qwen2.5-14b-instruct"
```

O `job_type` dessa fila sera `callcenter_review`.

### WhisperX opcional

O projeto continua funcionando so com `faster-whisper`. Para habilitar o backend WhisperX, instale a dependencia opcional:

```bash
source venv/bin/activate
pip install -r requirements-whisperx.txt
```

Observacao:
- no ambiente atual, se `whisperx` nao estiver instalado, a API continua funcionando normalmente com `faster-whisper`
- se `CALLCENTER_TRANSCRIPTION_BACKEND=whisperx` estiver definido e o pacote nao estiver instalado, a aplicacao falha no startup para evitar configuracao inconsistente

## Makefile

Comandos da aplicacao:

```bash
make help
make whisper-health
make whisper-submit-async AUDIO=./audio.mp3
make whisper-callcenter-test AUDIO=./ligacao.mp3 TRANSCRIPTION_BACKEND=whisperx USE_DIARIZATION=true
make whisper-callcenter-submit-async AUDIO=./ligacao.mp3 TRANSCRIPTION_BACKEND=whisperx USE_DIARIZATION=true
make whisper-callcenter-review-test AUDIO=./ligacao.mp3 REVIEW_MODEL=qwen2.5-14b-instruct
make whisper-callcenter-review-submit-async AUDIO=./ligacao.mp3 REVIEW_MODEL=qwen2.5-14b-instruct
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
