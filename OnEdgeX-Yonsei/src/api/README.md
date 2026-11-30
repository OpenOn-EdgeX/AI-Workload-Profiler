# FastAPI wrapper for `onnx_main_c`

## Run

From project root:

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

For external access:

- Bind to all interfaces with `--host 0.0.0.0` (already shown).
- Open inbound firewall/security-group for TCP `8000`.
- Use your server IP, e.g. `http://<server-ip>:8000`.
- FastAPI docs URL: `http://<server-ip>:8000/docs`

Optional security and CORS:

```bash
export API_KEY='your-secret-key'
export API_CORS_ALLOW_ORIGINS='https://your-frontend.example.com,http://localhost:3000'
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

- If `API_KEY` is set, all `/v1/*` endpoints require header `X-API-Key: your-secret-key`.
- If `API_CORS_ALLOW_ORIGINS` is omitted, CORS is open (`*`).
- In `/docs`, click `Authorize` (top-right) and set `X-API-Key` once, then use `Try it out`.

## Endpoints

- `GET /health`
- `POST /v1/analyze/model`
- `POST /v1/map/resource`
- `POST /v1/placeholder`

## Request examples

### 1) Model analysis

```bash
curl -X POST http://localhost:8000/v1/analyze/model \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: your-secret-key' \
  -d '{
    "model_type": "llm",
    "model_name": "openai-community/gpt2",
    "seq_len": 512,
    "dtype": "fp16"
  }'
```

### 2) Resource mapping with current resource state

```bash
curl -X POST http://localhost:8000/v1/map/resource \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: your-secret-key' \
  -d '{
    "model_type": "diffusion",
    "model_name": "stabilityai/stable-diffusion-3.5-large",
    "seq_len": 512,
    "dtype": "fp16",
    "resource_state": {
      "vCPU": {
        "available_cores": 16,
        "ram_gb_per_core": 4
      },
      "vGPU": {
        "available": {
          "small": 2,
          "medium": 1,
          "large": 0,
          "xlarge": 0,
          "xxlarge": 0
        }
      },
      "vNPU": {
        "available": {
          "small": 4,
          "medium": 1,
          "large": 0,
          "xlarge": 0
        }
      }
    }
  }'
```

### 3) Placeholder endpoint

```bash
curl -X POST http://localhost:8000/v1/placeholder \
  -H 'Content-Type: application/json' \
  -H 'X-API-Key: your-secret-key' \
  -d '{"payload": {"todo": "future feature"}}'
```
