# Hackathon NER Service

[![Build Status](https://img.shields.io/badge/build-passing-brightgreen?style=flat-square)](https://github.com/mentoster/NER-Service/actions)
[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.95%2B-009639?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com)
[![License](https://img.shields.io/badge/License-All_Rights_Reserved-red?style=flat-square)](#license)

> A high-performance Named Entity Recognition (NER) service built with FastAPI and supporting multiple ML runtime backends for entity extraction from text.

[Features](#features) • [Quick Start](#quick-start) • [API Usage](#api-usage) • [Docker Deployment](#docker-deployment) • [Development](#development)

## Overview

The Hackathon NER Service is designed for real-time entity extraction with enterprise-grade features. It supports hot-swappable ML models, dual runtime backends (ONNX and HuggingFace), and provides observability-ready metrics and structured logging.

**Key Capabilities:**

- **Multi-Backend Support**: ONNX Runtime for optimized inference and HuggingFace for development flexibility
- **Hot Model Swapping**: Zero-downtime model updates via admin API
- **Production Ready**: Comprehensive health checks, metrics, and structured JSON logging
- **Scalable Architecture**: Async-first design with configurable workers
- **Entity Types**: Supports TYPE, BRAND, VOLUME, and PERCENT (responses use BIO tags: B-*/I-*)

## Features

- 🚀 **High Performance** - ONNX Runtime support for optimized inference
- 🔄 **Hot Model Swapping** - Update models without service downtime
- 📊 **Built-in Observability** - Prometheus metrics and structured logging
- 🛡️ **Security First** - API key authentication for admin endpoints
- 🐳 **Container Ready** - Docker support with health checks
- 🧪 **Comprehensive Testing** - Full test suite with pytest
- 📝 **OpenAPI Documentation** - Interactive API docs (configurable)

## Quick Start

### Prerequisites

- Python 3.11+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/mentoster/NER-Service.git
cd NER-Service

# Install with development dependencies
pip install -e .[dev]

# Copy and configure environment
cp .env.example .env
# Edit .env with your configuration
```

### Run Development Server

```bash
uvicorn app.api.main:create_app --reload --port 8080
```

The service will be available at `http://localhost:8080` with interactive docs at `http://localhost:8080/docs`.

### Health Check

```bash
curl http://localhost:8080/health
```

## API Usage

### Basic Entity Extraction

```bash
# Extract entities from text
curl -X POST "http://localhost:8080/api/predict" \
  -H "Content-Type: application/json" \
  -d '{"input": "молоко пастеризованное 1л от бренда Простоквашино"}'
```

**Response:**

```json
[
  {
    "start_index": 0,
    "end_index": 21,
    "entity": "B-TYPE"
  },
  {
    "start_index": 22,
    "end_index": 24,
    "entity": "B-VOLUME"
  },
  {
    "start_index": 34,
    "end_index": 47,
    "entity": "B-BRAND"
  }
]
```

### Admin Operations

> [!NOTE]
> Admin endpoints require authentication via `X-API-Key` header or session cookies.

```bash
# List available models
curl -X GET "http://localhost:8080/api/admin/models" \
  -H "X-API-Key: your_admin_api_key_here"

# Upload new model
curl -X POST "http://localhost:8080/api/admin/models/upload" \
  -H "X-API-Key: your_admin_api_key_here" \
  -F "file=@model-bundle.zip" \
  -F "notes=Production model v2.1"

# Activate model
curl -X POST "http://localhost:8080/api/admin/models/model-id/activate" \
  -H "X-API-Key: your_admin_api_key_here"
```

## Docker Deployment

### Build and Run

```bash
# Build the image
docker build -t hackathon-ner:latest .

# Run with model storage mount
docker run --rm -p 8080:8080 \
  -v $(pwd)/models:/app/models \
  -e MODEL_STORAGE_PATH=/app/models \
  -e ADMIN_API_KEY=your_admin_api_key_here \
  hackathon-ner:latest
```

### Health Checks

The container includes built-in health monitoring:

```bash
# Check container health
docker inspect --format='{{json .State.Health}}' <container-name>

# Manual health endpoints
curl http://localhost:8080/health/liveness  # Process health
curl http://localhost:8080/health          # Service readiness
```

### Production Configuration

```bash
docker run -d \
  --name ner-service \
  -p 8080:8080 \
  -v /path/to/models:/app/models \
  -e MODEL_STORAGE_PATH=/app/models \
  -e ADMIN_API_KEY=secure-random-key \
  -e WORKERS=4 \
  -e ENABLE_OPENAPI_UI=false \
  -e LOG_LEVEL=INFO \
  --restart unless-stopped \
  hackathon-ner:latest
```

> [!WARNING]
> Always set `ADMIN_API_KEY` in production and consider disabling OpenAPI UI with `ENABLE_OPENAPI_UI=false`.

## Development

### Project Structure

```text
app/
├── api/            # FastAPI routes and schemas
├── core/           # Configuration, logging, metrics
├── model/          # ML runtime abstractions
└── services/       # Business logic services
tests/              # Comprehensive test suite
```

### Running Tests

```bash
# Install development dependencies
pip install -e .[dev]

# Run all tests
pytest

# Run with coverage
pytest --cov=app tests/

# Run specific test category
pytest tests/test_public_api.py -v
```

### Configuration

Key environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `PORT` | `8080` | Server port |
| `WORKERS` | `1` | Number of worker processes |
| `MODEL_STORAGE_PATH` | `./models` | Model storage directory |
| `ADMIN_API_KEY` | `admin123` | Admin API authentication key |
| `LOG_LEVEL` | `INFO` | Logging level |
| `ENABLE_OPENAPI_UI` | `true` | Enable interactive API docs |

### Model Bundle Format

Models are packaged as ZIP files with this structure:

```text
model-bundle.zip
├── manifest.json       # Model metadata
├── labels.json        # Entity label definitions
├── tokenizer/         # Tokenizer files
└── onnx/ or hf/       # Model files (ONNX or HuggingFace)
```

## Monitoring and Observability

### Metrics

Prometheus metrics are exposed at `/metrics`:

- `http_requests_total` - Request count by endpoint and status
- `predict_latency_ms` - Prediction latency histograms
- `active_model_info` - Current model information
- `model_activations_total` - Model activation events

### Logging

Structured JSON logs with request correlation:

```json
{
  "timestamp": "2024-01-15T10:30:45.123Z",
  "level": "INFO",
  "message": "prediction_completed",
  "request_id": "req-abc123",
  "latency_ms": 45.2,
  "model_id": "model-v2",
  "spans_count": 3
}
```

### Health Endpoints

- `/health` - Service readiness (includes model status)
- `/health/liveness` - Process liveness check
- `/metrics` - Prometheus metrics

## Architecture

The service implements Clean Architecture principles with clear separation of concerns:

- **API Layer**: HTTP request handling and validation
- **Core Infrastructure**: Logging, metrics, configuration
- **Model Layer**: ML runtime management and inference
- **Services Layer**: Business logic and data processing

For detailed architecture information, see [Project_Architecture_Blueprint.md](Project_Architecture_Blueprint.md).

## Contributing

This project is proprietary software. Contributions are only accepted from authorized team members.

1. Fork the repository (if authorized)
2. Create a feature branch: `git checkout -b feature/amazing-feature`
3. Make your changes and add tests
4. Run the test suite: `pytest`
5. Commit your changes: `git commit -m 'Add amazing feature'`
6. Push to the branch: `git push origin feature/amazing-feature`
7. Open a Pull Request

## License

Copyright (c) 2025 Hackaton team. All rights reserved.

This repository is NOT licensed for reuse, redistribution, or derivative works.
No one may use, copy, distribute, or create derivative works based on this code
without the express written permission of the copyright holders.

## Support

- 📖 **Documentation**: Check the `/docs` endpoint when running locally
- 🐛 **Issues**: Report bugs via GitHub Issues (authorized users only)
- 💡 **Discussions**: Use GitHub Discussions for questions and ideas (authorized users only)
