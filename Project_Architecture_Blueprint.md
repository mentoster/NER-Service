# Project Architecture Blueprint — Hackathon NER Service

**Generated:** 2025-01-23
**Project Type:** Python FastAPI
**Architecture Pattern:** Clean Architecture with Layered Services
**Primary Stack:** FastAPI + Pydantic v2 + async/await + ONNX/PyTorch

## 1. Architecture Overview

The Hackathon NER Service implements a **Clean Architecture** pattern optimized for machine learning inference workloads. The system separates concerns into distinct layers: API, Core Infrastructure, Model Processing, and Business Services. The architecture emphasizes:

- **Hot-swappable ML models** with zero-downtime activation
- **Dual runtime support** (ONNX and HuggingFace/PyTorch)
- **Async-first design** for high-throughput NER inference
- **Observability-ready** with Prometheus metrics and structured JSON logging
- **API-only deployment** with admin authentication for model management

### Guiding Architectural Principles

1. **Separation of Concerns**: Clear boundaries between API handling, model inference, and infrastructure
2. **Async-Everywhere**: Non-blocking I/O for model loading, inference, and file operations
3. **Zero-Downtime Operations**: Hot model swapping without service interruption
4. **Fail-Safe Defaults**: Graceful degradation when optional components are unavailable
5. **Configuration-Driven**: Runtime behavior controlled via environment variables
6. **Observability by Design**: Metrics and logging integrated at all layers

## 2. Architecture Visualization (C4 Model)

### System Context

```mermaid
graph TB
    subgraph External["External Actors"]
        Client[API Consumer<br/>Search Integration]
        Admin[Administrator<br/>CLI/Postman/cURL]
        DS[Data Science Team<br/>Model Provider]
        DevOps[DevOps/SRE<br/>Operations]
    end

    subgraph System["Hackathon NER Service"]
        NER[NER Service<br/>FastAPI Application]
    end

    subgraph Storage["Persistent Storage"]
        Models[(Model Storage<br/>Filesystem)]
        Logs[(Log Files<br/>JSONL)]
    end

    Client -->|POST /api/predict| NER
    Admin -->|Admin API| NER
    DS -.->|Provides model bundles| Models
    DevOps -->|Monitoring| NER
    NER -->|Store/Load| Models
    NER -->|Write| Logs
```

### Container Level
```mermaid
graph TB
    subgraph Container["NER Service Container"]
        subgraph API["API Layer"]
            Public[Public Routes<br/>/api/predict, /health]
            AdminRoutes[Admin Routes<br/>/api/admin/*]
            Auth[Authentication<br/>API Key + Session]
            Middleware[Middleware<br/>CORS, Logging, Metrics]
        end

        subgraph Core["Core Infrastructure"]
            Settings[Configuration<br/>Environment Variables]
            Logging[Structured Logging<br/>JSON + Request IDs]
            Metrics[Prometheus Metrics<br/>Counters + Histograms]
            Health[Health Checks<br/>Liveness + Readiness]
        end

        subgraph Model["Model Layer"]
            RuntimeMgr[Runtime Manager<br/>Hot Swap Orchestration]
            HFRuntime[HuggingFace Runtime<br/>PyTorch Inference]
            OnnxRuntime[ONNX Runtime<br/>Optimized Inference]
            Postprocess[Post-Processing<br/>BIO → Spans]
            Loader[Bundle Loader<br/>Validation + Storage]
            RegexFallback[Regex Fallback<br/>VOLUME/PERCENT]
        end

        subgraph Services["Business Services"]
            Submissions[CSV Submissions<br/>Batch Processing]
        end
    end

    subgraph Storage["External Storage"]
        ModelStore[(Model Storage<br/>Versioned Bundles)]
        LogFiles[(Log Files<br/>Rotated JSONL)]
    end

    Public --> RuntimeMgr
    AdminRoutes --> Auth
    AdminRoutes --> Loader
    AdminRoutes --> RuntimeMgr
    RuntimeMgr --> HFRuntime
    RuntimeMgr --> OnnxRuntime
    HFRuntime --> Postprocess
    OnnxRuntime --> Postprocess
    Postprocess --> RegexFallback
    Loader --> ModelStore
    Middleware --> Logging
    Middleware --> Metrics
    Logging --> LogFiles
```

### Component Level - Model Layer Detail

```mermaid
graph TB
    subgraph RuntimeManager["Runtime Manager"]
        ActivePtr[Active Runtime Pointer<br/>Atomic Reference]
        StateMap[Model State Map<br/>warming|ready|failed]
        WarmupTask[Warmup Background Task<br/>Test Predictions]
    end

    subgraph Runtimes["Inference Runtimes"]
        BaseRuntime[BaseRuntime Interface<br/>predict(), labels, max_seq_len]
        HFImpl[HFRuntime Implementation<br/>Transformers + PyTorch]
        OnnxImpl[OnnxRuntime Implementation<br/>ONNX Inference Session]
        FakeImpl[FakeRuntime<br/>Testing Implementation]
    end

    subgraph Processing["Post-Processing Pipeline"]
        TokenLabels[Token Labels<br/>BIO Format + Offsets]
        SpanMerger[Span Merger<br/>Adjacent Token Combination]
        ConflictResolver[Overlap Resolution<br/>Priority Rules]
        RegexMerger[Regex Results Merger<br/>VOLUME/PERCENT Fallback]
    end

    ActivePtr --> BaseRuntime
    BaseRuntime --> HFImpl
    BaseRuntime --> OnnxImpl
    BaseRuntime --> FakeImpl
    HFImpl --> TokenLabels
    OnnxImpl --> TokenLabels
    TokenLabels --> SpanMerger
    SpanMerger --> ConflictResolver
    ConflictResolver --> RegexMerger
```

## 3. Core Architectural Components

### API Layer (`app/api/`)

**Purpose:** HTTP request handling, authentication, and API contract enforcement

**Key Components:**
- `main.py`: FastAPI application factory with middleware configuration
- `routes_public.py`: Unauthenticated endpoints (`/api/predict`, `/health`)
- `routes_admin.py`: Authenticated admin endpoints for model management
- `auth.py`: API key and session-based authentication
- `schemas.py`: Pydantic v2 models for request/response validation
- `middleware_errors.py`: Centralized exception handling and error mapping

**Interaction Patterns:**
- Request → Middleware → Route Handler → Business Logic → Response
- Authentication via dependency injection pattern
- Error mapping from domain exceptions to HTTP status codes
- Async request handling with timeout enforcement

### Core Infrastructure (`app/core/`)

**Purpose:** Cross-cutting concerns and application infrastructure

**Key Components:**
- `settings.py`: Pydantic-based configuration with environment variable binding
- `logging.py`: Structured JSON logging with request ID correlation
- `metrics.py`: Prometheus metrics collection and exposition
- `health.py`: Health check implementations (liveness/readiness)

**Implementation Patterns:**
- Singleton settings instance with `@lru_cache` caching
- Request-scoped logging context with correlation IDs
- Registry-based metrics collection with graceful fallback
- Memory and runtime health monitoring

### Model Layer (`app/model/`)

**Purpose:** ML model lifecycle management and inference execution

**Key Components:**

**Runtime Manager (`runtime_manager.py`)**
- **Responsibility:** Orchestrates hot model swapping and maintains active runtime pointer
- **Pattern:** Thread-safe atomic pointer swapping with background activation
- **Key Operations:**
  - `get_active_runtime()`: Returns current inference runtime
  - `activate_model()`: Initiates background model warmup and activation
  - `get_model_status()`: Returns activation state (warming/ready/failed)

**Base Runtime Interface (`runtime.py`)**

```python
class BaseRuntime:
    @property
    def name(self) -> str: ...
    @property
    def labels(self) -> Sequence[str]: ...
    @property
    def max_seq_len(self) -> int: ...

    async def predict(self, text: str, timeout_ms: int) -> List[TokenLabel]: ...
```

**Concrete Runtimes:**
- `HFRuntime` (`hf_runtime.py`): HuggingFace transformers + PyTorch backend
- `OnnxRuntime` (`onnx_runtime.py`): ONNX Runtime optimized inference
- `FakeRuntime` (`runtime.py`): Testing implementation with configurable behavior

**Bundle Management (`loader.py`)**
- **Responsibility:** Model bundle validation, storage, and version management
- **Pattern:** Atomic filesystem operations with checksum validation
- **Storage Structure:**

```text
MODEL_STORAGE_PATH/
├── model-v1-sha256.zip
├── model-v1/sha256/           # Extracted bundle
│   ├── manifest.json
│   ├── labels.json
│   ├── tokenizer/
│   └── onnx/ or hf/
└── current/                   # Symlink to active version
```

**Post-Processing (`postprocess.py`)**
- **Responsibility:** Convert token-level predictions to entity spans
- **Pattern:** Pipeline processing with conflict resolution
- **Algorithm:**
  1. Merge adjacent tokens of same entity type
  2. Resolve overlaps by priority: VOLUME/PERCENT > longer span > type priority
  3. Apply regex fallback integration (optional)

### Business Services (`app/services/`)

**Purpose:** Higher-level business logic and specialized processing

**Key Components:**
- `submissions.py`: CSV batch processing for offline evaluation

## 4. Data Architecture

### Domain Model Structure

**Core Entities:**

```python
# API Layer Models (app/api/schemas.py)
class PredictRequest(BaseModel):
    input: str = Field(..., max_length=MAX_INPUT_LEN)

class Span(BaseModel):
    start_index: int
    end_index: int    # Exclusive
    entity: Literal["B-TYPE", "I-TYPE", "B-BRAND", "I-BRAND", "B-VOLUME", "I-VOLUME", "B-PERCENT", "I-PERCENT"]

class ModelItem(BaseModel):
    id: str
    backend: Literal["onnx", "hf"]
    size: int
    checksum: str
    is_active: bool
    uploaded_at: datetime
    notes: Optional[str]

# Model Layer Types (app/model/postprocess.py and app/model/types.py)
from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class Label(str, Enum):
    B_TYPE = "B-TYPE"
    I_TYPE = "I-TYPE"
    B_BRAND = "B-BRAND"
    I_BRAND = "I-BRAND"
    B_VOLUME = "B-VOLUME"
    I_VOLUME = "I-VOLUME"
    B_PERCENT = "B-PERCENT"
    I_PERCENT = "I-PERCENT"
    O = "O"


@dataclass(frozen=True)
class TokenLabel:
    text: str
    start: int        # Character index (inclusive)
    end: int          # Character index (exclusive)
    label: Label      # BIO label (normalized via Label.from_value at runtime)
```

### Data Flow Patterns

**Inference Pipeline:**

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Runtime
    participant Postprocess
    participant Response

    Client->>API: POST /api/predict {"input": "молоко 1л"}
    API->>API: Validate input length
    API->>Runtime: predict(text, timeout_ms)
    Runtime->>Runtime: Tokenize with offsets
    Runtime->>Runtime: Model inference
    Runtime-->>API: List[TokenLabel]
    API->>Postprocess: token_labels_to_spans(tokens, text)
    Postprocess->>Postprocess: Merge adjacent tokens
    Postprocess->>Postprocess: Resolve overlaps
    Postprocess->>Postprocess: Apply regex fallback
    Postprocess-->>API: List[Span]
    API-->>Client: [{"start_index": 0, "end_index": 6, "entity": "B-TYPE"}]
```

## 5. Architectural Layers and Dependencies

### Layer Structure

```text
┌─────────────────────────────────────────┐
│           API Layer                     │  ← HTTP/JSON Interface
│  routes_*.py, schemas.py, auth.py      │
├─────────────────────────────────────────┤
│        Business Services                │  ← Domain Logic
│         submissions.py                  │
├─────────────────────────────────────────┤
│          Model Layer                    │  ← ML Inference
│   runtime_manager.py, *_runtime.py     │
├─────────────────────────────────────────┤
│       Core Infrastructure               │  ← Cross-cutting Concerns
│  settings.py, logging.py, metrics.py   │
└─────────────────────────────────────────┘
```

### Dependency Rules

1. **API Layer** depends on Business Services and Core Infrastructure
2. **Business Services** depend on Model Layer and Core Infrastructure
3. **Model Layer** depends only on Core Infrastructure
4. **Core Infrastructure** has no internal dependencies (only external libraries)

### Abstraction Mechanisms

- **Interface Segregation:** `BaseRuntime` abstract base class
- **Dependency Injection:** FastAPI's `Depends()` system for authentication and settings
- **Configuration Abstraction:** Environment variables centralized in `Settings` class
- **Error Abstraction:** Domain exceptions mapped to HTTP status codes

## 6. Cross-Cutting Concerns Implementation

### Authentication & Authorization

**Security Model:**

- **Public endpoints:** `/api/predict`, `/health` (no authentication)
- **Admin endpoints:** `/api/admin/*` (API key or session required)

**Implementation Patterns:**

```python
# API Key Authentication
async def require_admin_api_key(
    api_key: str = Header(None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings)
) -> None:
    if api_key != settings.ADMIN_API_KEY:
        raise HTTPException(403, "Invalid API key")

# Session Authentication
async def require_admin_session(
    request: Request,
    settings: Settings = Depends(get_settings)
) -> None:
    session_data = verify_session_cookie(request, settings.SECRET_KEY)
    if not session_data or session_data.get("role") != "admin":
        raise HTTPException(401, "Authentication required")
```

**Security Boundaries:**

- Session cookies: `HttpOnly`, `Secure`, `SameSite=Lax`
- API key validation with constant-time comparison
- Rate limiting on login endpoints (5 attempts/minute per IP)

### Error Handling & Resilience

**Exception Hierarchy:**

```python
# Domain Exceptions (app/model/runtime.py)
class RuntimeNotReady(Exception): ...
class InferenceTimeout(Exception): ...
class InferenceError(Exception): ...

# Upload Exceptions (app/model/loader.py)
class UploadError(Exception): ...
class BundleValidationError(Exception): ...
```

**Error Mapping Strategy:**

```python
# app/api/middleware_errors.py
DOMAIN_TO_HTTP_MAPPING = {
    RuntimeNotReady: (503, "runtime_not_ready"),
    InferenceTimeout: (504, "predict_timeout"),
    InferenceError: (502, "inference_error"),
    UploadError: (400, "upload_failed"),
}
```

### Logging & Monitoring

**Structured Logging Pattern:**

```python
# app/core/logging.py
logger.info(
    "prediction_completed",
    extra={
        "request_id": correlation_id,
        "path": "/api/predict",
        "latency_ms": 45.2,
        "model_id": "model-v2",
        "backend": "onnx",
        "input_length": 15,
        "spans_count": 2
    }
)
```

**Metrics Schema:**

```python
# Custom Application Metrics
http_requests_total{path, method, status}
predict_latency_ms_bucket{model_id, backend}
active_model_info{model_id, backend, seq_len}
errors_total{error_type}
model_activations_total{model_id, status}

# System Metrics (via ProcessCollector)
process_resident_memory_bytes
process_cpu_seconds_total
process_open_fds
```

## 7. Python Architectural Patterns

### FastAPI Application Architecture

**Application Factory Pattern:**

```python
# app/api/main.py
def create_app(settings: Settings | None = None) -> FastAPI:
    if settings is None:
        settings = get_settings()

    app = FastAPI(
        title="Hackathon NER Service",
        openapi_url="/openapi.json" if settings.ENABLE_OPENAPI_UI else None
    )

    # State injection for testability
    app.state.settings = settings

    # Middleware registration
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(CORSMiddleware,
                       origins=settings.ALLOWED_ORIGINS,
                       allow_credentials=settings.ALLOW_CORS_CREDENTIALS)

    # Route registration
    app.include_router(public_router)
    app.include_router(admin_router)

    return app
```

**Async Context Management:**

```python
# Hot model activation with background tasks
async def _run_warmup_and_activate(
    model_id: str,
    version_dir: str,
    backend: str,
    labels: Sequence[str]
) -> None:
    try:
        # Construct new runtime (may take seconds)
        new_runtime = _runtime_factory(backend, version_dir, labels)

        # Warmup phase: run sample predictions
        warmup_samples = ["test", "молоко 1л", "сыр российский 200г"]
        for sample in warmup_samples:
            await new_runtime.predict(sample, timeout_ms=5000)

        # Critical section: atomic pointer swap
        with _lock:
            global _active_runtime, _active_model_id, _active_backend
            _active_runtime = new_runtime
            _active_model_id = model_id
            _active_backend = backend

        # Update filesystem state
        update_current_symlink(model_id, version_dir)

    except Exception as exc:
        _set_state(model_id, state="failed", errors=[str(exc)])
        raise
```

### Dependency Injection Patterns

**Settings Injection:**

```python
# Singleton pattern with dependency injection
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

# Route-level injection
@router.post("/predict")
async def predict(
    payload: PredictRequest,
    settings: Settings = Depends(get_settings)
):
    # settings is automatically injected
```

**Authentication Dependencies:**

```python
# Composable auth dependencies
def require_admin(
    api_key_auth: None = Depends(require_admin_api_key),
    session_auth: None = Depends(require_admin_session)
) -> None:
    # Either auth method succeeds or raises HTTPException
    pass

@router.post("/admin/models")
async def list_models(admin: None = Depends(require_admin)):
    # Protected endpoint
```

### Async Programming Patterns

**Thread Pool Integration:**

```python
# CPU-bound inference in thread pool
async def predict(self, text: str, timeout_ms: int) -> List[TokenLabel]:
    try:
        # Offload blocking inference to thread pool
        result = await asyncio.wait_for(
            asyncio.to_thread(self._sync_predict, text),
            timeout=timeout_ms / 1000.0
        )
        return result
    except asyncio.TimeoutError:
        raise InferenceTimeout(f"Prediction timed out after {timeout_ms}ms")
```

## 8. Testing Architecture

### Test Organization Strategy

**Test Boundaries:**

```text
tests/
├── unit tests        → Individual component testing
│   ├── test_postprocess.py      # BIO merging logic
│   ├── test_runtime.py          # Runtime interface contracts
│   └── test_settings.py         # Configuration validation
├── integration tests → Component interaction testing
│   ├── test_admin_api.py        # Admin endpoints + auth
│   ├── test_public_api.py       # Public prediction flow
│   └── test_model_lifecycle.py  # Upload → Activate → Predict
└── end-to-end tests  → Full system scenarios
    ├── test_performance.py      # Load testing scenarios
    └── test_deployment.py       # Docker + environment tests
```

**Test Double Patterns:**

```python
# Fake runtime for predictable testing
class FakeRuntime(BaseRuntime):
    def __init__(
        self,
        tokens: Optional[List[TokenLabel]] = None,
        latency_ms: int = 0,
        raise_on_predict: Optional[Exception] = None
    ):
        self._tokens = tokens or []
        self._latency_ms = latency_ms
        self._raise_on_predict = raise_on_predict

    async def predict(self, text: str, timeout_ms: int) -> List[TokenLabel]:
        if self._raise_on_predict:
            raise self._raise_on_predict
        await asyncio.sleep(self._latency_ms / 1000.0)
        return self._tokens
```

## 9. Deployment Architecture

### Container Architecture

**Multi-stage Docker Build:**

```dockerfile
# Builder stage: Install dependencies
FROM python:3.11-slim AS builder
COPY pyproject.toml /src/
RUN pip install --target=/opt/app/packages fastapi uvicorn[standard] ...

# Runtime stage: Minimal production image
FROM python:3.11-slim AS final
COPY --from=builder /opt/app/packages /opt/app/packages
COPY app/ /app/
ENV PYTHONPATH="/opt/app/packages:${PYTHONPATH}"
USER appuser
CMD ["uvicorn", "app.api.main:create_app", "--factory", "--host", "0.0.0.0"]
```

**Runtime Topology:**

- **Process Model:** Single process with configurable worker count (`WORKERS`)
- **Port Binding:** Configurable via `PORT` environment variable (default: 8080)
- **Volume Mounts:**
  - `/app/models` → Persistent model storage
  - `/app/logs` → Log file persistence
- **Health Checks:**
  - Liveness: `/health/liveness` (process health)
  - Readiness: `/health` (model availability)

## 10. Extension and Evolution Patterns

### Feature Addition Patterns

**Adding New Entity Types:**

1. Update `Label` type definition in `app/model/types.py`
2. Update validation in `app/model/loader.py` bundle validator
3. Add priority rules in `app/model/postprocess.py` conflict resolver
4. Update API schemas in `app/api/schemas.py`

**Adding New Runtime Backends:**

```python
# 1. Implement BaseRuntime interface
class NewMLRuntime(BaseRuntime):
    def __init__(self, model_dir: str, model_id: Optional[str] = None):
        # Initialize new backend
        pass

    async def predict(self, text: str, timeout_ms: int) -> List[TokenLabel]:
        # Implement inference logic
        pass

# 2. Register in runtime factory
def _default_runtime_factory(backend: str, version_dir: str, labels: Sequence[str]) -> BaseRuntime:
    if backend == "new_backend":
        return NewMLRuntime(version_dir)
    elif backend == "onnx":
        return OnnxRuntime(version_dir)
    # ...
```

### Architecture Governance

**Automated Architectural Compliance:**

```python
# tests/test_architecture.py
def test_api_layer_dependencies():
    """Ensure API layer doesn't import model internals directly."""
    api_modules = ["app.api.routes_public", "app.api.routes_admin"]

    for module_name in api_modules:
        module = importlib.import_module(module_name)
        source = inspect.getsource(module)

        # API should use runtime_manager, not concrete runtimes
        assert "from app.model.hf_runtime import" not in source
        assert "from app.model.onnx_runtime import" not in source
        assert "import app.model.runtime_manager" in source
```

## 11. Blueprint for New Development

### Development Workflow

**Starting Points by Feature Type:**

**New API Endpoint:**

1. Define request/response schemas in `app/api/schemas.py`
2. Create route handler in appropriate `routes_*.py` file
3. Add authentication dependency if needed
4. Add route to router registration in `main.py`
5. Write API integration test in `tests/`

**New Model Runtime:**

1. Create new runtime class extending `BaseRuntime`
2. Implement required interface methods (`predict`, `labels`, `max_seq_len`)
3. Add runtime creation logic to `_default_runtime_factory`
4. Create unit tests for runtime behavior
5. Update bundle validation for new backend requirements

### Common Pitfalls

**Architecture Violations to Avoid:**

1. **Direct Runtime Imports in API Layer**
   - ❌ `from app.model.onnx_runtime import OnnxRuntime`
   - ✅ `runtime = runtime_manager.get_active_runtime()`

2. **Blocking Operations in Async Context**
   - ❌ `result = heavy_computation()`
   - ✅ `result = await asyncio.to_thread(heavy_computation)`

3. **Hardcoded Configuration Values**
   - ❌ `timeout_ms = 5000`
   - ✅ `timeout_ms = settings.PREDICT_TIMEOUT_MS`

4. **Missing Error Handling**
   - ❌ Direct exception propagation to HTTP layer
   - ✅ Domain exceptions mapped via middleware

---

**Blueprint Maintenance:** This document should be updated when significant architectural changes are made, new patterns are established, or lessons learned from production deployment. Key triggers for updates include:

- New runtime backend implementations
- Changes to the model bundle format
- Addition of new cross-cutting concerns
- Performance optimization patterns
- Security model evolution

**Last Updated:** 2025-01-23
**Next Review:** After production deployment feedback
