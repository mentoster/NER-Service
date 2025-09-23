<!--
Sync Impact Report:
Version change: template → v1.0.0
Added principles: Clean Architecture, Zero-Downtime Operations, Observability-First, Security-First, Test-Driven Development
Added sections: Performance Standards, Production Readiness
Templates requiring updates: ✅ plan-template.md (Constitution Check aligned), ⚠ spec-template.md (needs ML performance requirements), ⚠ tasks-template.md (needs model lifecycle tasks)
Follow-up TODOs: None (all placeholders filled)
-->

# Hackathon NER Service Constitution

## Core Principles

### I. Clean Architecture (NON-NEGOTIABLE)
All code MUST follow Clean Architecture principles with strict layer separation: API Layer → Business Services → Model Layer → Core Infrastructure. Dependencies flow inward only. No direct imports between non-adjacent layers. Each layer has a single responsibility and clear abstraction boundaries.

**Rationale**: Ensures maintainability, testability, and allows independent evolution of ML models, business logic, and API interfaces.

### II. Zero-Downtime Operations
All model updates, configuration changes, and service deployments MUST maintain service availability. Model activation uses atomic pointer swapping with background warmup. Rolling deployments required for infrastructure changes. Health checks distinguish between liveness and readiness states.

**Rationale**: Production ML services cannot afford downtime during model updates, which may occur frequently during experimentation and improvement cycles.

### III. Observability-First
Every operation MUST emit structured logs with correlation IDs and expose Prometheus metrics. All async operations include timeout handling. Error propagation preserves context through domain exceptions. Request-response cycles tracked end-to-end with performance metrics.

**Rationale**: ML inference services require deep visibility into model performance, latency patterns, and failure modes for production reliability.

### IV. Security-First
Admin endpoints MUST use authentication (API key or session-based). All user input validated at API boundaries using Pydantic v2. Environment-based configuration with no hardcoded secrets. Session cookies secured with HttpOnly, Secure, and SameSite flags.

**Rationale**: ML services handle sensitive business data and model intellectual property requiring robust access controls and data validation.

### V. Test-Driven Development
All new functionality MUST have tests written before implementation. Test pyramid: Unit tests for business logic, integration tests for component interaction, end-to-end tests for critical user flows. FakeRuntime pattern for predictable ML testing.

**Rationale**: ML systems have complex interactions between models, data processing, and inference pipelines that require comprehensive testing to prevent regressions.

## Performance Standards

All prediction requests MUST complete within configurable timeout (default 5000ms). Model activation MUST complete within 30 seconds for ONNX, 60 seconds for HuggingFace. Memory usage MUST remain stable during high-throughput inference (no memory leaks). CPU-bound inference operations MUST use thread pools to preserve async event loop responsiveness.

**Metrics Requirements**: All endpoints expose latency histograms, error rates, and throughput counters. Model performance tracking includes activation time, prediction latency by model ID, and memory usage patterns.

### Loader Safety Guarantees
- Model bundle extraction MUST prevent path traversal and only write within the designated model storage root.
- On validation failure, the loader MUST persist `validation.json` alongside the bundle for post-mortem analysis.
- Runtime activation MUST surface validation artifacts in logs or metrics so operators can triage failures quickly.

## Production Readiness

Container images MUST include proper health checks, security scanning, and multi-stage builds for minimal attack surface. All persistent data (models, logs) MUST use mounted volumes. Configuration MUST support production overrides via environment variables. Graceful shutdown handling required for in-flight requests.

**Deployment Requirements**: Docker containers run as non-root users. Health endpoints distinguish readiness (model loaded) from liveness (process healthy). Log aggregation compatible with structured JSON format.

## Governance

This constitution supersedes all other development practices and coding standards. All pull requests MUST verify compliance with architectural principles before approval. Any complexity that violates Clean Architecture principles MUST be justified with architectural decision records. Breaking changes to public APIs require version bumping according to semantic versioning.

**Compliance Process**: Architecture compliance tests run in CI/CD pipeline. Code reviews verify layer separation and dependency flow. Production deployments require health check validation and rollback procedures.

**Version**: v1.0.0 | **Ratified**: 2025-09-23 | **Last Amended**: 2025-09-23
