# Research: Runtime Activation and BIO Schema Compliance

## Problem Analysis

### Issue 1: Runtime Never Initialized
- **Current State**: `_active_runtime = None` in `runtime_manager.py:27-28` and never gets initialized
- **Root Cause**: No startup mechanism calls `activate_model()` to initialize a default runtime
- **Impact**: All prediction requests return 503 "Service Unavailable"

### Issue 2: Stub Runtime Implementations
- **Current State**: Default factory maps backends to stubs that raise `NotImplementedError`
- **Root Cause**: `OnnxRuntime` and `HFRuntime` classes exist but aren't wired into the factory
- **Impact**: Even if activation worked, no actual inference would be possible

### Issue 3: Schema Format Mismatch
- **Current State**: API returns simple entity labels (TYPE, BRAND, VOLUME, PERCENT)
- **Required State**: BIO format (B-TYPE, I-TYPE, B-BRAND, I-BRAND, etc.)
- **Impact**: API contract violation, downstream consumers expect BIO format

## Solutions

### Runtime Factory Integration
**Decision**: Wire real runtime implementations into the factory
**Rationale**: Leverage existing architecture patterns while fixing the stub issue
**Implementation**: Update `_default_runtime_factory()` to return actual runtime instances

### Startup Initialization
**Decision**: Add model activation to FastAPI startup lifecycle
**Rationale**: Clean startup hook without changing core architecture
**Implementation**: Use FastAPI `@asynccontextmanager` lifespan event

### BIO Format Output
**Decision**: Modify post-processing pipeline to emit BIO tags
**Rationale**: Minimal change to existing span merging logic
**Implementation**: Update `Label` types and span consolidation logic

## Architecture Compliance
All solutions maintain Clean Architecture principles and constitutional requirements.
