# Tasks: Runtime Activation and BIO Schema Compliance

**Input**: Design documents from `/home/mentoster/github/NER-Service/specs/001-assessment-app-api/`
**Prerequisites**: plan.md (✓), research.md (✓), data-model.md (✓), contracts/ (✓), quickstart.md (✓)

## Format: `[ID] [P?] Description`
- **[P]**: Can run in parallel (different files, no dependencies)
- Include exact file paths in descriptions

## Phase 3.1: Setup
- [X] T001 Verify existing FastAPI project structure and dependencies are compatible with requirements
- [X] T002 [P] Set up test data files for BIO format validation in tests/fixtures/
- [X] T003 [P] Configure pytest markers for runtime integration tests in pytest.ini

## Phase 3.2: Tests First (TDD) ⚠️ MUST COMPLETE BEFORE 3.3
**CRITICAL: These tests MUST be written and MUST FAIL before ANY implementation**

### BIO Format Tests
- [X] T004 [P] Contract test POST /api/predict BIO response format in tests/test_public_api.py
- [X] T005 [P] Unit test BIO label types in tests/test_runtime_abstractions.py
- [X] T006 [P] Unit test BIO span consolidation in tests/test_postprocess.py

### Runtime Activation Tests
- [X] T007 [P] Integration test runtime factory initialization in tests/test_runtime_manager.py
- [X] T008 [P] Integration test startup model loading in tests/test_health.py
- [X] T009 [P] Unit test ONNX runtime factory integration in tests/test_onnx_runtime.py
- [X] T010 [P] Unit test HuggingFace runtime factory integration in tests/test_hf_runtime.py

### End-to-End Tests
- [X] T011 [P] Integration test complete prediction flow with BIO output in tests/test_performance.py
- [X] T012 [P] Integration test service health after startup in tests/test_health.py

## Phase 3.3: Core Implementation (ONLY after tests are failing)

### BIO Format Implementation
- [X] T013 [P] Update Label type definition to include BIO variants in app/model/types.py
- [X] T014 [P] Update API response schema to use BIO entity format in app/api/schemas.py
- [X] T015 Update span consolidation logic to preserve BIO boundaries in app/model/postprocess.py

### Runtime Factory Integration
- [X] T016 Wire OnnxRuntime into _default_runtime_factory in app/model/runtime_manager.py
- [X] T017 Wire HFRuntime into _default_runtime_factory in app/model/runtime_manager.py
- [X] T018 Add error handling for runtime instantiation failures in app/model/runtime_manager.py

### Startup Initialization
- [X] T019 Add FastAPI lifespan event for model activation in app/api/main.py
- [X] T020 Update health check to reflect runtime readiness state in app/core/health.py
- [X] T021 Add graceful startup failure handling in app/api/main.py

## Phase 3.4: Integration & Validation
- [X] T022 [P] Verify BIO format output matches expected contract in integration tests
- [X] T023 [P] Validate 1000ms performance requirement is met in performance tests
- [X] T024 Test startup behavior with missing model files in app/api/main.py
- [X] T025 [P] Update API documentation to reflect BIO format changes

## Phase 3.5: Polish
- [X] T026 [P] Add comprehensive logging for runtime activation events
- [ ] T027 [P] Run quickstart validation scenarios from quickstart.md
- [X] T028 [P] Update AGENTS.md with BIO format and startup patterns
- [X] T029 Clean up any temporary debugging code and optimize imports

## Dependencies

**Sequential Dependencies**:
- Setup (T001-T003) before Tests (T004-T012)
- Tests (T004-T012) before Implementation (T013-T021)
- BIO types (T013) blocks BIO schemas (T014) and postprocessing (T015)
- Runtime factory changes (T016-T017) block startup integration (T019-T021)
- Core implementation (T013-T021) before Integration (T022-T025)
- Everything before Polish (T026-T029)

**Critical Path**:
T001 → T004-T012 → T013 → T014 → T015 → T016-T017 → T018 → T019 → T020-T021 → T022-T025 → T026-T029

## Parallel Execution Examples

### Phase 3.2: Test Creation (All Parallel)
```bash
# All test files are independent - can run simultaneously:
Task: "Contract test POST /api/predict BIO response format in tests/test_public_api.py"
Task: "Unit test BIO label types in tests/test_runtime_abstractions.py"
Task: "Unit test BIO span consolidation in tests/test_postprocess.py"
Task: "Integration test runtime factory initialization in tests/test_runtime_manager.py"
```

### Phase 3.5: Polish Phase (Most Parallel)
```bash
# Final cleanup tasks are mostly independent:
Task: "Add comprehensive logging for runtime activation events"
Task: "Run quickstart validation scenarios from quickstart.md"
Task: "Update AGENTS.md with BIO format and startup patterns"
Task: "Clean up any temporary debugging code and optimize imports"
```

## Expected Outcomes
After completion:
- ✅ Service starts without 503 errors
- ✅ /api/predict returns BIO-formatted entities
- ✅ Runtime initialization works with real models
- ✅ Performance meets <1000ms requirement
- ✅ Health checks accurately reflect runtime state
