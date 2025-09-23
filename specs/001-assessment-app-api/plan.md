
# Implementation Plan: Runtime Activation and BIO Schema Compliance

**Branch**: `001-assessment-app-api` | **Date**: 2025-09-23 | **Spec**: [spec.md](./spec.md)
**Input**: Feature specification from `/home/mentoster/github/NER-Service/specs/001-assessment-app-api/spec.md`

## Execution Flow (/plan command scope)
```
1. Load feature spec from Input path
   → If not found: ERROR "No feature spec at {path}"
2. Fill Technical Context (scan for NEEDS CLARIFICATION)
   → Detect Project Type from context (web=frontend+backend, mobile=app+api)
   → Set Structure Decision based on project type
3. Fill the Constitution Check section based on the content of the constitution document.
4. Evaluate Constitution Check section below
   → If violations exist: Document in Complexity Tracking
   → If no justification possible: ERROR "Simplify approach first"
   → Update Progress Tracking: Initial Constitution Check
5. Execute Phase 0 → research.md
   → If NEEDS CLARIFICATION remain: ERROR "Resolve unknowns"
6. Execute Phase 1 → contracts, data-model.md, quickstart.md, agent-specific template file (e.g., `CLAUDE.md` for Claude Code, `.github/copilot-instructions.md` for GitHub Copilot, `GEMINI.md` for Gemini CLI, `QWEN.md` for Qwen Code or `AGENTS.md` for opencode).
7. Re-evaluate Constitution Check section
   → If new violations: Refactor design, return to Phase 1
   → Update Progress Tracking: Post-Design Constitution Check
8. Plan Phase 2 → Describe task generation approach (DO NOT create tasks.md)
9. STOP - Ready for /tasks command
```

**IMPORTANT**: The /plan command STOPS at step 7. Phases 2-4 are executed by other commands:
- Phase 2: /tasks command creates tasks.md
- Phase 3-4: Implementation execution (manual or via tools)

## Summary
Fix critical runtime activation and BIO schema compliance issues preventing the NER service from functioning. The service currently returns 503 errors due to uninitialized runtime and incorrect entity format. Solution involves initializing real ONNX/HuggingFace runtimes at startup and converting output to BIO format for proper entity tagging.

## Technical Context
**Language/Version**: Python 3.11+
**Primary Dependencies**: FastAPI, ONNX Runtime, HuggingFace Transformers, Pydantic v2
**Storage**: Filesystem-based model storage with ZIP bundle format
**Testing**: pytest with pytest-asyncio for async test support
**Target Platform**: Linux container deployment with Docker
**Project Type**: single (existing FastAPI application)
**Performance Goals**: <1000ms prediction latency, <30s ONNX activation, <60s HuggingFace activation
**Constraints**: Maintain existing API structure, preserve Clean Architecture, zero-downtime deployment
**Scale/Scope**: Single service modification, 3-4 core files affected, existing test suite extension

## Constitution Check
*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

**Clean Architecture Compliance**:

- [x] Layer dependencies flow inward only (API → Services → Model → Core)
- [x] No direct imports between non-adjacent layers
- [x] Each component has single responsibility and clear abstraction

**Zero-Downtime Operations**:

- [x] Model updates use atomic pointer swapping pattern (existing pattern)
- [x] Background warmup for model activation (existing pattern)
- [x] Rolling deployment strategy defined (no changes to deployment)

**Observability-First**:

- [x] Structured logging with correlation IDs planned (existing infrastructure)
- [x] Prometheus metrics defined for all operations (existing metrics)
- [x] Timeout handling for all async operations (required for 1s budget)
- [x] Error propagation preserves context (existing domain exceptions)

**Security-First**:

- [x] Admin endpoints protected with authentication (no admin changes)
- [x] All user input validated at API boundaries (existing validation)
- [x] No hardcoded secrets, environment-based config (no config changes)
- [x] Secure session/cookie handling (no session changes)

**Test-Driven Development**:

- [x] Test strategy defined: unit → integration → end-to-end
- [x] Test doubles/mocks planned for ML components (FakeRuntime pattern)
- [x] Performance benchmarks defined (1s prediction budget)
- [x] CI/CD pipeline includes architecture compliance tests (existing)

**Performance Standards**:

- [x] Response time requirements defined (1000ms prediction budget)
- [x] Model activation time limits specified (30s ONNX, 60s HF)
- [x] Memory usage patterns considered (stable inference memory)
- [x] Thread pool usage for CPU-bound operations (existing async pattern)

**Production Readiness**:

- [x] Container security and health checks planned (existing infrastructure)
- [x] Volume mounts for persistent data (existing model storage)
- [x] Graceful shutdown handling designed (existing patterns)
- [x] Monitoring and alerting strategy defined (existing metrics)

## Project Structure

## Project Structure

### Documentation (this feature)
```
specs/001-assessment-app-api/
├── plan.md              # This file (/plan command output)
├── research.md          # Phase 0 output (/plan command)
├── data-model.md        # Phase 1 output (/plan command)
├── quickstart.md        # Phase 1 output (/plan command)
├── contracts/           # Phase 1 output (/plan command)
└── tasks.md             # Phase 2 output (/tasks command - NOT created by /plan)
```

### Source Code (repository root)
```
# Existing FastAPI Application Structure
app/
├── api/                 # API Layer
│   ├── routes_public.py # Main prediction endpoints
│   ├── schemas.py       # Pydantic models - NEEDS BIO FORMAT UPDATE
│   └── main.py
├── model/               # Model Layer
│   ├── runtime_manager.py # NEEDS INITIALIZATION FIX
│   ├── onnx_runtime.py   # NEEDS FACTORY INTEGRATION
│   ├── hf_runtime.py     # NEEDS FACTORY INTEGRATION
│   ├── postprocess.py    # NEEDS BIO FORMAT OUTPUT
│   └── types.py          # NEEDS BIO LABEL TYPES
├── core/                # Core Infrastructure
└── services/            # Business Services

tests/
├── test_public_api.py   # Integration tests
├── test_runtime_manager.py # Unit tests
└── test_postprocess.py  # BIO format tests
```

**Structure Decision**: Existing single FastAPI application - modifications to existing files rather than new structure

## Phase 0: Outline & Research
1. **Extract unknowns from Technical Context** above:
   - For each NEEDS CLARIFICATION → research task
   - For each dependency → best practices task
   - For each integration → patterns task

2. **Generate and dispatch research agents**:
   ```
   For each unknown in Technical Context:
     Task: "Research {unknown} for {feature context}"
   For each technology choice:
     Task: "Find best practices for {tech} in {domain}"
   ```

3. **Consolidate findings** in `research.md` using format:
   - Decision: [what was chosen]
   - Rationale: [why chosen]
   - Alternatives considered: [what else evaluated]

**Output**: research.md with all NEEDS CLARIFICATION resolved

## Phase 1: Design & Contracts
*Prerequisites: research.md complete*

1. **Extract entities from feature spec** → `data-model.md`:
   - Entity name, fields, relationships
   - Validation rules from requirements
   - State transitions if applicable

2. **Generate API contracts** from functional requirements:
   - For each user action → endpoint
   - Use standard REST/GraphQL patterns
   - Output OpenAPI/GraphQL schema to `/contracts/`

3. **Generate contract tests** from contracts:
   - One test file per endpoint
   - Assert request/response schemas
   - Tests must fail (no implementation yet)

4. **Extract test scenarios** from user stories:
   - Each story → integration test scenario
   - Quickstart test = story validation steps

5. **Update agent file incrementally** (O(1) operation):
   - Run `.specify/scripts/bash/update-agent-context.sh codex`
     **IMPORTANT**: Execute it exactly as specified above. Do not add or remove any arguments.
   - If exists: Add only NEW tech from current plan
   - Preserve manual additions between markers
   - Update recent changes (keep last 3)
   - Keep under 150 lines for token efficiency
   - Output to repository root

**Output**: data-model.md, /contracts/*, failing tests, quickstart.md, agent-specific file

## Phase 2: Task Planning Approach
*This section describes what the /tasks command will do - DO NOT execute during /plan*

**Task Generation Strategy**:
- Load `.specify/templates/tasks-template.md` as base
- Generate tasks from Phase 1 design docs (contracts, data model, quickstart)
- Each contract → contract test task [P]
- Each entity → model creation task [P]
- Each user story → integration test task
- Implementation tasks to make tests pass

**Ordering Strategy**:
- TDD order: Tests before implementation
- Dependency order: Models before services before UI
- Mark [P] for parallel execution (independent files)

**Estimated Output**: 25-30 numbered, ordered tasks in tasks.md

**IMPORTANT**: This phase is executed by the /tasks command, NOT by /plan

## Phase 2: Task Planning Approach
*This section describes what the /tasks command will do - DO NOT execute during /plan*

**Task Generation Strategy**:
- Load `.specify/templates/tasks-template.md` as base
- Generate tasks based on the three core fixes required:
  1. Runtime factory integration tasks [P]
  2. Startup initialization tasks
  3. BIO format conversion tasks [P]
- Contract test tasks for updated prediction endpoint [P]
- Integration test tasks for end-to-end functionality
- Performance validation tasks for 1000ms budget

**Ordering Strategy**:
- TDD order: Tests before implementation for each fix area
- Dependency order: BIO format (isolated) → Runtime factory → Startup integration
- Mark [P] for parallel execution when tasks affect different files
- Sequential execution when tasks modify same components

**Estimated Task Breakdown**:
- Setup and test infrastructure: 3-4 tasks
- BIO format implementation: 4-5 tasks (types, schemas, postprocess, tests)
- Runtime factory fixes: 3-4 tasks (factory, integration, tests)
- Startup initialization: 3-4 tasks (lifespan, health checks, tests)
- Integration and validation: 4-5 tasks (end-to-end tests, performance)
- **Total**: 17-22 numbered, ordered tasks in tasks.md

**Risk Mitigation in Task Planning**:
- Isolated BIO format tasks first to reduce integration complexity
- Comprehensive test coverage before each implementation phase
- Incremental validation steps to catch issues early

## Phase 3+: Future Implementation
*These phases are beyond the scope of the /plan command*

**Phase 3**: Task execution (/tasks command creates tasks.md)
**Phase 4**: Implementation (execute tasks.md following constitutional principles)
**Phase 5**: Validation (run tests, execute quickstart.md, performance validation)

## Complexity Tracking
*Fill ONLY if Constitution Check has violations that must be justified*

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| [e.g., 4th project] | [current need] | [why 3 projects insufficient] |
| [e.g., Repository pattern] | [specific problem] | [why direct DB access insufficient] |


## Progress Tracking
*This checklist is updated during execution flow*

**Phase Status**:
- [x] Phase 0: Research complete (/plan command)
- [x] Phase 1: Design complete (/plan command)
- [x] Phase 2: Task planning complete (/plan command - describe approach only)
- [ ] Phase 3: Tasks generated (/tasks command)
- [ ] Phase 4: Implementation complete
- [ ] Phase 5: Validation passed

**Execution Checkpoints**:
- [x] Initial Constitution Check: All requirements comply with constitutional principles
- [x] Research phase: Problem analysis and solution approach documented
- [x] Data model: BIO format entities and runtime state definitions created
- [x] API contracts: Updated /api/predict contract with BIO response format
- [x] Quickstart guide: Verification steps for testing functionality
- [x] Post-Design Constitution Check: No new violations introduced

**Gate Status**:
- [x] Initial Constitution Check: PASS
- [x] Post-Design Constitution Check: PASS
- [x] All NEEDS CLARIFICATION resolved
- [x] Complexity deviations documented (none required)

---
*Based on Constitution v2.1.1 - See `/memory/constitution.md`*
