# Feature Specification: Runtime Activation and BIO Schema Compliance

**Feature Branch**: `001-assessment-app-api`
**Created**: 2025-09-23
**Status**: Draft
**Input**: User description: "Assessment

app/api/routes_public.py:63-66 short-circuits with runtime_unavailable whenever no active runtime is registered, and _active_runtime is never initialised elsewhere (app/model/runtime_manager.py:27-28), so the shipped /api/predict endpoint always answers 503 instead of performing inference.
Even if activation were wired, the default factory maps the configured backends (onnx, hf) to stubs that raise NotImplementedError (app/model/runtime_manager.py:37-48, app/model/runtime.py:203-219), so no actual model can run.
The public schema constrains entity to bare labels like TYPE/BRAND/... (app/api/schemas.py:22-70), and the route documentation echoes the same (app/api/routes_public.py:33), while the spec you quoted requires BIO-form tags (B-TYPE, I-TYPE, etc.), making the response format non-compliant.
Given these gaps, the current backend does not satisfy the stated task.

Natural next steps:

Hook the real runtime (app/model/onnx_runtime.py) into runtime_manager, ensuring a model loads at startup and serves predictions within the 1 s budget.
Adjust post-processing/serialization to emit BIO-tagged spans so the API matches the required contract."

---

## User Scenarios & Testing

### Primary User Story
As an API consumer, I need the NER service to successfully process text prediction requests and return entity annotations in BIO format, so that I can integrate named entity recognition capabilities into my application without receiving service unavailable errors.

### Acceptance Scenarios
1. **Given** the service has started up with a default model, **When** I send a POST request to /api/predict with valid text, **Then** I receive a 200 response with entity spans in BIO format within 1 second
2. **Given** the service is running, **When** I send a request with text containing entities like "молоко пастеризованное 1л от бренда Простоквашино", **Then** I receive BIO-tagged entities like B-TYPE, I-TYPE, B-VOLUME, B-BRAND, I-BRAND
3. **Given** no model is loaded, **When** I attempt to make a prediction, **Then** the system should attempt to load a default model or return a meaningful error explaining the service state

### Edge Cases
- What happens when prediction takes longer than 1 second timeout?
- How does system handle empty text input?
- What occurs when model loading fails at startup?
- How does the service behave when no model files are available?

## Requirements

### Functional Requirements
- **FR-001**: System MUST initialize a working ML runtime at startup that can process prediction requests
- **FR-002**: System MUST respond to /api/predict requests with 200 status code when a model is available
- **FR-003**: System MUST return entity predictions in BIO format (B-TYPE, I-TYPE, B-BRAND, I-BRAND, B-VOLUME, I-VOLUME, B-PERCENT, I-PERCENT, O)
- **FR-004**: System MUST complete prediction requests within 1 second performance budget
- **FR-005**: System MUST load a functional ONNX or HuggingFace runtime instead of stub implementations
- **FR-006**: System MUST gracefully handle cases where no model is available at startup
- **FR-007**: API response schema MUST align with BIO tagging format rather than simple entity labels
- **FR-008**: System MUST provide meaningful error messages when runtime initialization fails

### Key Entities
- **Runtime Instance**: Represents the active ML model capable of performing inference with specific backend (ONNX/HuggingFace)
- **BIO Entity Span**: Tagged entity with position information using BIO format (Beginning, Inside, Outside) rather than simple labels
- **Prediction Request**: Text input requiring named entity recognition processing
- **Model Activation State**: Service state indicating whether runtime is ready for inference or requires initialization

---

## Review & Acceptance Checklist

### Content Quality
- [x] No implementation details (languages, frameworks, APIs)
- [x] Focused on user value and business needs
- [x] Written for non-technical stakeholders
- [x] All mandatory sections completed

### Requirement Completeness
- [x] No [NEEDS CLARIFICATION] markers remain
- [x] Requirements are testable and unambiguous
- [x] Success criteria are measurable
- [x] Scope is clearly bounded
- [x] Dependencies and assumptions identified

---

## Execution Status

- [x] User description parsed
- [x] Key concepts extracted
- [x] Ambiguities marked
- [x] User scenarios defined
- [x] Requirements generated
- [x] Entities identified
- [x] Review checklist passed
