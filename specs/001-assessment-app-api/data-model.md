# Data Model: Runtime Activation and BIO Schema Compliance

## Core Entities

### BioLabel
Extended label format supporting BIO tagging scheme.
- **Current**: Simple labels (TYPE, BRAND, VOLUME, PERCENT)
- **New**: BIO format (B-TYPE, I-TYPE, B-BRAND, I-BRAND, B-VOLUME, I-VOLUME, B-PERCENT, I-PERCENT, O)

### BioEntitySpan
Entity span with BIO-compliant tagging.
- start_index: int (character position, inclusive)
- end_index: int (character position, exclusive)
- entity: BioLabel (BIO-formatted label)

### RuntimeActivationState
Track ML model initialization and readiness.
- States: UNINITIALIZED, WARMING, READY, FAILED, UPDATING
- Fields: current_state, model_id, backend_type, activation_time

## Schema Updates

### API Response (app/api/schemas.py)
Change entity field from simple labels to BIO format.

### Label Types (app/model/types.py)
Update Label literal to include BIO variants.

## Data Flow
Startup → Model Loading → Runtime Ready → BIO Predictions
