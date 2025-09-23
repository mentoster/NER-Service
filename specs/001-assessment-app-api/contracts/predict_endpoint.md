# API Contract: POST /api/predict

## Updated Response Format (BIO Compliance)
Entity field changes from simple labels to BIO format:
- Old: "TYPE", "BRAND", "VOLUME", "PERCENT"
- New: "B-TYPE", "I-TYPE", "B-BRAND", "I-BRAND", "B-VOLUME", "I-VOLUME", "B-PERCENT", "I-PERCENT"

## Example Response
```json
[
  {"start_index": 0, "end_index": 21, "entity": "B-TYPE"},
  {"start_index": 22, "end_index": 24, "entity": "B-VOLUME"}
]
```

## Error Response Example
```json
{
  "error": {
    "code": "runtime_unavailable",
    "message": "model runtime is not available"
  }
}
```

## Performance Requirement
End-to-end HTTP latency (p95) must remain below 1000ms with the default model bundle
