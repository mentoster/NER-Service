# Quickstart: Runtime Activation and BIO Schema Compliance

## Test Service Functionality

### Check Service Health
```bash
curl http://localhost:8080/health
# Expected: runtime_ready: true
```

### Test Prediction Endpoint
```bash
curl -X POST "http://localhost:8080/api/predict" \
  -H "Content-Type: application/json" \
  -d '{"input": "молоко 1л Простоквашино"}'
# Expected: BIO format entities (B-TYPE, B-VOLUME, B-BRAND)
```

## Success Criteria
- Service returns 200 instead of 503
- Entities use BIO format
- End-to-end HTTP latency (p95) under 1000ms during local smoke test
