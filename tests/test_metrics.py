import re

import pytest

from app.core import metrics as m


def test_registry_contains_expected_metrics():
    names = {mf.name for mf in m.registry.collect()}
    assert "http_requests_total" in names
    assert "predict_latency_ms" in names
    assert "active_model_info" in names
    assert "errors_total" in names


def test_predict_latency_histogram_observed():
    # Observe a sample for a model and ensure the histogram count/sum are exposed
    m.observe_predict_latency("test-model", 123.0)
    content = m.generate_latest_metrics().decode("utf-8")
    # Ensure the labeled count and sum samples exist and the count >= 1
    cnt = re.search(r'predict_latency_ms_count\{model_id="test-model"\}\s+([0-9]+(?:\.[0-9]+)?)', content)
    s = re.search(r'predict_latency_ms_sum\{model_id="test-model"\}\s+([0-9]+(?:\.[0-9]+)?)', content)
    assert cnt, "predict_latency_ms_count for label test-model not found in exposition"
    assert s, "predict_latency_ms_sum for label test-model not found in exposition"
    assert float(cnt.group(1)) >= 1.0
    assert float(s.group(1)) >= 123.0


def test_http_request_counter_incremented():
    # Increment a labeled HTTP counter and assert the label appears in exposition
    m.inc_http_request("/health", "GET", "200")
    content = m.generate_latest_metrics().decode("utf-8")
    match = re.search(r'http_requests_total\{path="/health",method="GET",status="200"\}\s+([0-9]+(?:\.[0-9]+)?)', content)
    assert match, "http_requests_total label set not present in exposition"
    assert float(match.group(1)) >= 1.0
