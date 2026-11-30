"""Forecasting harness (M5): T1 origins, baselines and metrics.

Forecast inputs are read only through ``information.AsOf`` (records available before the
checkpoint, plus the fitted set at t0). Retrospective quantities (targets, stint end, race
eligibility) live in ``scoring`` and are never forecast inputs.
"""
