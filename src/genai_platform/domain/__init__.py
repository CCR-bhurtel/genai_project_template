"""Domain layer: pure value objects, ports (Protocols), and policies.

Invariant: nothing in this package imports from ``application``, ``adapters``, ``bootstrap``,
or any framework / vendor SDK. Only the standard library and Pydantic are allowed.
Enforced by ``tests/unit/test_architecture.py``.
"""
