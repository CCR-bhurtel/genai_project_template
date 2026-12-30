"""Driven ports (Protocols). Adapters in ``genai_platform.adapters.outbound`` implement these.

Every port is ``runtime_checkable`` so the contract suites in ``tests/contract`` can assert
structural compliance in addition to behaviour.
"""
