from __future__ import annotations


def has_concrete_fhe() -> bool:
    try:
        import concrete.fhe  # noqa
        return True
    except Exception:
        return False


def has_concrete_ml() -> bool:
    try:
        import concrete.ml  # noqa
        return True
    except Exception:
        return False
