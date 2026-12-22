from __future__ import annotations

__all__ = ["app"]


def __getattr__(name: str):
    if name == "app":
        from tune_coach.web.server import app

        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
