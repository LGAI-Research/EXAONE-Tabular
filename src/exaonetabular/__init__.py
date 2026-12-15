"""In-context prediction for tabular data."""

from importlib import import_module

__version__ = "1.5.0"

_PUBLIC_BINDINGS = {
    "EXAONETabularClassifier": ".classifier",
    "EXAONETabularRegressor": ".regressor",
}
__all__ = [*sorted(_PUBLIC_BINDINGS), "__version__"]


def __getattr__(name: str):
    try:
        module = _PUBLIC_BINDINGS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value
