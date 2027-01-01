from importlib import import_module as _import_module


__all__ = [
    "models",
    "run_gnn_node_worker",
    "run_idgnn_link_worker",
    "integrate_edge_tf"
]


_EXPORTS = {
    "models": (".models", None),
    "run_gnn_node_worker": (".node_worker", "run_gnn_node_worker"),
    "run_idgnn_link_worker": (".link_worker", "run_idgnn_link_worker"),
    "integrate_edge_tf": (".utils", "integrate_edge_tf"),
}


def __getattr__(name):
    if name in _EXPORTS:
        module_name, attribute = _EXPORTS[name]
        module = _import_module(module_name, __name__)
        value = module if attribute is None else getattr(module, attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
