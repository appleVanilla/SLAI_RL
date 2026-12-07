"""Minimal stand-in for the Visualizer get_local decorator (no-op unless activated; never activated here)."""
class get_local(object):
    cache = {}
    is_activate = False

    def __init__(self, varname):
        self.varname = varname

    def __call__(self, func):
        return func

    @classmethod
    def clear(cls):
        for k in cls.cache:
            cls.cache[k] = []

    @classmethod
    def activate(cls):
        cls.is_activate = True
