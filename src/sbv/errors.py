"""Exceptions shared by modules that cannot import each other."""


class ConfigError(ValueError):
    """The configuration file or the model manifest is invalid."""


class ProbeError(RuntimeError):
    """A probe could not be carried out as its configuration says."""
