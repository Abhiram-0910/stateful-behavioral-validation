"""Exceptions shared by modules that cannot import each other."""


class ConfigError(ValueError):
    """The configuration file or the model manifest is invalid."""
