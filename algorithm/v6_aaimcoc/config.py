"""Environment-derived settings of one algorithm run on a node."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class NodeSettings(BaseSettings):
    """Paths the node hands to the algorithm container.

    The node sets ``FEATURES_DATABASE_URI`` to the mount point of the database labelled
    ``features``; the algorithm wrapper decodes it into the environment before any function runs.
    """

    model_config = SettingsConfigDict(extra="ignore")

    features_database_uri: Path = Path("/mnt/features")
