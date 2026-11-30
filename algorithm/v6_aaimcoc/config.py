"""Environment-derived settings of one algorithm run on a node."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class NodeSettings(BaseSettings):
    """Paths the node hands to the algorithm container.

    The node sets ``AAIMCOC_DATABASE_URI`` to the mount point of the folder database labelled
    ``aaimcoc``; the algorithm wrapper decodes it into the environment before any function runs.
    The folder holds ``labels.csv`` and ``features/<slide_id>.h5``.
    """

    model_config = SettingsConfigDict(extra="ignore")

    data_dir: Path = Field(default=Path("/mnt/aaimcoc"), validation_alias="AAIMCOC_DATABASE_URI")

    @property
    def labels_path(self) -> Path:
        """The node's manifest: ``case_id, slide_id, label``."""
        return self.data_dir / "labels.csv"

    @property
    def features_dir(self) -> Path:
        """Folder of ``<slide_id>.h5`` feature files."""
        return self.data_dir / "features"
