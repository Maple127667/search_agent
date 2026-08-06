"""Maintenance workflow failures."""


class MaintenanceError(RuntimeError):
    """Base maintenance workflow error."""


class UnsupportedJobError(MaintenanceError):
    """The worker received a job kind it cannot safely execute."""

