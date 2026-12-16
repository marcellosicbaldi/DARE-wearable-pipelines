"""Explicit gait policy; the upstream worker has an independent environment."""
from dataclasses import dataclass
import os
from pathlib import Path

UPSTREAM_COMMIT = 'e520f335aaa56d5e32c7ad0979825275a9ddccf2'
UPSTREAM_TREE_SHA256 = 'c58c2ad8aa59969b331f953ff1775bd4ed4b27a072969a3ef9c88956f8404966'
GAIT_POLICY = 'mobgap-ionescu-trust-gravity-v1'


@dataclass(frozen=True)
class GaitOptions:
    engine: str = 'mobgap_trust_gravity'
    worker_python: str | None = None

    def validate(self):
        if self.engine not in ('mobgap_trust_gravity', 'legacy'):
            raise ValueError('Gait engine must be mobgap_trust_gravity or explicit legacy.')

    def executable(self):
        self.validate()
        value = self.worker_python or os.environ.get('DARE_GAIT_PYTHON')
        if not value:
            raise ValueError('Set lower_back.gait.worker_python or DARE_GAIT_PYTHON to the pinned gait environment; no legacy fallback is applied.')
        path = Path(value).expanduser().absolute()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f'Gait worker interpreter is unavailable: {path}')
        # Do not resolve the venv interpreter symlink to its base interpreter.
        return str(path)

    @classmethod
    def from_mapping(cls, values=None):
        result = cls(**(values or {}))
        result.validate()
        return result
