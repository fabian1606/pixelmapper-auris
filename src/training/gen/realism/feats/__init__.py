"""Pattern statistics. Importing this package registers every feature module."""

from gen.realism.feats import arrangement, rhythm, structure, timing  # noqa: F401  (registration)
from gen.realism.feats.registry import REGISTRY, compute_all, registry_version  # noqa: F401
