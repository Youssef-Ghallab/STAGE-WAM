"""Tasks of the active LIBERO suite, chosen by the environment variable STAR_SUITE (default libero_10 = LIBERO-Long).

Every module reads task constants through `from star import tasks`; this module re-exports the chosen suite's module
(star/suites/<suite>.py). scripts/env.sh exports STAR_SUITE from SUITE (configs/cluster.env or the command line).
"""

import os

from star.suites import load

_suite = load(os.environ.get("STAR_SUITE", "libero_10"))
if _suite.texts_sha256() != _suite.TEXTS_SHA256:
    raise RuntimeError(f"{_suite.SUITE}: phase texts differ from the frozen version")
globals().update({k: v for k, v in vars(_suite).items() if not k.startswith("__")})
