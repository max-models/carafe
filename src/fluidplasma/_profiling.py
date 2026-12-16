"""The scope-profiler tag of fluidplasma's profiling regions.

The tag is registered as opt-in in `fluidplasma`, so the regions record nothing
unless an application enables it (``scope_profiler.setup(enable_tags=["fluidplasma"])``,
``SCOPE_PROFILER_ENABLE_TAGS=fluidplasma`` or ``scope-profiler run --enable-tag
fluidplasma``). Only coarse operations (solves, time steps, runs) have a region: a
disabled region still costs about 0.1 us per call.
"""

_PROFILE_TAGS = ("fluidplasma",)
