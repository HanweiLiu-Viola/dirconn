"""TOML configurations of the session pipeline fixtures (``tests/conftest.py``)."""

from __future__ import annotations

PIPELINE_CONFIG = """\
[prepare]
resample_hz = "null"

[estimation]
methods = ["gc", "pdc", "adtf"]
order = "bic"
order_max = 6

[controls]
time_reversal = true

[statistics]
n_surrogates = 19
"""

TIME_REVERSAL_CONFIG = """\
[prepare]
resample_hz = "null"

[estimation]
methods = ["gc"]
order = "bic"
order_max = 6

[estimation.ssgc]
check_order_stability = false

[controls]
time_reversal = true
time_reversal_methods = ["gc", "ssgc"]

[statistics]
test = "none"
"""

FAILURE_CONFIG = """\
[prepare]
resample_hz = "null"

[estimation]
methods = ["gc", "pdc"]
order = "bic"
order_max = 6

[estimation.gc]
order = 100000

# off: [estimation.gc] applies to the time reversal of gc too, which would fail as well
[controls]
time_reversal = false

[statistics]
n_surrogates = 19
"""

EPOCHED_CONFIG = """\
[input]
level = "sensor"
datatypes = ["eeg"]

[prepare]
resample_hz = "null"

[prepare.lock]
events = ["cue"]
tmin = -0.5
tmax = 1.0

[estimation]
methods = ["gc", "wdtf"]
order = 2

[estimation.wdtf]
window = 0.5
step = 0.25

[controls]
time_reversal = true

[statistics]
n_surrogates = 5
"""

DESIGN_CONFIG = """[prepare]
resample_hz = "null"

[estimation]
methods = ["gc"]
order = "bic"
order_max = 4

[estimation.freqs]
start = 1.0
stop = 40.0
step = 1.0

[estimation.ssgc]
check_order_stability = false

[controls]
time_reversal = true
time_reversal_methods = ["gc", "ssgc"]

[statistics]
test = "none"

[design]
condition_entity = "acq"
conditions = ["MedOff", "MedOn"]
combine_over = ["task", "run"]
combined_task_label = "pooled"
min_valid_seconds = 5
"""
