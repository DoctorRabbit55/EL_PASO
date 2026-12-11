<!--
SPDX-FileCopyrightText: 2026 GFZ Helmholtz Centre for Geosciences
SPDX-FileContributor: Bernhard Haas

SPDX-License-Identifier: Apache-2.0
-->

# Conjunctions

Find magnetic conjunctions between two spacecraft from their processed output and return them as
an event catalog (`pandas.DataFrame`).

```python
from datetime import timedelta

import el_paso as ep
from el_paso.dataset import MatchConstraint, RangeFilter, find_conjunctions

catalog = find_conjunctions(
    rbsp_a,
    rbsp_b,
    constraints=[
        MatchConstraint("L_star", 0.5),
        MatchConstraint("MLT_Eq", 1.0, "circular", period=24),
    ],
    filters=[RangeFilter("Kp", max=3)],
    max_time_lag=timedelta(minutes=30),
)
catalog.to_parquet("conjunctions.parquet")
```

::: el_paso.dataset.find_conjunctions

::: el_paso.dataset.MatchConstraint

::: el_paso.dataset.RangeFilter
