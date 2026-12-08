# Data loader layer

## Build and load prepared waveforms

```python
from neuron_ei.data import build_proceed_dataset, load_dataset, load_proceed_dataset

raw = load_dataset("CellExplorer", "raw")
build_proceed_dataset("R1-NC")  # Once, with the raw release available.
prepared = load_proceed_dataset("R1-NC")
```

The builder returns the path to `data/proceed/<dataset_id>/dataset.npz`. The
loader reads that artifact independently of the raw release. Use
`overwrite=True` to rebuild after a source, filter, or recipe change. Model
results are keyed by artifact hash. See the builder and loader docstrings for
the output fields, including spike-time availability. [load_data.py](load_data.py)

## Registered cohorts

| ID | Source | Species | Region | Units | Spike trains in new builds |
| --- | --- | --- | --- | --- | --- |
| `R1-NC` | Sukman2022 | Mouse | Neocortex | 63 (34 PYR, 29 PV) | 0 |
| `R1-HC` | Sukman2022 | Mouse | Hippocampal CA1 | 449 (377 PYR, 72 PV) | 5 |
| `M1-NC` | ACORN | Macaque | Motor cortex (M1/SMA) | 87 (65 PTN, 22 INT) | 0 |
| `M2-NC` | Su2026 | Macaque | Visual cortex (V4) | 106 (50 E, 56 I) | 106 |

`SETTINGS` registers raw sources and their preparation recipes. `DATASETS`
registers cohorts. A filter such as
`("region_area", ("Visual cortex", "Motor cortex"))` includes either area in
source order. Use `region_group` for broad anatomy and `None` for the whole
source. Current recipes target 1 MHz. Saved files report their own rates.
[load_data.py](load_data.py)

The analysis uses `label_group` (E/I). The `region_area` and `region_group`
fields encode intermediate and broad anatomy. The loader retains source
`labels` and `regions`. Prepared cohorts require an E/I assignment for each
unit, and older artifacts derive missing groups from their saved annotations.

## Source notes

- **ACORN.** The release supplies three mean waveform representations at
  100 kHz. [acorn.py](acorn.py), [Soltesz, 2026](https://www.eneuro.org/content/13/10/ENEURO.0394-25.2026)
- **Su2026.** The loader averages V4 snippets and retains their spike times
  for the units included in the waveform analysis. [su2026.py](su2026.py)
- **CellExplorer.** Raw-only, with per-unit waveform grids. The loader
  retains 406 units (44 E, 362 I), and 362 inhibitory units have spike trains.
  The source regions of all 44 excitatory units are `Unknown`. The
  Hippocampus mapping includes the hippocampal formation.
  [cellexplorer.py](cellexplorer.py), [Allen CCF anatomical substructures](https://alleninstitute.github.io/abc_atlas_access/_static/Allen-CCF-2020/substructure.html)

The local [HIPPIE](../../../data/proceed/HIPPIE) directory contains a derivative
CellExplorer export. Historical Faraut instructions are in
[faraut-implementation.md](../../../docs/faraut-implementation.md).

## Sukman & Stark, 2022

Mouse CA1 and neocortical data in `data/raw/Rodent/Sukman & Stark, 2022/`.
Sources: [paper](https://doi.org/10.1523/ENEURO.0265-22.2022),
[dataset](https://doi.org/10.5281/zenodo.7273925),
[source scripts](https://github.com/EranStarkLab/SpatiotemporalSpiking).

### Folder contents

The two `clusters_data*` directories are under `postprocess_data/`.

| Folder/file | Contents | Coverage |
| --- | --- | --- |
| `raw_data/` | Individual spike snippets (`.spk`), cluster assignments (`.clu`), sample timestamps (`.res`), light intervals (`.stm`) and recording metadata (`.xml`). | Session `es25nov11_13`, shank 3 only |
| `tags.mat` | Unit identifiers, regions and `act`/`exc`/`inh` tagging flags. | 980 unit records |
| `clusters_data/` | CSVs with 18 spatial, 8 waveform and 8 spike-timing features. | 512 units |
| `clusters_data_wf_trans/` | CSVs with 24 waveform features from three delta transformations that replace waveform shapes with sparse events. | Same 512 units |
| `results/`, `statistics/` | Model predictions, performance and statistical outputs. | Derived analysis results |

**Saved means are the exception:** `clusters_data_wf_trans/mean_spikes/`
contains all **512 untransformed unit means**, saved before upsampling,
normalization and delta transformation. `clusters_data/mean_spikes/` has only
5 demo means, each matching its counterpart in the full collection. These are
averages of spontaneous recorded spikes; individual events for the other
recordings are not supplied.

Feature CSVs use `0/` for one row per unit; other numbered folders hold
chunk-based features. The loaders ignore these CSVs.

### Waveforms, preprocessing and labels

- **Native waveforms.** Each snippet has 8 channels × 32 samples at **20 kHz**.
  The loaders convert the stored ADC counts to **µV** using the authors'
  Figure 1B settings (8 V full-scale range, 1,000× gain, 16 bits), giving
  0.1220703125 µV/count. The demo session XML lists a 20 V range.
  [Figure 1B acquisition constants](https://github.com/EranStarkLab/SpatiotemporalSpiking/blob/ed133c5132d1badfce4ca8b22129c1ea7d69c53a/src/constants.py#L209-L217)
- **“Raw” processing:** acquisition filtering (1–5000 Hz), snippet extraction,
  detrending, automatic sorting and manual adjustment already occurred.
  Loading preserves the native sampling grid and polarity.
- **Light exclusion:** saved means exclude light intervals plus 10 ms on each
  side. Both loaders keep all recorded spike times by default;
  `remove_light=True` excludes those intervals, including endpoints, without
  changing the saved mean waveforms.
- **Spike-time coverage:** the demo shank supplies times for 15 non-noise
  clusters, including **5 of the 512 units with means** (cluster IDs 2, 3, 6,
  10 and 11). `load_raw_sukman2022()` returns aligned `spike_times_s` vectors
  and a `has_spike_times` flag. The other 507 trains are `np.nan`, distinct
  from a supplied train with zero selected events, which is an empty vector.
- **Mean collection:** 411 PYR and 101 PV units; 449 CA1 and 63 neocortical.
  PYR labels use excitatory connectivity; PV combines optical activation and
  inhibitory connectivity. The loaders retain these source labels.

### Loading

```python
import numpy as np
from neuron_ei.data.sukman2022 import (
    read_sukman2022_overview, load_sukman2022_spikes, load_raw_sukman2022,
)

overview = read_sukman2022_overview()  # All 980 tags and data availability.
spikes = load_sukman2022_spikes("es25nov11_13_3_3")
spikes["waveforms"].shape             # (3544, 8, 32), individual recorded spikes.
spikes["spike_times_ms"]              # Session-relative timestamps in ms.
means = load_raw_sukman2022()         # All 512 saved unit averages.
means["multichannelWF"].shape         # (512, 8, 32).
means["originalWF"].shape             # (512, 32), main channel per unit.
means["has_spike_times"].sum()        # 5 units with recorded spike times.
i = np.flatnonzero(means["has_spike_times"])[0]
means["spike_times_s"][i]             # Session-relative timestamps in seconds.
```

`originalWF` selects the channel with the largest peak-to-peak range;
`main_channel` is zero-based. Means follow tagging-record order.
See [test_Data.ipynb](../../notebooks/test_Data.ipynb) for examples.
