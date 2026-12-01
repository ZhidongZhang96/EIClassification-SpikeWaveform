# Data loader layer

## Data overview


| ID | Species | Cohort | Units | Source | Prepared rate (Hz) | has Spike times?
| --- | --- | --- | --- | --- | --- | -- |
| `R1` | Mouse | Neocortex | 63 (34 PYR, 29 PV) | Sukman2022 | 1_000_000 | ❌|
| `R2` | Mouse | Hippocampal CA1 | 449 (377 PYR, 72 PV) | Sukman2022 | 1_000_000 | 5 of 449 |
| `M1` | Macaque | Motor cortex (M1/SMA) | 87 (65 PTN, 22 INT) | ACORN | 1_000_000 |❌ |
| `M2` | Macaque | Visual cortex | 106 (50 E, 56 I) | Su2026 | 1_000_000 |✅ |



| Source | Source-specific documentation | Sampling rate (Hz)|
| --- | --- | -- |
| ACORN | [Soltesz, 2026](https://www.eneuro.org/content/13/10/ENEURO.0394-25.2026) | 100_000 |



> [HIPPIE](data/proceed/HIPPIE) contain processed data from PhysWAP, and originally CellExplorer cell type datasets.


---
## Build and load prepared waveforms

Source modules define raw readers and preparation recipes in `SETTINGS`.
The shared builder selects a cohort and saves prepared waveforms with their
sampling rate, original labels, unit metadata, and preparation settings.
`has_spike_times` and `spike_times_s` follow the same unit order as the
waveforms. Available trains preserve the source timestamps in seconds. A
missing train is `np.nan`, and a supplied train with zero events is an empty
array. Older artifacts report all trains as unavailable. Rebuild them with
`overwrite=True` to include timestamps from the raw release.

```python
from neuron_ei.data import build_proceed_dataset, load_proceed_dataset

build_proceed_dataset("R1")  # Once, with the raw release available.
dataset = load_proceed_dataset("R1")
```

Each artifact is stored at `data/proceed/<dataset_id>/dataset.npz`. The loader
can read it without access to the raw release. Use `overwrite=True` to rebuild
after changing the source or recipe. Both analysis notebooks select a dataset by
ID. Model results include the artifact hash in their path so a rebuild with
different contents uses a separate cache.

Keep Python code and source documentation here and dataset files under the
repository's root `data/` directory.

| Source | Source-specific documentation |
| --- | --- | 
| Faraut | [faraut/README.md](faraut/README.md)  |
| ACORN | [Soltesz, 2026](https://www.eneuro.org/content/13/10/ENEURO.0394-25.2026) |


- **Different labels:** 
Labels vary across dataset, for example E/I, PTN/INT, each dataset's loader should **retain** the original label respetively, and put the unification later to make clean E/I labels.
- 

## Sukman & Stark, 2022

Mouse CA1 and neocortical data in `data/raw/Rodent/Sukman & Stark, 2022/`.
Sources: [paper](https://doi.org/10.1523/ENEURO.0265-22.2022),
[dataset](https://doi.org/10.5281/zenodo.7273925),
[source scripts](https://github.com/EranStarkLab/SpatiotemporalSpiking).

The dataset only provide raw data with detailed spike times for one session. Other sessions only have mean spike waveform.

||PV|PYR|
|--|--|--|
|CA1|72|377|
|Neocortex|29|34|

'Shank' is the physical probe shanke that record the neuron, each has 8 recording channels.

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

- **Native waveforms:** 8 channels × 32 samples at **20 kHz**, in **ADC counts**.
  Each snippet spans 1.6 ms, with sample positions 0–1.55 ms.
- **“Raw” processing:** acquisition filtering (1–5000 Hz), snippet extraction,
  detrending, automatic sorting and manual adjustment already occurred.
  Loading preserves the stored samples, amplitudes and polarity.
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
See [notebook examples](../../notebooks/test_Data.ipynb).
