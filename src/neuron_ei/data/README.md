# Data loader layer

| Source | Source-specific documentation | Sampling rate (Hz)|
| --- | --- | -- |
| ACRON | [Soltesz, 2026](https://www.eneuro.org/content/13/10/ENEURO.0394-25.2026) | 100_000|




> [HIPPIE](data/proceed/HIPPIE) contain processed data from PhysWAP, and originally CellExplorer cell type datasets.


---
Each subfolder owns one data source from raw input through prepared-data
loading. Store Python code and source documentation here; store dataset files
under the repository's root `data/` directory.

| Source | Source-specific documentation |
| --- | --- | 
| Faraut | [faraut/README.md](faraut/README.md)  |
| ACRON | [Soltesz, 2026](https://www.eneuro.org/content/13/10/ENEURO.0394-25.2026) | 


- **Different labels:** 
Labels vary across dataset, for example E/I, PTN/INT, each dataset's loader should **retain** the original label respetively, and put the unification later to make clean E/I labels.
- 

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

- **Native waveforms:** 8 channels × 32 samples at **20 kHz**, in **ADC counts**.
  Each snippet spans 1.6 ms, with sample positions 0–1.55 ms.
- **“Raw” processing:** acquisition filtering (1–5000 Hz), snippet extraction,
  detrending, automatic sorting and manual adjustment already occurred.
  Loading preserves the stored samples, amplitudes and polarity.
- **Light exclusion:** saved means exclude light intervals plus 10 ms on each
  side. Individual-spike loading keeps all events by default;
  `remove_light=True` applies that exclusion, including interval endpoints.
- **Mean collection:** 411 PYR and 101 PV units; 449 CA1 and 63 neocortical.
  PYR labels use excitatory connectivity; PV combines optical activation and
  inhibitory connectivity. The loaders retain these source labels.

### Loading

```python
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
```

`originalWF` selects the channel with the largest peak-to-peak range;
`main_channel` is zero-based. Means follow tagging-record order.
See [notebook examples](../../notebooks/test_Data.ipynb).
