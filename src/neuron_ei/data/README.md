# Extracellular waveform datasets

## Analysis populations

Three source datasets contribute **705 units** to four cohorts. Each unit
contributes one mean waveform. E and I are the project’s excitatory and
inhibitory groups. The table retains the original labels because the studies
identified different cell populations.

| Cohort | Source | Species | Recording site | Units | E | I | Units with spike times |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| M1-NC | ACORN | Macaque | Motor cortex, M1/SMA | 87 | 65 PTN | 22 INT | 0 |
| M2-NC | Su2026 | Macaque | Visual cortex, V4 | 106 | 50 E | 56 I | 106 |
| R1-NC | Sukman2022 | Mouse | Neocortex, area unspecified | 63 | 34 PYR | 29 PV | 0 |
| R1-HC | Sukman2022 | Mouse | Hippocampus, CA1 | 449 | 377 PYR | 72 PV | 5 |

Spike-time counts refer to units with recorded timestamps in the prepared
cohort. A zero indicates unavailable timing data. R1-NC and R1-HC are regional
subsets of the same study.

## Source populations and provenance

### ACORN · M1-NC

Soltesz et al. (2026) identified pyramidal tract neurons (PTN) by antidromic
stimulation and interneurons (INT) by optogenetic stimulation. The release
groups M1 and supplementary motor area recordings under one `M1/SMA` label.
It includes original, cleaned and normalized means, spike widths and
signal-to-noise ratios. [Paper](https://doi.org/10.1523/ENEURO.0394-25.2026) ·
[Dataset](https://doi.org/10.25405/ncl.34838949)

### Su & El-Shamayleh · M2-NC

Su & El-Shamayleh (2026) optotagged excitatory and inhibitory neurons in V4.
The release README reports 120 units. The local `_Laser` manifest and files
contain 119 distinct units (59 E, 60 I). Excluding the 13 triphasic waveforms
marked in Supplementary Fig. S5 (9 E, 4 I) leaves 106. Mean waveforms and
timestamps include spikes during optical stimulation.
[Paper](https://www.nature.com/articles/s41467-026-76521-4) ·
[Dataset and code](https://zenodo.org/records/21342746)

### Sukman & Stark · R1-NC and R1-HC

Sukman & Stark (2022) provide 980 tagging records and 512 saved unit means.
Excitatory connectivity identifies 411 pyramidal cells (PYR). Among 101
units labeled PV, 80 have optical activation alone, 8 have inhibitory
connectivity alone and 13 have both. The PV group therefore includes cells
without direct optical identification.
[Paper](https://doi.org/10.1523/ENEURO.0265-22.2022) ·
[Dataset](https://zenodo.org/records/7273925) ·
[Source code](https://github.com/EranStarkLab/SpatiotemporalSpiking)

The untransformed means in `clusters_data_wf_trans/mean_spikes/` exclude
light intervals and 10 ms on either side. Each mean has eight channels.
The analysis uses the channel with the largest peak-to-peak amplitude.
Individual spikes are available from one demonstration shank, covering five
CA1 units with saved means. Amplitudes follow the authors’
[Figure 1B calibration](https://github.com/EranStarkLab/SpatiotemporalSpiking/blob/ed133c5132d1badfce4ca8b22129c1ea7d69c53a/src/constants.py#L209-L217)
of 0.12207 µV/count (8 V range). The demonstration XML lists 20 V.

## Waveform metadata

| Cohort | Input waveform | Native rate | Native samples | Prepared samples at 1 MHz |
| --- | --- | ---: | ---: | ---: |
| M1-NC | Source-cleaned mean (`cleanWF`) | 100 kHz | 201 | 2,001 |
| M2-NC | Mean of sorted spike snippets | 30 kHz | 52 | 1,701 |
| R1-NC | Main-channel spontaneous mean | 20 kHz | 32 | 1,551 |
| R1-HC | Main-channel spontaneous mean | 20 kHz | 32 | 1,551 |

`unit_id` identifies a unit within its source. `labels` and `regions` preserve
the source annotations. `label_group`, `region_area` and `region_group` give
the E/I class and two levels of anatomical grouping. `native_fs_hz` and
`fs_hz` describe the input and resampled grids. `has_spike_times` indicates
whether `spike_times_s` contains recorded timestamps in seconds.

## Additional reference collection

The [CellExplorer ground-truth collection](https://cellexplorer.org/tutorials/ground-truth-tutorial/)
is separate from the four cohorts. After excluding juxtacellular records
and one duplicate, the local collection contains 406 units. All 44 pyramidal
units lack species and region annotations. The 362 inhibitory units have
mouse annotations and spike trains. Waveform time grids vary by unit.
