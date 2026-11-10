# Data loader layer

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

