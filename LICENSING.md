# Licensing

This repository is dual-licensed by content type.

| Content | Paths | License |
|---------|-------|---------|
| Code | `src/`, `tests/`, `run_all.sh`, `paper/tools/` | MIT, see [LICENSE](LICENSE) |
| Manuscript, figures, results, and data | `paper/` (text, PDF, and figure files), `figures/`, `figures_alanine/`, `figures_prinz/`, `results/`, `data/`, `README.md`, `LICENSING.md` | CC BY 4.0, see [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0) |

Copyright (c) 2026 Jaiveer Bassi for both rows.

`CITATION.cff` describes the repository as a software work and therefore records
the MIT license for the code; the CC BY 4.0 terms for the manuscript, figures,
results, and data are in [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0). The tooling under
`paper/tools/` is MIT like the rest of the code, while the manuscript files it
reads and generates are CC BY 4.0. The raw alanine trajectories are not
redistributed here (`data/alanine/*.dcd` is gitignored); see `results/NOTE.md`
for their provenance.
