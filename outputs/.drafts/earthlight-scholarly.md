# Scholarly evidence: recovering period and surface state from disk-integrated light

**Question.** What does the literature say about recovering (a) rotation period and
(b) surface/content state from disk-integrated reflected light, and which
baselines are standard? **Scope:** field review. **Decision:** what experiment to
run next and what baseline it must include. **Non-goals:** final engineering
sign-off. **Boundary:** OpenAlex and arXiv, 2026-12-11.

| ID | Source | Question | Depth | Locator | Relation |
| --- | --- | --- | --- | --- | --- |
| S1 | Cowan & Strait, Determining reflectance spectra of surfaces and clouds on exoplanets (ApJL 2013) | Q2 | full | §I–§IV, rotational unmixing | supports |
| S2 | Teinturier et al., Mapping the surface of partially cloudy exoplanets is hard (2022) | Q2 | full | §1–§6, Tables 1–2 | supports |
| S3 | RotNet: stellar rotation periods with CNNs (2020) | Q1 | abstract | arXiv:2012.01985 abstract | supports |
| S4 | ROOSTER: ML tool for Kepler rotation periods (2021) | Q1 | abstract | arXiv:2101.10152 abstract | supports |
| S5 | Advancing ML for stellar activity and exoplanet period rotation (2024) | Q1 | abstract | arXiv:2409.05482 abstract | supports |
| S6 | Earth's albedo variations 1998-2014 from earthshine (2016) | Q2 | abstract | arXiv:1604.05880 abstract | contextual |
| S7 | Planet Earth in reflected and polarized light III (2025) | Q2 | abstract | arXiv:2509.13415 abstract | contextual |

## Consensus

- Rotation period is recoverable from photometric light curves, and machine
  learning is a standard tool for it (S3, S4, S5; conditions: long, dense,
  quasi-continuous photometry such as Kepler).
- Standard baselines for period recovery are the Lomb–Scargle periodogram, the
  autocorrelation function, and wavelet analysis (S3, S4, S5).

## Disagreements

- Whether learned models beat classical periodograms broadly, or only in the
  noisy/ambiguous regime: S3/S4 report gains over ACF and CNN baselines, S5
  still seeds ML with Lomb–Scargle estimates. Resolution: a controlled comparison
  on synthetic data with known periods, which is what we can run.

## Trajectories

- Period recovery: Lomb–Scargle → autocorrelation/wavelet automation (S4) →
  CNN/regression models (S3) → hybrid ML seeded by LS (S5).
- Surface recovery: spectral unmixing of Earth photometry (S1) → Bayesian
  retrieval showing degeneracy under clouds (S2) → decade-long polarization
  catalogs and 3D models (S7).

## Source status

Checked 2026-12-11: S1 published (ApJL), S6 published (JGR), S2–S5, S7 preprints
on arXiv. No retractions or expressions of concern in the metadata checked.

## What the literature does not settle

- How much a *graph* representation adds over classical periodograms on dense
  light curves with known truth.
- Whether surface patchiness is recoverable at all without multi-day phase
  coverage (S2 says partly cloudy mapping is hard).

## Handback

- **Supports:** our period experiment is a standard task and needs a Lomb–Scargle
  baseline to be credible (S3–S5); our patchiness result (features beat the GNN)
  is consistent with S2's degeneracy finding.
- **Cannot support:** claims that an event graph beats classical periodograms
  without that baseline, or that surface maps are uniquely recoverable.

```json
{
  "schema": "scholarly-evidence.v1",
  "question": "How is rotation period and surface state recovered from disk-integrated reflected light, and what baselines are standard?",
  "scope": "field",
  "searches": [
    {"id": "Q1-a", "question": "Q1", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "disk-integrated light curve rotation period exoplanet", "searched_on": "2026-12-11", "status": "completed", "returned": 3433, "screened": 5, "included_source_ids": []},
    {"id": "Q1-b", "question": "Q1", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "photometric variability rotation period starspots baseline", "searched_on": "2026-12-11", "status": "completed", "returned": 1054, "screened": 5, "included_source_ids": []},
    {"id": "Q1-c", "question": "Q1", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "Lomb-Scargle periodogram rotation period photometry", "searched_on": "2026-12-11", "status": "completed", "returned": 3506, "screened": 5, "included_source_ids": []},
    {"id": "Q2-a", "question": "Q2", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "inverse problem surface map from disk-integrated photometry", "searched_on": "2026-12-11", "status": "completed", "returned": 2856, "screened": 5, "included_source_ids": ["S1"]},
    {"id": "Q2-b", "question": "Q2", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "Earthshine Earth albedo light curve variability", "searched_on": "2026-12-11", "status": "completed", "returned": 249, "screened": 5, "included_source_ids": []},
    {"id": "Q1-arxiv", "question": "Q1", "index": "arxiv", "endpoint": "https://export.arxiv.org/api/query", "query": "all:\"rotation period\" AND all:\"light curve\" AND all:\"machine learning\"", "searched_on": "2026-12-11", "status": "completed", "returned": 14, "screened": 6, "included_source_ids": ["S3", "S4", "S5"]},
    {"id": "Q2-arxiv", "question": "Q2", "index": "arxiv", "endpoint": "https://export.arxiv.org/api/query", "query": "all:\"surface\" AND all:\"exoplanet\" AND all:\"photometry\"", "searched_on": "2026-12-11", "status": "completed", "returned": 150, "screened": 6, "included_source_ids": ["S1", "S2"]},
    {"id": "Q2-arxiv-2", "question": "Q2", "index": "arxiv", "endpoint": "https://export.arxiv.org/api/query", "query": "all:\"Earthshine\" AND all:\"albedo\"", "searched_on": "2026-12-11", "status": "completed", "returned": 7, "screened": 6, "included_source_ids": ["S6", "S7"]}
  ],
  "sources": [
    {"id": "S1", "arxiv": "1302.0006", "doi": "10.1088/2041-8205/765/1/l17", "title": "Determining reflectance spectra of surfaces and clouds on exoplanets", "year": 2013, "venue": "ApJL", "publication_status": "published", "read_depth": "full", "locator": "§II.3 rotational unmixing, §III applicability", "access": "read", "relation": "supports", "questions": ["Q2"]},
    {"id": "S2", "arxiv": "2201.00825", "title": "Mapping the surface of partially cloudy exoplanets is hard", "year": 2022, "venue": "arXiv", "publication_status": "preprint", "read_depth": "full", "locator": "§1 degeneracy, §3.1 period note, §3.2 eight days, §4.2 EPIC", "access": "read", "relation": "supports", "questions": ["Q2"]},
    {"id": "S3", "arxiv": "2012.01985", "title": "RotNet: fast and scalable estimation of stellar rotation periods using CNNs", "year": 2020, "venue": "arXiv", "publication_status": "preprint", "read_depth": "abstract", "locator": "arXiv abstract", "access": "read", "relation": "supports", "questions": ["Q1"]},
    {"id": "S4", "arxiv": "2101.10152", "title": "ROOSTER: a machine-learning analysis tool for Kepler stellar rotation periods", "year": 2021, "venue": "arXiv", "publication_status": "preprint", "read_depth": "abstract", "locator": "arXiv abstract", "access": "read", "relation": "supports", "questions": ["Q1"]},
    {"id": "S5", "arxiv": "2409.05482", "title": "Advancing machine learning for stellar activity and exoplanet period rotation", "year": 2024, "venue": "arXiv", "publication_status": "preprint", "read_depth": "abstract", "locator": "arXiv abstract", "access": "read", "relation": "supports", "questions": ["Q1"]},
    {"id": "S6", "arxiv": "1604.05880", "doi": "10.1002/2015jd024247", "title": "Earth's albedo variations 1998-2014 as measured from ground-based earthshine observations", "year": 2016, "venue": "JGR Atmospheres", "publication_status": "published", "read_depth": "abstract", "locator": "arXiv abstract", "access": "read", "relation": "contextual", "questions": ["Q2"]},
    {"id": "S7", "arxiv": "2509.13415", "title": "Planet Earth in reflected and polarized light III", "year": 2025, "venue": "arXiv", "publication_status": "preprint", "read_depth": "abstract", "locator": "arXiv abstract", "access": "read", "relation": "contextual", "questions": ["Q2"]}
  ],
  "claims": [
    {"id": "C0", "kind": "result", "text": "Rotation rate can be recovered from a planet's rotational colour/light variations, and existing work treats that measurement as readily available.", "status": "verified", "support": [{"source_id": "S1", "relation": "supports", "locator": "§I (rotation rate from rotational colour variations)", "status": "verified"}, {"source_id": "S2", "relation": "supports", "locator": "§3.1 (period readily measured with time-resolved photometry)", "status": "verified"}]},
    {"id": "C1", "kind": "result", "text": "Machine learning is a standard, actively developed tool for stellar rotation periods from photometric light curves.", "status": "partial", "support": [{"source_id": "S3", "relation": "supports", "locator": "abstract", "status": "partial"}, {"source_id": "S4", "relation": "supports", "locator": "abstract", "status": "partial"}, {"source_id": "S5", "relation": "supports", "locator": "abstract", "status": "partial"}]},
    {"id": "C2", "kind": "method", "text": "Lomb-Scargle, autocorrelation and wavelet analyses are the established period-recovery methods against which ML is benchmarked.", "status": "partial", "support": [{"source_id": "S4", "relation": "supports", "locator": "abstract (wavelet, ACF, composite spectrum)", "status": "partial"}, {"source_id": "S3", "relation": "supports", "locator": "abstract (baselines vs random forest, CNN, ACF)", "status": "partial"}]},
    {"id": "C3", "kind": "result", "text": "Surface reflectance spectra of clouds, ocean and land can be extracted from disk-integrated, time-resolved multiband Earth photometry without a priori surface knowledge.", "status": "verified", "support": [{"source_id": "S1", "relation": "supports", "locator": "§II.3 rotational unmixing, Figure 3", "status": "verified"}]},
    {"id": "C4", "kind": "result", "text": "Inferring a surface map from disk-integrated light is degenerate, and clouds aggravate it; one rotation is hopeless while about eight days of photometry support a low-resolution map.", "status": "verified", "support": [{"source_id": "S2", "relation": "supports", "locator": "§1 and §3.2", "status": "verified"}]},
    {"id": "C5", "kind": "absence", "text": "No source in the searched indexes compares an event-graph representation against classical periodograms for rotation-period recovery.", "status": "partial", "search_ids": ["Q1-a", "Q1-b", "Q1-c", "Q1-arxiv"], "support": [{"source_id": "S4", "relation": "contextual", "locator": "abstract: ML vs classical methods, no graph representation", "status": "partial"}], "boundary": "OpenAlex and arXiv keyword searches on 2026-12-11; not a proof of absence"}
  ],
  "synthesis": {
    "consensus": [
      {"claim": "Rotation rate is recoverable from a planet's rotational light variations and is treated as readily available.", "source_ids": ["S1", "S2"], "conditions": "time-resolved photometry over at least a rotation"},
      {"claim": "Classical periodograms and autocorrelation are the reference methods for period recovery.", "source_ids": ["S3", "S4"], "conditions": "comparing any new period estimator"}
    ],
    "disagreements": [
      {"claim": "Whether learned models broadly beat classical periodograms.", "sides": [{"position": "ML improves on ACF and CNN baselines.", "source_ids": ["S3", "S4"]}, {"position": "ML still starts from Lomb-Scargle estimates, suggesting only incremental gains.", "source_ids": ["S5"]}], "resolution": "controlled comparison on synthetic light curves with exactly known periods"}
    ],
    "trajectories": [
      {"name": "period recovery", "source_ids": ["S4", "S3", "S5"], "change": "from Lomb-Scargle and autocorrelation automation to CNN regression and hybrid ML seeded by LS"},
      {"name": "surface recovery", "source_ids": ["S1", "S2", "S7"], "change": "from spectral unmixing of Earth photometry to Bayesian retrieval showing cloud degeneracy and decade-long polarization modelling"}
    ],
    "open_questions": [
      "How much does a graph representation add over classical periodograms on dense light with known truth?",
      "Is surface patchiness recoverable without multi-day phase coverage?"
    ],
    "source_status": [
      {"source_id": "S1", "status": "published", "checked_on": "2026-12-11"},
      {"source_id": "S2", "status": "preprint", "checked_on": "2026-12-11"},
      {"source_id": "S3", "status": "preprint", "checked_on": "2026-12-11"},
      {"source_id": "S4", "status": "preprint", "checked_on": "2026-12-11"},
      {"source_id": "S5", "status": "preprint", "checked_on": "2026-12-11"},
      {"source_id": "S6", "status": "published", "checked_on": "2026-12-11"},
      {"source_id": "S7", "status": "preprint", "checked_on": "2026-12-11"}
    ]
  },
  "handback": {
    "decision": "Which experiment to run next and what baseline it needs.",
    "can_support": "Our period-recovery experiment is a standard task and must include a Lomb-Scargle baseline to be credible; our patchiness finding agrees with the published degeneracy result.",
    "cannot_support": "Any claim that an event graph beats classical periodograms without running that baseline, or that surface maps are uniquely recoverable."
  }
}
```
