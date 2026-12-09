# Scholarly evidence: sparse event graphs for light curves, VG+GNN, and attribution necessity

**Question.** What does the literature say about (Q1) event/turning-point representations for light curves, (Q2) visibility-graph and graph-network methods for time series, (Q3) faithful attribution (Shapley vs necessity)? **Scope:** field review. **Decision:** where the quantification project goes next. **Non-goals:** final engineering sign-off, claims about our codebase. **Boundary:** indexes reachable on 2026-12-09 (OpenAlex, arXiv, Crossref); Semantic Scholar was rate-limited; Simbad/Vizier were unreachable from this environment.

| ID | Source | Question | Depth | Locator | Relation |
| --- | --- | --- | --- | --- | --- |
| S1 | Analysis of pulsating variable stars using the visibility graph algorithm (PLoS ONE 2021) | Q1/Q2 | abstract | OpenAlex abstract | contextual |
| S2 | Machine-learned classification of variable stars with sparse and noisy time-series data (ApJ 2011) | Q1 | abstract | OpenAlex abstract | contextual |
| S3 | Featureless classification of light curves (MNRAS 2015) | Q1 | abstract | OpenAlex abstract | contextual |
| S4 | From time series to complex networks: the visibility graph (PNAS 2008) | Q2 | abstract | OpenAlex abstract | supports |
| S5 | Graph-based light-curve features for robust transient classification (OJAp 2026; arXiv:2510.17721) | Q1/Q2 | full | §1–§6, Table 2 | challenges |
| S6 | Accurate and auditable ECG classification via visibility graph neural networks (arXiv:2610.41795) | Q1/Q2 | abstract | arXiv abstract | supports |
| S7 | AvgNet: adaptive visibility graph neural network (IEEE TNSE 2022) | Q2 | abstract | OpenAlex abstract | supports |
| S8 | Visibility graph for time series prediction and image classification: a review (Nonlinear Dyn. 2022) | Q2 | abstract | OpenAlex abstract | contextual |
| S9 | Illusion of explainability: spectral band attribution sanity check (arXiv:2611.19889) | Q3 | full | §1–§4, Tables 3–5 | supports |
| S10 | Impossibility theorems for feature attribution (PNAS 2024) | Q3 | abstract | OpenAlex abstract | supports |
| S11 | Local explanations via necessity and sufficiency (Minds & Machines 2022) | Q3 | abstract | OpenAlex abstract | supports |
| S12 | Faith-Shap: the faithful Shapley interaction index (arXiv:2203.00870) | Q3 | abstract | arXiv abstract | contextual |

## Consensus

- Visibility-graph representations work as a bridge from time series to standard classifiers, including on light curves (S4, S5, S7; conditions: graph descriptors or learned graph features, tree or GNN learners).
- Attribution alone does not establish that a feature is needed: independent necessity checks (retraining, necessity/sufficiency analysis) are required (S9, S10, S11; conditions: correlated or redundant inputs).

## Disagreements

- **Do VG descriptors or VG+GNN win?** S5 reports competitive transient classification with HVG/DHVG/W-HVG descriptors and LightGBM, explicitly "without bespoke deep architectures"; S7 argues that learned graph representations mine more from the same mapping. Resolution: a matched-data, matched-budget benchmark of descriptors vs GNN on identical graphs.
- **Do simple VG metrics carry class information?** S1 finds average degree, clustering and transitivity distinguish *some* star types only; S7 treats fixed descriptors as insufficient. Resolution: per-class analysis at fixed descriptor sets.

## Trajectories

- **VG representations:** S4 (2008, graph mapping) → S1/S8 (2021–2022, hand descriptors on variable stars and reviews) → S7 (2022, VG+GNN) → S5/S6 (2025–2026, quality-controlled light-curve benchmarks and auditable VG-GNNs).
- **Explanation validation:** SHAP-style attribution → S10 (2024, impossibility theorems) → S11 (necessity/sufficiency formalization) → S9 (2026, retraining-based band audits under redundancy).

## Source status

All twelve sources were checked on 2026-12-09: S1–S4, S7, S8, S10, S11 are published with DOIs; S5 is published in OJAp (DOI 10.33232/001c.159506) with arXiv v2; S6, S9, S12 are preprints. No retractions or expressions of concern were found in the metadata checked.

## What the literature does not settle

- Whether turning-point-only graphs retain the information of all-point graphs at matched node budgets on dense light curves (no source found; our gate is the only evidence).
- When attribution rankings track retraining necessity (S9 shows they can fail; no predictive criterion is established).
- Whether VG+GNNs beat VG descriptors at matched data and parameter budgets (S5 vs S7 unresolved).

## Handback

- **Supports:** the specific gap (turning-point-only sparse VG for light curves with matched-budget analysis) is open in the indexes searched; retraining-based audits are the validated way to test attribution claims (S9 recommends two aggregations and two training runs); GNNs on VG are established but data-hungry (S7), consistent with our GNN losing at 900 objects.
- **Cannot support:** any "no one has done X" beyond the search boundary; any body claim about sources read only at abstract depth; exact quantitative comparisons across datasets with different class priors (S5's own caveat).

## Search coverage

Field review, not systematic: 9 OpenAlex keyword searches, 2 arXiv searches, 1 blocked Semantic Scholar probe, and 4 known-ID arXiv lookups, all recorded in the packet below.

```json
{
  "schema": "scholarly-evidence.v1",
  "question": "What does the literature say about sparse turning-point visibility graphs for light curves, VG+GNN methods, and attribution vs necessity?",
  "scope": "field",
  "searches": [
    {"id": "Q1-a", "question": "Q1", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "turning point visibility graph light curve", "searched_on": "2026-12-09", "status": "completed", "returned": 11002, "screened": 5, "included_source_ids": []},
    {"id": "Q1-b", "question": "Q1", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "event based representation light curve classification", "searched_on": "2026-12-09", "status": "completed", "returned": 215991, "screened": 5, "included_source_ids": ["S2", "S3"]},
    {"id": "Q1-c", "question": "Q1", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "sparse representation time series classification turning points", "searched_on": "2026-12-09", "status": "completed", "returned": 29000, "screened": 5, "included_source_ids": []},
    {"id": "Q2-a", "question": "Q2", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "visibility graph time series classification", "searched_on": "2026-12-09", "status": "completed", "returned": 70773, "screened": 5, "included_source_ids": ["S8"]},
    {"id": "Q2-b", "question": "Q2", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "graph neural network visibility graph", "searched_on": "2026-12-09", "status": "completed", "returned": 84841, "screened": 5, "included_source_ids": ["S7"]},
    {"id": "Q2-c", "question": "Q2", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "horizontal visibility graph light curve", "searched_on": "2026-12-09", "status": "completed", "returned": 26530, "screened": 5, "included_source_ids": ["S1", "S4", "S5"]},
    {"id": "Q3-a", "question": "Q3", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "Shapley value feature importance faithfulness", "searched_on": "2026-12-09", "status": "completed", "returned": 5153, "screened": 5, "included_source_ids": ["S12"]},
    {"id": "Q3-b", "question": "Q3", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "necessity sufficiency explanations machine learning", "searched_on": "2026-12-09", "status": "completed", "returned": 16144, "screened": 5, "included_source_ids": ["S11"]},
    {"id": "Q3-c", "question": "Q3", "index": "openalex", "endpoint": "https://api.openalex.org/works", "query": "feature ablation importance versus attribution", "searched_on": "2026-12-09", "status": "completed", "returned": 289083, "screened": 5, "included_source_ids": ["S10"]},
    {"id": "Q1-arXiv", "question": "Q1", "index": "arxiv", "endpoint": "https://export.arxiv.org/api/query", "query": "all:\"turning points\" AND all:\"light curve\"", "searched_on": "2026-12-09", "status": "completed", "returned": 5, "screened": 5, "included_source_ids": []},
    {"id": "Q2-arXiv", "question": "Q2", "index": "arxiv", "endpoint": "https://export.arxiv.org/api/query", "query": "all:\"visibility graph\"", "searched_on": "2026-12-09", "status": "completed", "returned": 5, "screened": 5, "included_source_ids": []},
    {"id": "Q2-s2", "question": "Q2", "index": "semantic-scholar", "endpoint": "https://api.semanticscholar.org/graph/v1/paper/search", "query": "visibility graph", "searched_on": "2026-12-09", "status": "blocked", "returned": 0, "screened": 0, "included_source_ids": [], "notes": "HTTP 429 rate limit; no results retrieved"},
    {"id": "Q1-Q3-ids", "question": "Q1/Q2/Q3", "index": "arxiv", "endpoint": "https://export.arxiv.org/api/query", "query": "id_list=2610.41795,2611.19889,2510.17721,2502.12209", "searched_on": "2026-12-09", "status": "completed", "returned": 4, "screened": 4, "included_source_ids": ["S5", "S6", "S9", "S12"]}
  ],
  "sources": [
    {"id": "S1", "doi": "10.1371/journal.pone.0259735", "title": "Analysis of pulsating variable stars using the visibility graph algorithm", "year": 2021, "venue": "PLoS ONE", "publication_status": "published", "read_depth": "abstract", "locator": "OpenAlex abstract", "access": "read", "relation": "contextual", "questions": ["Q1", "Q2"]},
    {"id": "S2", "doi": "10.1088/0004-637x/733/1/10", "title": "On machine-learned classification of variable stars with sparse and noisy time-series data", "year": 2011, "venue": "ApJ", "publication_status": "published", "read_depth": "abstract", "locator": "OpenAlex abstract", "access": "read", "relation": "contextual", "questions": ["Q1"]},
    {"id": "S3", "doi": "10.1093/mnras/stv1181", "title": "Featureless classification of light curves", "year": 2015, "venue": "MNRAS", "publication_status": "published", "read_depth": "abstract", "locator": "OpenAlex abstract", "access": "read", "relation": "contextual", "questions": ["Q1"]},
    {"id": "S4", "doi": "10.1073/pnas.0709247105", "title": "From time series to complex networks: the visibility graph", "year": 2008, "venue": "PNAS", "publication_status": "published", "read_depth": "abstract", "locator": "OpenAlex abstract", "access": "read", "relation": "supports", "questions": ["Q2"]},
    {"id": "S5", "doi": "10.33232/001c.159506", "arxiv": "2510.17721", "title": "Graph-based light-curve features for robust transient classification", "year": 2026, "venue": "OJAp", "publication_status": "published", "read_depth": "full", "locator": "§1–§6, Table 2", "access": "read", "relation": "challenges", "questions": ["Q1", "Q2"]},
    {"id": "S6", "arxiv": "2610.41795", "title": "Accurate and auditable ECG classification via visibility graph neural networks", "year": 2026, "venue": "arXiv", "publication_status": "preprint", "read_depth": "abstract", "locator": "arXiv abstract", "access": "read", "relation": "supports", "questions": ["Q1", "Q2"]},
    {"id": "S7", "doi": "10.1109/tnse.2022.3146836", "title": "AvgNet: adaptive visibility graph neural network and its application in modulation classification", "year": 2022, "venue": "IEEE TNSE", "publication_status": "published", "read_depth": "abstract", "locator": "OpenAlex abstract", "access": "read", "relation": "supports", "questions": ["Q2"]},
    {"id": "S8", "doi": "10.1007/s11071-022-08002-4", "title": "Visibility graph for time series prediction and image classification: a review", "year": 2022, "venue": "Nonlinear Dynamics", "publication_status": "published", "read_depth": "abstract", "locator": "OpenAlex abstract", "access": "read", "relation": "contextual", "questions": ["Q2"]},
    {"id": "S9", "arxiv": "2611.19889", "title": "Illusion of explainability: a sanity check for spectral band attribution in satellite time-series crop classification", "year": 2026, "venue": "arXiv", "publication_status": "preprint", "read_depth": "full", "locator": "§1–§4, Tables 3–5", "access": "read", "relation": "supports", "questions": ["Q3"]},
    {"id": "S10", "doi": "10.1073/pnas.2304406120", "title": "Impossibility theorems for feature attribution", "year": 2024, "venue": "PNAS", "publication_status": "published", "read_depth": "abstract", "locator": "OpenAlex abstract", "access": "read", "relation": "supports", "questions": ["Q3"]},
    {"id": "S11", "doi": "10.1007/s11023-022-09598-7", "title": "Local explanations via necessity and sufficiency: unifying theory and practice", "year": 2022, "venue": "Minds and Machines", "publication_status": "published", "read_depth": "abstract", "locator": "OpenAlex abstract", "access": "read", "relation": "supports", "questions": ["Q3"]},
    {"id": "S12", "arxiv": "2203.00870", "title": "Faith-Shap: the faithful Shapley interaction index", "year": 2022, "venue": "arXiv", "publication_status": "preprint", "read_depth": "abstract", "locator": "arXiv abstract", "access": "read", "relation": "contextual", "questions": ["Q3"]}
  ],
  "claims": [
    {"id": "C1", "kind": "result", "text": "Visibility-graph representations of light curves support competitive multiclass classification with standard tree learners.", "status": "verified", "support": [{"source_id": "S5", "relation": "supports", "locator": "§4, Table 2 (62.43% macro F1)", "status": "verified"}, {"source_id": "S4", "relation": "contextual", "locator": "abstract", "status": "partial"}]},
    {"id": "C2", "kind": "result", "text": "Prior light-curve VG work extracts all-point HVG/DHVG/W-HVG network descriptors and reports macro F1 0.622 ± 0.010 on a quality-controlled MANTRA subset (N=1705).", "status": "verified", "support": [{"source_id": "S5", "relation": "supports", "locator": "Abstract; §4 Table 2", "status": "verified"}]},
    {"id": "C3", "kind": "result", "text": "Turning-point-only visibility graphs combined with GNNs have been applied to ECG classification (LYNX-ECG), reaching macro F1 0.889 with ~14% of the storage of all-sample graphs.", "status": "partial", "support": [{"source_id": "S6", "relation": "supports", "locator": "arXiv abstract", "status": "partial"}]},
    {"id": "C4", "kind": "absence", "text": "No light-curve visibility-graph study in the searched indexes compares node-selection strategies at matched node budgets.", "status": "partial", "search_ids": ["Q1-a", "Q1-b", "Q1-c", "Q2-a", "Q2-b", "Q2-c", "Q1-arXiv", "Q2-arXiv"], "support": [{"source_id": "S5", "relation": "contextual", "locator": "§3–§5: no budget analysis", "status": "verified"}], "boundary": "OpenAlex and arXiv keyword searches Q1/Q2 on 2026-12-09; Semantic Scholar blocked; not a proof of absence"},
    {"id": "C5", "kind": "result", "text": "Attribution rankings can agree with domain knowledge and pass frozen-model faithfulness checks yet fail to identify bands that improve retrained performance, especially under spectral redundancy.", "status": "verified", "support": [{"source_id": "S9", "relation": "supports", "locator": "§3 retraining and identifiability, Table 5", "status": "verified"}]},
    {"id": "C6", "kind": "result", "text": "Any complete and linear feature attribution method (including Integrated Gradients and SHAP) can provably fail to beat random guessing for inferring model behaviour.", "status": "partial", "support": [{"source_id": "S10", "relation": "supports", "locator": "abstract", "status": "partial"}]},
    {"id": "C7", "kind": "result", "text": "Necessity and sufficiency have been formalized as unifying foundations for local explanations.", "status": "partial", "support": [{"source_id": "S11", "relation": "supports", "locator": "abstract", "status": "partial"}]},
    {"id": "C8", "kind": "result", "text": "Feature-based classification of sparse variable-star light curves with tree ensembles predates graph representations.", "status": "partial", "support": [{"source_id": "S2", "relation": "supports", "locator": "abstract", "status": "partial"}]}
  ],
  "synthesis": {
    "consensus": [
      {"claim": "Visibility-graph representations are a working bridge from time series (including light curves) to standard classifiers.", "source_ids": ["S4", "S5", "S7"], "conditions": "graph descriptors or learned graph features applied to single-band or multi-view series"},
      {"claim": "Attribution alone does not establish feature necessity; independent checks are required.", "source_ids": ["S9", "S10", "S11"], "conditions": "models with correlated or redundant inputs"}
    ],
    "disagreements": [
      {"claim": "Whether VG descriptors or VG+GNNs make better use of the same graph mapping.", "sides": [{"position": "VG descriptors plus tree learners are competitive without deep architectures.", "source_ids": ["S5"]}, {"position": "Learned graph representations mine more from the VG mapping.", "source_ids": ["S7"]}], "resolution": "matched-data, matched-budget benchmark of descriptors vs GNN on identical graphs"},
      {"claim": "Whether simple VG metrics carry enough class information.", "sides": [{"position": "Simple VG metrics distinguish some star types.", "source_ids": ["S1"]}, {"position": "Fixed descriptors are insufficient; adaptivity is the point.", "source_ids": ["S7"]}], "resolution": "per-class analysis at fixed descriptor sets"}
    ],
    "trajectories": [
      {"name": "VG representations", "source_ids": ["S4", "S1", "S8", "S7", "S5", "S6"], "change": "from hand graph descriptors (2008-2022) to VG+GNN (2022-2026) and quality-controlled light-curve benchmarks"},
      {"name": "Explanation validation", "source_ids": ["S10", "S11", "S9"], "change": "from accepting plausible attributions to impossibility results and retraining-based necessity audits"}
    ],
    "open_questions": [
      "Do turning-point-only graphs retain all-point information at matched node budgets on dense light curves?",
      "When do attribution rankings track retraining necessity?",
      "Do VG+GNNs beat VG descriptors at matched data and parameters?"
    ],
    "source_status": [
      {"source_id": "S1", "status": "published", "checked_on": "2026-12-09"}, {"source_id": "S2", "status": "published", "checked_on": "2026-12-09"},
      {"source_id": "S3", "status": "published", "checked_on": "2026-12-09"}, {"source_id": "S4", "status": "published", "checked_on": "2026-12-09"},
      {"source_id": "S5", "status": "published", "checked_on": "2026-12-09"}, {"source_id": "S6", "status": "preprint", "checked_on": "2026-12-09"},
      {"source_id": "S7", "status": "published", "checked_on": "2026-12-09"}, {"source_id": "S8", "status": "published", "checked_on": "2026-12-09"},
      {"source_id": "S9", "status": "preprint", "checked_on": "2026-12-09"}, {"source_id": "S10", "status": "published", "checked_on": "2026-12-09"},
      {"source_id": "S11", "status": "published", "checked_on": "2026-12-09"}, {"source_id": "S12", "status": "preprint", "checked_on": "2026-12-09"}
    ]
  },
  "handback": {
    "decision": "Where the quantification project goes next.",
    "can_support": "The turning-point sparse VG gap for light curves is open in the searched indexes; retraining-based audits are the validated way to test attribution claims (S9), consistent with our Shapley-vs-necessity result; GNNs on VG are established but data-hungry (S7), consistent with our GNN losing at 900 objects.",
    "cannot_support": "Any absence claim beyond the search boundary; body claims about sources read only at abstract depth; cross-dataset quantitative comparisons with differing class priors (S5's own caveat)."
  }
}
```
