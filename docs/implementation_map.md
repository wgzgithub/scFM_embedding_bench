# Implementation map

The public package reuses tested scientific and rendering logic from the
original research repository while removing project-specific execution paths.

| Public module | Reused responsibility | Generalization |
|---|---|---|
| `audit/input_schema.py` | donor-aware prediction contract | accepts any method and scenario identifiers |
| `audit/pipeline.py` | \(L_0\), \(L^*\), \(Q\), \(M\), bootstrap and gate | groups only by observed `scenario_id × method_id` |
| `audit/endpoints_v2.py` | global and type-specific Platt, matched acceptance | donor-level bootstrap |
| `audit/recovery_v2.py` | gain over raw confidence | separate recovery for each eligible mapping |
| `audit/recovery.py` | legacy spline/Platt finite-donor recovery | runs only eligible observed pairs |
| `study/assembly.py` | canonical method-set assembly | explicit ordered YAML registry; no `glob`, `latest` or fixed model list |
| `study/metrics.py` | submission source-table aggregation | dynamic pair, method and scenario summaries |
| `study/reporting.py` | publication renderer layout and export discipline | dynamic rows, columns, denominators and figure height |

The figure layer adopts the established project conventions:

- dedicated panel headers outside plotting axes;
- Arial bold typography;
- PDF and RGB 600-dpi PNG exports;
- one standalone export per panel;
- source-data tables and a figure manifest beside each render.

It deliberately does not copy the manuscript’s fixed scenario names, method
names, method count, rankings or canonical result paths.

Historical AIDA, GeneCompass, prospective-production and governance modules
are preserved under `archive/internal_project_history/`. They are excluded
from public distributions and are not imported by supported workflows.
