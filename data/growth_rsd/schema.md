# f sigma8 Benchmark Catalogue Schema

`fsigma8_benchmark_catalogue.csv` is the reviewer-facing data product for the
compressed-growth benchmark. The four modelling columns remain `z`, `fsigma8`,
`sigma`, and `survey_name`; the remaining columns document provenance,
covariance coverage, and diagnostic-use limitations.

- `point_id`: stable row identifier matching the provenance table.
- `z`, `fsigma8`, `sigma`, `survey_name`: modelling inputs.
- `z_bin`, `probe_family`: coarse physical grouping used for diagnostics.
- `survey_point_count`: number of points with the same survey label.
- `omega_m_ref`, `compilation_source`, `source_reference_tag`,
  `measurement_reference`, `provenance_note`: source-traceability metadata.
- `covariance_status`: whether an active published block, a single consensus
  point, or diagonal-only treatment is used.
- `covariance_block_id`, `covariance_group`: machine-readable covariance
  grouping.
- `duplicate_risk_group`, `duplicate_risk_level`: conservative overlap and
  double-counting risk labels.
- `included_in_primary_vector`: whether the row is included in the headline
  benchmark vector.
- `survey_scatter_aggregate_eligible`: false for one-point surveys, which are
  plotted but excluded from survey-scatter aggregate tests.
- `inclusion_role`, `inclusion_rationale`: why the row appears in the benchmark.
- `validation_flags`: semicolon-separated diagnostic flags emitted by the
  catalogue builder.
