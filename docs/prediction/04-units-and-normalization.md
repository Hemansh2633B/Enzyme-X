# Units & normalization — originals preserved, conversions recorded

Phase 1 stores reported values/units verbatim (`normalized_*` NULL).
Phase 3 adds a normalized value **alongside** the original, with the
conversion method recorded on every dataset observation
(`conversion_method`). Nothing upstream is overwritten.

## Rules (`enzyme_x.prediction.data.units`)

- Conversions exist only **within a physical dimension**
  (percent, molar concentration, time, temperature, mass concentration).
- Unknown units → excluded (`unknown_unit:<unit>`), never inferred.
- Dimension mismatch → excluded (`dimension_mismatch`). Example: TPA in
  mg/L is **rejected** for `tpa_release` — converting mass concentration
  to molar needs a molar-mass convention this platform will not invent.
- Percent-as-fraction requires `0 ≤ value ≤ 1` (`fraction_out_of_range`).
- Canonical units: `percent`, `mM`, `hours`, `°C`, `mg/mL`.

## Supported conversions (canonical in brackets)

| Dimension | Inputs → canonical | Examples |
|---|---|---|
| percent | `%`, `percent`, `pct` [identity]; `fraction`, `ratio`, `proportion` [×100] | 0.25 fraction → 25 percent |
| molar_concentration | `M`, `mol/L` [×1000]; `mM`, `mmol/L` [identity]; `uM`/`µM`, `umol/L` [×0.001]; `nM`, `nmol/L` [×1e-6] | 140 µM → 0.14 mM |
| time | `h/hr/hour(s)` [identity]; `min/minute(s)` [/60]; `s/sec/second(s)` [/3600]; `d/day(s)` [×24]; `week(s)` [×168] | 1 week → 168 hours |
| temperature | `°C/celsius` [identity]; `K/kelvin` [−273.15] | 300 K → 26.85 °C |
| mass_concentration | `mg/mL` [identity]; `mg/L` [×0.001]; `g/L` [×1]; `ug/mL` [×0.001]; `ng/mL` [×1e-6] | used for enzyme loading |

Non-numeric and censored values (`"<0.1"`, `"~5%"`) are excluded as
`non_numeric_or_missing_value` — a censored bound is not a measurement
and is never silently parsed as one.

## Conditions are normalized the same way

Duration (→ hours), temperature (→ °C) and enzyme/substrate loading
(→ canonical unit of their dimension) go through the same converter
(`data.conditions`). Raw values/units are kept next to normalized ones in
the extracted condition features, so any row can be traced back to the
publication's exact report.
