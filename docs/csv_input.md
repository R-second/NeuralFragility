# CSV input reference

[Documentation index](README.md) · [Result files](results.md)

The generic loader is [`load_csv_timeseries()`](python_api.md#load_csv_timeseries). It validates a UTF-8 CSV and converts the user-facing samples-by-channels table into the package's internal channels-by-time array.

## Orientation

Input CSVs use:

```text
rows    = time samples
columns = channels
```

For example:

```csv
ch1,ch2,ch3
0.1,0.2,0.3
0.2,0.1,0.4
0.3,0.0,0.5
```

This becomes an internal array with shape `(3 channels, 3 samples)`. The loader performs the transpose; users should not transpose the CSV.

The input path must be a readable file with a `.csv` extension. Extension matching is case-insensitive.

The loader computes a streaming SHA-256 digest of the source file when it loads the CSV. This captured digest follows the in-memory analysis into `metadata.json`, so saving later does not hash a potentially changed file from disk.

## Header contract

A header row is required. After parsing the header:

- surrounding whitespace is removed from every name;
- every name must be non-empty;
- names must be unique after trimming;
- at least one non-time channel must remain.

Duplicate comparison retains case: `ch1` and `CH1` are distinct channel names. Reserved time-column recognition is case-insensitive.

A first row containing only numeric values is rejected as a likely headerless CSV. Automatic header detection beyond this check is not attempted.

## Numeric data

Every data row must have exactly the same number of fields as the header. The loader rejects:

- missing cells;
- extra or short rows;
- non-numeric text;
- `NaN`;
- positive or negative infinity;
- malformed CSV quoting;
- fewer than two sample rows.

Rows and channels are never silently dropped, filled, interpolated, or standardized. When possible, validation errors identify the CSV row and column.

## Reserved time columns

Only these names are reserved:

| Name | Unit in the CSV | Internal sample-time unit |
|---|---|---|
| `time` | seconds | seconds |
| `time_ms` | milliseconds | seconds |

Recognition occurs after trimming and is case-insensitive, so ` Time ` and `TIME_MS` are accepted. The time column is removed from the channel array.

The CSV may contain at most one reserved time column. Names such as `timestamp`, `t`, `seconds`, and `sample` are not recognized as time; they remain ordinary numeric channel columns.

Example with seconds:

```csv
time,F1,F2
10.000,0.12,-0.04
10.001,0.11,-0.02
10.002,0.09,0.01
```

The original time origin is preserved. Here, analysis window centers are reported relative to the time origin near 10 seconds rather than reset to zero.

## Sampling-frequency rules

The sampling frequency is chosen as follows:

1. **A time column exists:** infer the frequency from the median time interval.
2. **A time column and `fs`/`--fs` exist:** infer the frequency and require the explicit value to agree.
3. **No time column and an explicit frequency exists:** use the explicit value and construct sample times from zero.
4. **Neither exists:** use 1000 Hz. The CLI prints a warning; the Python loader records the source as `"default"` but does not print.

For `time`:

```text
fs = 1 / median(diff(time))
```

For `time_ms`:

```text
fs = 1000 / median(diff(time_ms))
```

An explicit sampling frequency must be positive and finite.

### Agreement and regularity tolerances

- Every time difference must be strictly positive.
- Each time difference must be within 1% of the median interval, with an absolute floor of `1e-12` seconds.
- An explicit frequency and an inferred frequency are compared with relative tolerance `1e-3` and absolute tolerance `1e-9` Hz.

These tolerances allow ordinary decimal CSV rounding but reject materially irregular sampling. The workflow does not resample irregular data.

## Encoding

Files are decoded as UTF-8 using Python's `utf-8-sig` codec. Standard UTF-8 and UTF-8 with a byte-order mark are supported. Other encodings are rejected with an instruction to save as UTF-8.

## No preprocessing

The generic CSV path performs validation, orientation conversion, windowing, transition estimation, stability-radius calculation, and normalization. It does not filter, reference, resample, repair, or reject artifacts. Prepare the values according to the requirements of your study before analysis.

## Troubleshooting

| Error | Meaning / action |
|---|---|
| “A header row is required” | Add non-numeric channel names as the first row. |
| “column names must be unique” | Rename duplicated headers; surrounding spaces do not make names distinct. |
| “multiple reserved time columns” | Keep either `time` or `time_ms`, not both. |
| “Missing value” or row-length mismatch | Supply one value for every header column in every sample row. |
| “Non-numeric value” | Convert the identified cell to a numeric value before analysis. |
| “NaN is not allowed” / “Infinity is not allowed” | Resolve missing or non-finite values scientifically; the loader will not replace them. |
| “Time values must be strictly increasing” | Sort or repair the time sequence outside this workflow. |
| “Irregular time sampling” | Resample outside this workflow or provide regularly sampled input. |
| “sampling frequency conflicts” | Correct `--fs` or omit it and use the time-derived frequency. |
| “at least two time-sample rows” | Supply at least two samples. A complete analysis also needs enough samples for the selected window. |

For CLI validation errors, the command exits with status 2 and prints a concise message without a traceback.
