# Economic forecasting with NNGRU

Goal: find out whether the NNGRU guitar-amp model, adapted to forecasting, can
beat simple baselines on US inflation 12 months ahead.

## Step 1: the dataset

```bash
python econ_forecast/fred_md.py                      # writes Data/fred_md/
python -m pytest econ_forecast/test_fred_md.py
```

Needs `pandas` and `numpy` (and `pytest` for the tests). The script downloads
the November 2026 file of
[FRED-MD](https://www.stlouisfed.org/research/economists/mccracken/fred-databases)
and checks its hash, so results do not shift when the data is revised.
`Data/` is ignored by git: FRED's
[terms](https://fred.stlouisfed.org/legal/terms/) allow personal,
non-commercial use and restrict storing or redistributing the content.

| | |
|---|---|
| Rows | 800 months, March 1960 to October 2026 |
| Inputs | 123: 121 FRED-MD series with the authors' transformations, plus 1-month and 12-month inflation |
| Target | CPI inflation over the next 12 months, in log percent (786 rows have one) |

```python
import fred_md as f
features, target = f.build(*f.load_raw(f.download()))
(x_tr, y_tr), (x_va, y_va) = f.split(features, target, **f.SPLITS["validation"])
```

| Split | Training rows | Evaluation rows |
|---|---|---|
| `validation` (tuning) | 466, targets complete by Dec 1999 | 108, Jan 2000 to Dec 2008 |
| `test` (final numbers only) | 586, targets complete by Dec 2009 | 188, Jan 2010 to Sep 2025 |

### Choices to know about

- **October 2025 CPI is missing in the source.** The two targets that need it
  (October 2024 and October 2025) are left out. Input gaps carry the last known
  value forward.
- **Five series are dropped:** ACOGNO, ANDENOx, TWEXAFEGSMTHx and VIXCLSx start
  too late, and UMCSENTx is quarterly until 1978.
- **Neighbouring targets overlap by 11 months**, so there are far fewer
  independent observations than rows. Significance tests must allow for that.
- **This is not a true real-time test.** The file holds revised figures, and a
  month's data is treated as known in that month although most of it is
  published weeks later. Both flatter every model, baselines included. The
  historical FRED-MD vintages would fix this if the result looks promising.
