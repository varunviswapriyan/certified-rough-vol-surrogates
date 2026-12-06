# Certified Arbitrage-Free Neural Surrogates Make Rough Volatility Calibration Fast and Reliable

Code and processed data for the paper of the same title by Varun Viswapriyan.

The pipeline trains neural surrogates of the Heston, Bates and rough Bergomi pricers with an output layer that rules out static arbitrage on the pricing grid, calibrates split-conformal certificates on the largest surrogate error, and uses the certificates for gated pricing, point calibration and Bayesian calibration. It is then applied to S&P 500 index option surfaces.

## Files

| File | Purpose |
|---|---|
| `certified_rv.py` | Full pipeline. Generates the data, trains the networks, runs experiments E0 to E8 and writes every table and figure. |
| `fetch_spx.py` | Builds implied-volatility surfaces on the model grid from raw SPX option quotes. |
| `paper_extras.py` | Two extra tables computed from the saved outputs (static arbitrage inside the liquid mask, and the real-data comparison on the common quote set) and the figures in the layout used in the paper. |
| `data/spx_surfaces/` | The 128 processed daily surfaces used in the paper (127 days from July to December 2022 and 4 December 2026). Columns: `T`, `k`, `iv`, `half_spread`. |

## Requirements

Python 3.10 or later and the packages in `requirements.txt`. No deep-learning framework is needed. The networks and their gradients are written in NumPy.

```
pip install -r requirements.txt
```

`yfinance` is only needed to download a live chain with `fetch_spx.py --source yahoo`.

## Reproducing the paper

Installation check (about one minute, the numbers are not meaningful):

```
python certified_rv.py --preset smoke
```

Full synthetic study and real-data study:

```
python certified_rv.py --preset paper --workers 14 --out csc_out_paper \
    --market-csv "data/spx_surfaces/spx_*.csv"
```

This took about five hours on one machine with 14 worker processes. Data and trained networks are cached in the output folder, so an interrupted run resumes where it stopped, and `--only E5` (for example) reruns a single experiment.

Paper-only tables and figures:

```
python paper_extras.py --out csc_out_paper --market-dir data/spx_surfaces
```

Outputs:

* `csc_out_paper/tables/` holds every table as `.csv` and `.tex`
* `csc_out_paper/figures/` and `csc_out_paper/paper_figures/` hold the figures
* `csc_out_paper/results.json` and `csc_out_paper/log.txt` hold every number reported in the paper

Results can differ in the last digit across machines and library versions because of parallel random-number streams and floating-point order.

## Market data

The 2022 surfaces were built from the free SPX and SPXW end-of-day sample distributed by historicaldata.net (also available at optiondata.org). The raw sample is not included here. To rebuild the surfaces from it:

```
python fetch_spx.py --source historicaldata --dir path/to/sample --outdir data/spx_surfaces
```

The 4 December 2026 surface was built from the delayed Yahoo Finance chain on that day with `python fetch_spx.py --source yahoo`.

## Citation

If you use this code, please cite the paper. Citation details will be added on publication.

## License

MIT. See `LICENSE`.
