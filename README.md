# Buying the dip: bargain or trap?

When a large US stock falls 5% in a week, is it an **overreaction** that will reverse, or **new information** the market has already priced in correctly? We test this on **1,855 dips** of 30 large US stocks (2014–2023) and ask whether a model, with GPT reading the news, can pick the better dips on the day of the drop.

> Final project for *Finance with Big Data* at Bocconi University, with [Henricus Bracht](https://github.com/henricvsb), [Leonard Fischbach](https://github.com/LeoFischbach) and Jan Szkulepa.

<p align="center">
  <img src="figures/event_study.png" width="850" alt="Cumulative return after a dip, split into the market part and the abnormal part">
</p>

## TL;DR

- **Buying every dip pays, but mostly through the market.** A stock gains about +3.3% in the 30 days after a dip, but only **+0.7%** of that is beyond what its beta and the market explain (CAPM event study).
- **High beta, more dips.** A tech stock dips about 7 times a year, a staples stock 3 times (rank correlation of beta and dips: 0.83). Energy dips most, because oil stocks also follow the oil price.
- **A model can pick somewhat better dips.** The logistic regression bought 34 of 747 test dips and earned **+5.3%** after 10 days, against +0.9% for all dips. It beat 99.9% of random portfolios from the same months.
- **But not reliably.** After the Holm correction the result is significant only at 10% (p = 0.09). 19 of the 34 picks are oil stocks during the 2022 energy boom; without them, and on 98 stocks, the edge is gone.
- **GPT reads the news well, but it does not help.** The test AUC is 0.512 with GPT and 0.506 without any news. The news that decides a dip usually arrives the same day or after the buy.

## Pipeline

```
Yahoo Finance prices (98 stocks,        FNSPID headlines (194k)       FRED · SEC filings
SPY, sector ETFs, 2014–2025)                    │                            │
          │                                     ▼                            │
          │                       GPT rates every headline:                  │
          │                       about the firm? better/worse?              │
          │                       new information? news type?                │
          │                       ([FIRM] instead of the name, no date)      │
          ▼                                     │                            │
 Dip rule: price ≥ 5% below the close           │                            │
 5 trading days ago → buy at that moment        │                            │
          │   1,855 dips (original 30 stocks)   │                            │
          ▼                                     ▼                            ▼
 Exploration: beta (CAPM as in PC Lab 2),   Inputs known at the buy: prices, averages,
 dips by sector, CAPM event study           rates, GPT news of t−7…t−1, annual report
                                                         │
                                                         ▼
                        Logistic regression (main) · neural network (proposal)
                        Train 2014–18 · validation 2019–20 · test 2021–23 (once)
                                                         │
                                                         ▼
          Picks vs. all dips · month-block bootstrap · Holm correction · random portfolios
```

### Methodology highlights

| Step | What we did and why |
|---|---|
| **The dip rule** | A dip is a price at least 5% below the close five trading days earlier. We buy at that moment with a limit order (or at the open after a gap-down) and sell at the open 5, 10 or 30 days later, paying 0.1% per side. The same rule applies to every stock. |
| **No look-ahead** | Every input is known when we buy: prices up to the day before, the Fed rate with a publication lag, the last annual report filed before the dip, and only headlines dated before the buy day (the archive has dates, not times). |
| **GPT as news reader** | gpt-4o-mini rated 40,820 headlines (relevance, direction from −2 to +2, new information). gpt-4.1 assigned a news type. The company name was replaced by `[FIRM]` and no date was sent, so the model judges the words, not what it remembers about the stock. VADER is the benchmark. |
| **Beta vs. alpha** | An event-specific CAPM on days −300 to −51 before each dip separates the market's part of the rebound from the abnormal part. |
| **Honest testing** | The test years are used once. Dips cluster in bad months, so p-values come from a bootstrap of whole months, Holm-corrected for the three holding periods. Every rule must beat 20,000 random portfolios with the same number of dips from the same months. |

## Results

Main model: logistic regression on prices, rates and GPT news, buying if the probability of profit is at least 70%. Test period 2021–2023, 747 dips.

| Holding period | Picks (34) | All dips | Difference | p | Holm p |
|---|---|---|---|---|---|
| 5 days | +3.9% | +0.4% | +3.4 pp | 0.03 | 0.09 |
| 10 days | +5.3% | +0.9% | +4.4 pp | 0.03 | 0.09 |
| 30 days | +9.3% | +3.4% | +5.9 pp | 0.19 | 0.19 |

| Comparison | Test AUC | 10-day picks |
|---|---|---|
| Prices + rates (no news) | 0.506 | +5.6% (33 picks) |
| + VADER | 0.505 | +6.2% (28 picks) |
| **+ GPT (main)** | **0.512** | **+5.3% (34 picks)** |
| + GPT + annual report | 0.525 | +3.8% (54 picks) |
| Neural network (proposal) | 0.526 | +1.9% (90 picks), Holm p = 0.65 |

<p align="center">
  <img src="figures/model_vs_random.png" width="850" alt="Profit of the model picks against 20,000 random portfolios from the same months">
</p>

**The stricter the model, the better the picks.** At a 50% threshold the picks are barely better than all dips; at 75% they earn +8.1% after 10 days, but from only 16 trades (p = 0.07). The model cannot rank the average dip; only its most confident picks carry information.

**Bargain or trap?** Dips with negative firm news in the week before recover less than dips without any firm news: about −1.4 pp after 30 days beyond the market (p = 0.09). The direction fits the trap story, but the effect is too weak to turn into better picks.

**Not a free lunch.** No single input is significant at 5% (only the drop at entry at 10%). The best picks were Occidental around the Russian invasion of Ukraine; the worst were company news the model could not yet see, like Adobe's Figma deal announced on the morning of the dip.

<details>
<summary>More figures</summary>

<p align="center">
  <img src="figures/thresholds.png" width="700" alt="Mean 10-day return of the picks by probability threshold">
</p>
</details>

## Limitations

- **Survivorship:** the stocks are large firms that exist today.
- **News coverage:** the free archive stops after 2020 for 13 of the original stocks, so the news models use the largest stock of the same sector with complete news instead.
- **Fills:** with daily data we assume that the −5% limit order is always filled.
- **Timing:** headlines have a date but no time, so news from the day of the dip itself is not used.
- **Anonymisation:** in some headlines the ticker in brackets survived the `[FIRM]` replacement.
- **One regime:** the test period covers 36 months and a single oil boom, so only large effects are detectable.

## Repository structure

```
├── Final Project - Group 2 - ... .ipynb   # full analysis with outputs
├── data/                                  # processed inputs (prices, rates, filings, rated headlines)
├── gpt/rate_headlines.py                  # rates the headlines with the OpenAI API
├── figures/                               # charts used in this README
└── requirements.txt
```

## Running it

```bash
git clone https://github.com/ErdemB99/Buying-the-Dip.git
cd Buying-the-Dip
pip install -r requirements.txt
jupyter lab
```

Open the notebook and run all cells (about one minute, no internet or API key needed). The GPT ratings are already in `data/headline_table.csv`. To rate the headlines again:

```bash
export OPENAI_API_KEY="..."
python gpt/rate_headlines.py
```

### Data

| File | Source |
|---|---|
| `prices.csv` | Yahoo Finance: daily OHLCV, 2014–2025, 98 stocks, SPY and the sector ETFs |
| `headline_table.csv` | FNSPID (Nasdaq headlines) with VADER scores and the GPT ratings |
| `gpt_input_headlines.csv` | The anonymised headlines as sent to GPT |
| `fred.csv` | FRED: effective Fed funds rate (DFF) |
| `annual_filing_snapshots.csv` | SEC company facts: 10-K values with filing date |
| `universe_98.csv` | Stock list with sector ETF and SEC CIK |

## Tech

Python · pandas · NumPy · statsmodels · scikit-learn · OpenAI API · Matplotlib

## References

- De Bondt, W. F. M. & Thaler, R. (1985). Does the stock market overreact? *Journal of Finance*, 40(3), 793–805.
- MacKinlay, A. C. (1997). Event studies in economics and finance. *Journal of Economic Literature*, 35(1), 13–39.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Lopez-Lira, A. & Tang, Y. (2023). Can ChatGPT forecast stock price movements? Return predictability and large language models. arXiv:2304.07619.
- Dong, Z., Fan, X. & Peng, Z. (2024). FNSPID: A comprehensive financial news dataset in time series. arXiv:2402.06698.
