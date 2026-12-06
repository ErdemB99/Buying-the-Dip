# Buying the Dip – Final Project, Group 2

20598 Finance with Big Data, Bocconi University  
Henricus Bracht, Erdem Bayrakcioglu, Leonard Fischbach, Jan Szkulepa

**Question:** when a large US stock falls 5% within a week, is it a bargain (an overreaction that will reverse) or a trap (new information the market has priced in correctly)? And can a model tell the two apart on the day of the drop?

## Contents

| File / folder | What it is |
|---|---|
| `Final Project - Group 2 - ... .ipynb` | The full analysis, executed, with all tables and figures |
| `data/` | Processed inputs; the notebook runs from these files only |
| `gpt/rate_headlines.py` | Script that rated the headlines with the OpenAI API |
| `requirements.txt` | Python packages |

## How to run

```bash
cd Buying-the-Dip
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Open the notebook and use **Restart Kernel and Run All Cells**. It takes about one minute and needs no internet connection or API key. All random draws use seed 42.

## Method in short

- **Dip:** the price trades at least 5% below the close five trading days earlier. We buy at that moment (or at the open if the stock opens below the threshold) and sell at the open 5, 10 or 30 trading days later, with a 0.1% fee per side.
- **Stocks:** 30 large US stocks, five from each of six sectors, 2014–2023. For the news models, 13 stocks without headlines after 2020 are replaced by the largest stock of the same sector with complete news. A robustness check uses 98 stocks.
- **Exploration:** beta (OLS as in PC Lab 2), dip frequency by sector, returns after a dip, and a CAPM event study (as in our hackathon) to separate the market from the dip itself.
- **Inputs:** prices, the Fed funds rate, annual reports and the headlines of the week before the dip. Only information available at the time of the buy is used.
- **News:** GPT rated every headline: is it about the firm, is it good or bad for the outlook, is it new information, and what type of news it is. Company names were replaced by `[FIRM]` and no dates were sent. VADER is the comparison.
- **Models:** logistic regression (main model, buy if the probability of profit is at least 70%) and the neural network from our proposal. Train 2014–2018, validation 2019–2020, test 2021–2023, used once.
- **Tests:** bootstrap of whole months with Holm correction across the three holding periods, and 20,000 random portfolios from the same months.

## Main results

| | Result |
|---|---|
| Dip frequency | Tech about 7 dips per stock and year, staples 3 (rank correlation of beta and dips 0.83) |
| Beyond the market | +0.3% after 5 days, +0.7% after 30 days (CAPM event study) |
| Main model, 10 days | 34 of 747 test dips, +5.3% vs +0.9% for all dips, p = 0.03, Holm p = 0.09 |
| vs. random portfolios | $1,818 profit vs $489 for a typical random portfolio; fewer than 0.1% do as well |
| GPT news | Test AUC 0.512 with GPT vs 0.506 without news, so no real help |
| Caveat | 19 of 34 picks are oil stocks in the 2022 energy boom; without energy and on 98 stocks there is no edge |

## Data

| File | Source |
|---|---|
| `prices.csv` | Yahoo Finance (`yfinance`), daily open/high/low/close/volume 2014–2025 for 98 stocks, SPY and the sector ETFs |
| `universe_98.csv` | Our stock list with sector ETF and SEC CIK |
| `fred.csv` | FRED, effective Fed funds rate (DFF) |
| `annual_filing_snapshots.csv` | SEC company facts (10-K values with filing date) |
| `headline_table.csv` | FNSPID news dataset (Nasdaq headlines), with VADER score and the GPT ratings, joined by `id` |
| `gpt_input_headlines.csv` | The headlines as sent to GPT, with the company name replaced by `[FIRM]` |

`headline_table.csv` already contains the GPT ratings. To rate the headlines again (costs a few dollars):

```bash
pip install openai
export OPENAI_API_KEY="..."
python gpt/rate_headlines.py
```

The ratings used gpt-4o-mini, the news types gpt-4.1. About 94% of the headlines in the news windows have a rating; the others were not included in the file sent to GPT.

## Limitations

- **Survivorship:** we picked large firms that exist today.
- **Replaced stocks:** 13 stocks were replaced to get complete news.
- **Order fills:** with daily data we assume that the −5% limit order is always filled.
- **Same-day news:** headlines have a date but no time, so news from the day of the dip is not used.
- **Ticker leak:** in some headlines the ticker in brackets was not removed by the `[FIRM]` replacement.
- **Short test period:** 36 months with one oil boom.
