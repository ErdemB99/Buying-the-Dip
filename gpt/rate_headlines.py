"""Rate the news headlines with the OpenAI API.

For every headline in data/gpt_input_headlines.csv (company name replaced by [FIRM], no date):
  1. gpt-4o-mini: relevant (0/1), direction (-2 to +2), new_info (0/1)  -> data/gpt_ratings.csv
  2. gpt-4.1:     news type (earnings, legal, deal, ...)                   -> data/gpt_types.csv
Both results are then merged into data/headline_table.csv by headline id.

Run from the repository folder:

    pip install openai pandas
    export OPENAI_API_KEY="..."
    python gpt/rate_headlines.py

The script can be stopped and started again; finished headlines are skipped.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from openai import AuthenticationError, OpenAI

INPUT = Path("data/gpt_input_headlines.csv")
RATINGS = Path("data/gpt_ratings.csv")
TYPES = Path("data/gpt_types.csv")
TABLE = Path("data/headline_table.csv")

RATING_MODEL = "gpt-4o-mini"
TYPE_MODEL = "gpt-4.1"
BATCH_SIZE = 40
WORKERS = 6

TYPES_LIST = ["earnings_guidance", "legal_regulatory", "management", "deal_mna", "analyst_rating",
              "product_business", "sector_commodity", "macro_market", "price_move_only", "other"]

RATING_PROMPT = """You rate financial news headlines about one listed US company, called [FIRM].
For each headline return:
- "relevant": 1 if the headline is about [FIRM]'s own business, results, management, products, legal or regulatory situation; 0 if it is generic market commentary, a list of stocks, or about another company.
- "direction": the likely effect on [FIRM]'s future earnings or business outlook: -2 clearly worse, -1 somewhat worse, 0 neutral or unclear, 1 somewhat better, 2 clearly better.
- "new_info": 1 if it reports new information (results, guidance, deals, lawsuits, regulation, management change, downgrades/upgrades); 0 if it only describes a price move or gives opinion.
Judge only the words. Do not use any knowledge of what happened to the stock later.
Answer with JSON only: {"scores": [{"id": <id>, "relevant": 0|1, "direction": -2..2, "new_info": 0|1}, ...]} in the same order."""

TYPE_PROMPT = f"""You classify financial news headlines about one listed US company, called [FIRM].
For each headline give "reason", exactly one of: {", ".join(TYPES_LIST)}.
- earnings_guidance: quarterly results, revenue, profit, guidance, outlook numbers
- legal_regulatory: lawsuits, probes, fines, regulation, antitrust, government decisions
- management: CEO/CFO/board changes, executive behaviour, strikes, layoffs
- deal_mna: acquisitions, mergers, divestments, large contracts or partnerships
- analyst_rating: upgrades, downgrades, price targets, rating changes
- product_business: products, launches, recalls, operations, demand, supply chain
- sector_commodity: news about the industry or commodity prices (oil, chips, rates for banks) rather than [FIRM] itself
- macro_market: the economy, the Fed, inflation, the whole stock market, geopolitics
- price_move_only: only says that the stock moved, with no reason given
- other: lists of stocks, investing advice, anything else
Judge only the words; do not use knowledge of what happened later.
Answer with JSON only: {{"scores": [{{"id": <id>, "reason": "<one of the list>"}}, ...]}} in the same order."""


def ask(client, model, prompt, rows):
    """Send one batch of headlines and return the list of scores (empty list if it keeps failing)."""
    text = "\n".join(f'{r["id"]}: {r["headline_anon"]}' for r in rows)
    wanted = {r["id"] for r in rows}
    for attempt in range(6):
        try:
            response = client.chat.completions.create(
                model=model, temperature=0, response_format={"type": "json_object"},
                messages=[{"role": "system", "content": prompt}, {"role": "user", "content": text}])
            scores = json.loads(response.choices[0].message.content)["scores"]
            return [s for s in scores if s.get("id") in wanted]
        except AuthenticationError:
            raise
        except Exception as error:  # rate limit, timeout or invalid JSON: wait and try again
            last_error = error
            time.sleep(2 ** attempt)
    print(f"Batch starting at id {rows[0]['id']} failed: {last_error}")
    return []


def run_job(client, model, prompt, out_file, columns, clean):
    headlines = pd.read_csv(INPUT)
    done = set(pd.read_csv(out_file)["id"]) if out_file.exists() else set()
    todo = headlines.loc[~headlines["id"].isin(done)].to_dict("records")
    print(f"{model}: {len(done):,} done, {len(todo):,} to go")
    batches = [todo[i:i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]

    new_file = not out_file.exists()
    with ThreadPoolExecutor(WORKERS) as pool, out_file.open("a") as out:
        if new_file:
            out.write(",".join(["id"] + columns) + "\n")
        futures = [pool.submit(ask, client, model, prompt, batch) for batch in batches]
        for k, future in enumerate(as_completed(futures), 1):
            for score in future.result():
                values = clean(score)
                out.write(",".join(str(v) for v in [int(score["id"])] + [values[c] for c in columns]) + "\n")
            out.flush()
            if k % 50 == 0:
                print(f"  {k}/{len(batches)} batches")


def clean_rating(score):
    return {"relevant": int(score.get("relevant", 0)),
            "direction": int(score.get("direction", 0)),
            "new_info": int(score.get("new_info", 0))}


def clean_type(score):
    reason = score.get("reason")
    return {"reason": reason if reason in TYPES_LIST else "other"}


def merge_into_table():
    table = pd.read_csv(TABLE, low_memory=False)
    ratings = pd.read_csv(RATINGS).drop_duplicates("id")
    types = pd.read_csv(TYPES).drop_duplicates("id")
    table = (table.drop(columns=["relevant", "direction", "new_info", "reason"], errors="ignore")
             .merge(ratings, on="id", how="left").merge(types, on="id", how="left"))
    table.to_csv(TABLE, index=False)
    print(f"{TABLE}: {table['relevant'].notna().sum():,} headlines with a GPT rating")


def main():
    client = OpenAI()
    try:
        client.models.list()
    except AuthenticationError:
        raise SystemExit("The API key was rejected. Set it with: export OPENAI_API_KEY=...")
    run_job(client, RATING_MODEL, RATING_PROMPT, RATINGS, ["relevant", "direction", "new_info"], clean_rating)
    run_job(client, TYPE_MODEL, TYPE_PROMPT, TYPES, ["reason"], clean_type)
    merge_into_table()


if __name__ == "__main__":
    main()
