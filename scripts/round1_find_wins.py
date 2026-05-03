"""
Find where CAO actually wins.

Reads `Round1/<setting>/wilcoxon_vs_CAO.csv` for every setting and:

  1. Reports the win/lose/tie record vs each competitor (significant
     Wilcoxon, p < 0.05).
  2. Lists the specific functions where CAO BEATS jSO and LSHADE
     (the two strongest competitors).
  3. Lists functions where CAO loses badly (so we know what to fix).
"""

import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROUND1 = os.path.join(HERE, "Round1")
SETTINGS = ["CEC_2017_D10", "CEC_2017_D30", "CEC_2017_D50", "CEC_2022_D20",
            "Engineering_Penalty", "Engineering_EPS"]

KEY_OPPONENTS = ("jSO", "LSHADE")


def summarise_wilcoxon(setting):
    path = os.path.join(ROUND1, setting, "wilcoxon_vs_CAO.csv")
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    totals = (df.groupby("Competitor")["Result"]
                .value_counts()
                .unstack(fill_value=0)
                .reindex(columns=["+", "=", "-", "N/A"], fill_value=0))
    totals = totals.rename(columns={"+": "CAO_wins", "=": "ties", "-": "CAO_loses"})
    totals = totals.sort_values("CAO_wins", ascending=False)
    wins_vs_key = {opp: df[(df["Competitor"] == opp) & (df["Result"] == "+")]["Function"].tolist()
                   for opp in KEY_OPPONENTS}
    losses_vs_key = {opp: df[(df["Competitor"] == opp) & (df["Result"] == "-")]["Function"].tolist()
                     for opp in KEY_OPPONENTS}
    return totals, wins_vs_key, losses_vs_key


def main():
    overall_summary_path = os.path.join(ROUND1, "where_CAO_wins.txt")
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    for setting in SETTINGS:
        out(f"\n{'='*72}\n{setting}\n{'='*72}")
        result = summarise_wilcoxon(setting)
        if result is None:
            out("  [no wilcoxon file]")
            continue
        totals, wins_key, losses_key = result

        out("\n  Win/tie/lose record (significant Wilcoxon, p<0.05):")
        out(f"    {'Competitor':<10} {'CAO wins':>8}  {'ties':>5}  {'CAO loses':>9}")
        for comp, row in totals.iterrows():
            out(f"    {comp:<10} {int(row['CAO_wins']):>8}  {int(row['ties']):>5}  {int(row['CAO_loses']):>9}")

        for opp in KEY_OPPONENTS:
            wins = wins_key.get(opp, [])
            losses = losses_key.get(opp, [])
            out(f"\n  vs {opp}:")
            out(f"    CAO BEATS on {len(wins)} function(s):")
            for f in wins:
                out(f"      + {f}")
            out(f"    CAO LOSES on {len(losses)} function(s):")
            for f in losses:
                out(f"      - {f}")

    with open(overall_summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[Saved to {overall_summary_path}]")


if __name__ == "__main__":
    main()
