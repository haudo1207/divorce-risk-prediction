from __future__ import annotations

from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from preprocessing import PROCESSED_DATA_PATH, PROJECT_ROOT, load_data, prepare_association_transactions


REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"


def _format_itemsets_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    formatted = df.copy()
    for col in ["antecedents", "consequents"]:
        if col in formatted.columns:
            formatted[col] = formatted[col].apply(lambda itemset: ", ".join(sorted(itemset)))
    return formatted


def mine_apriori_rules(
    transactions: pd.DataFrame,
    min_support: float = 0.02,
    min_lift: float = 1.2,
    min_confidence: float = 0.5,
) -> pd.DataFrame:
    """Mine practical Apriori rules that lead to divorce."""
    frequent_itemsets = apriori(transactions, min_support=min_support, use_colnames=True)
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_lift)
    rules = rules[rules["confidence"] >= min_confidence].copy()
    rules = rules[rules["consequents"].apply(lambda x: "Divorced" in x)].copy()
    rules["length"] = rules["antecedents"].apply(len)
    rules = rules[rules["length"].isin([2, 3])]
    return rules.sort_values(by="confidence", ascending=False)


def mine_fpgrowth_rules(
    transactions: pd.DataFrame,
    min_support: float = 0.02,
    min_lift: float = 1.2,
    min_confidence: float = 0.5,
) -> pd.DataFrame:
    """Mine practical FP-Growth rules that lead to divorce."""
    frequent_itemsets = fpgrowth(transactions, min_support=min_support, use_colnames=True)
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_lift)
    rules = rules[
        (rules["consequents"].apply(lambda x: "Divorced" in x))
        & (rules["confidence"] >= min_confidence)
        & (rules["antecedents"].apply(lambda x: len(x) in [2, 3]))
    ].copy()
    return rules.sort_values(by="confidence", ascending=False)


def main() -> None:
    df = load_data(PROCESSED_DATA_PATH)
    transactions = prepare_association_transactions(df)

    apriori_rules = mine_apriori_rules(transactions)
    fp_rules = mine_fpgrowth_rules(transactions)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    _format_itemsets_for_csv(apriori_rules).to_csv(REPORTS_DIR / "apriori_rules.csv", index=False)
    _format_itemsets_for_csv(fp_rules).to_csv(REPORTS_DIR / "fpgrowth_rules.csv", index=False)

    cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    print("Top Apriori rules")
    print(_format_itemsets_for_csv(apriori_rules[cols].head(10)).to_string(index=False))
    print("\nTop FP-Growth rules")
    print(_format_itemsets_for_csv(fp_rules[cols].head(10)).to_string(index=False))


if __name__ == "__main__":
    main()

