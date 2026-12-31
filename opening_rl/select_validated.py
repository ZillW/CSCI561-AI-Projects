"""Conservative per-opening policy gate on explicit validation cases.

This is model selection, not an independent final test. Official opponents
remain untested. Keep an original opening unless validation shows a new win
and no conversion of an original win into a loss for that scenario.
"""
import argparse
import json
import opening_book as ob


def select(book, report):
    decisions = []
    for key, point in list(book["policy"].items()):
        cases = [case for case in report["cases"] if case["scenario"] == key]
        # Refuse to silently use a report made for a different candidate.
        if any(case["learned_move"] != list(divmod(point, 5)) for case in cases):
            raise ValueError("Report action differs from candidate for " + key)
        gains = sum(case["original_margin"] <= 0 < case["learned_margin"] for case in cases)
        losses = sum(case["learned_margin"] <= 0 < case["original_margin"] for case in cases)
        keep = bool(cases) and gains > 0 and losses == 0
        if not keep:
            del book["policy"][key]
        decisions.append({"scenario": key, "candidate": point, "cases": len(cases),
                          "new_wins": gains, "lost_wins": losses, "activated": keep})
    book["validation"].append({"source_report": report["book"], "decisions": decisions,
                               "note": "Used for model selection; not an independent final test"})
    return decisions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--book", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--out", default="opening_book.json")
    args = parser.parse_args()
    book = ob.load(args.book)
    with open(args.report, "r") as stream:
        report = json.load(stream)
    for decision in select(book, report):
        print(decision)
    ob.save(args.out, book)
    print("Saved conservative policy:", book["policy"])


if __name__ == "__main__":
    main()
