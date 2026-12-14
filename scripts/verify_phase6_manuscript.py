"""Check manuscript numeric tables against saved Phase 5 runs and Phase 1 splits."""

import csv
import hashlib
import json
import statistics
from pathlib import Path

from scripts.verify_phase5_artifacts import verify as verify_phase5

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/phase6_manuscript_draft.md"


def section(text, name):
    opening = f"<!-- BEGIN PHASE6_{name}_TABLE -->"
    closing = f"<!-- END PHASE6_{name}_TABLE -->"
    if text.count(opening) != 1 or text.count(closing) != 1:
        raise ValueError(f"Missing or duplicate {name} table markers")
    return text.split(opening, 1)[1].split(closing, 1)[0]


def check_rows(table, expected):
    observed = [line.strip() for line in table.splitlines() if line.strip().startswith("|")]
    if len(observed) != len(expected) + 2:
        raise ValueError(f"Table row count {len(observed)} != {len(expected)} + two headers")
    if observed[2:] != expected:
        for i, (actual, wanted) in enumerate(zip(observed[2:], expected), start=1):
            if actual != wanted:
                raise ValueError(f"Mismatched row {i}: {actual!r} != {wanted!r}")


def main():
    verify_phase5()  # Independently recompute every target metric from predictions.
    paper = PAPER.read_text(encoding="utf-8")
    cfg_bytes = (ROOT / "configs/phase5_comparison_v1.json").read_bytes()
    config = json.loads(cfg_bytes)
    manifest_bytes = (ROOT / config["split_manifest"]).read_bytes()
    manifest = json.loads(manifest_bytes)
    output = ROOT / config["output_dir"]
    completion = json.loads((output / "completion.json").read_text())
    assert completion["runs"] == 84 and completion["rows"] == 28
    assert completion["config_sha256"] == hashlib.sha256(cfg_bytes).hexdigest()
    assert completion["manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest()
    assert len(manifest["windows"]) == 1822 and manifest["verification"]["recordings"] == 44
    summary = json.loads((output / "summary.json").read_text())["rows"]
    by_key = {(r["transfer"], r["variant"]): r for r in summary}
    assert len(summary) == len(by_key) == 28
    with (output / "summary.csv").open(newline="", encoding="utf-8") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == 28
    result_rows = []
    for row in csv_rows:
        r = by_key[(row["transfer"], row["variant"])]
        for name in ("macro_f1_mean", "macro_f1_sd", "accuracy_mean", "accuracy_sd"):
            assert float(row[name]) == r[name]
        result_rows.append(
            f"| {r['transfer']} | `{r['variant']}` | "
            f"{r['macro_f1_mean']:.3f} ± {r['macro_f1_sd']:.3f} | "
            f"{r['accuracy_mean']:.3f} ± {r['accuracy_sd']:.3f} |"
        )
    check_rows(section(paper, "RESULT"), result_rows)

    recalls = []
    for transfer in config["transfers"]:
        for variant in ("original", "enhanced_median", "fusion_median"):
            r = by_key[(transfer, variant)]
            values = r["per_class_recall_mean"]
            recalls.append(f"| {transfer} | `{variant}` | " + " | ".join(
                f"{values[str(i)]:.3f}" for i in range(3)) + " |")
    check_rows(section(paper, "RECALL"), recalls)

    split_rows = []
    for transfer in config["transfers"]:
        roles = manifest["verification"]["transfer_class_counts"][transfer]
        domains = manifest["transfers"][transfer]
        split_rows.append(
            f"| {transfer} | {', '.join(domains['source_domains'])} | "
            f"{', '.join(domains['target_domains'])} | "
            + " | ".join(str(sum(roles[role])) for role in (
                "train", "validation", "gap", "target_final_evaluation_only")) + " |"
        )
    check_rows(section(paper, "SPLIT"), split_rows)

    for transfer, variant, row, column, number in (
        ("BQ_to_PIFA", "fusion_median", 1, 2, 802),
        ("NLOS_to_LOS", "fusion_median", 2, 1, 743),
    ):
        assert by_key[(transfer, variant)]["confusion_matrix_sum"][row][column] == number
    assert sum(by_key[("BQ_to_PIFA", "fusion_median")]["confusion_matrix_sum"][1]) == 933
    assert sum(by_key[("NLOS_to_LOS", "fusion_median")]["confusion_matrix_sum"][2]) == 936
    assert by_key[("PIFA_to_BQ", "original")]["confusion_matrix_sum"][0][0] == 0
    assert len({row["run_metrics"][i] for row in summary for i in range(3)}) == 84
    assert f"{completion['wall_seconds']:.2f} s" in paper
    assert {r["parameters"] for r in summary} == {22771, 22971, 89827}
    assert [by_key[("LOS_to_NLOS", "original")]["parameters"],
            by_key[("LOS_to_NLOS", "fusion_median")]["parameters"],
            by_key[("LOS_to_NLOS", "original_wide")]["parameters"]] == [22771, 22971, 89827]
    for variant, expected in (("original", "0.300"), ("enhanced_median", "0.544"),
                              ("fusion_median", "0.580")):
        actual = statistics.mean(by_key[(transfer, variant)]["macro_f1_mean"]
                                 for transfer in config["transfers"])
        assert f"{actual:.3f}" == expected
    seed42 = json.loads((output / "LOS_to_NLOS/original_seed42/metrics.json").read_text())
    assert f"{seed42['target_final']['macro_f1']:.3f}" == "0.316"
    assert f"{seed42['target_final']['accuracy']:.3f}" == "0.350"

    # Check the claim-bearing narrative values as well as the marked tables.
    for snippet in (
        "802 of the 933 walking examples", "743 of 936 class-2 examples",
        "799.44 s", "22,771", "22,971", "89,827",
        "0.300 for original, 0.544 for median-only, and 0.580 for median fusion",
        "macro-F1 0.316, accuracy 0.350",
    ):
        if snippet not in paper:
            raise ValueError(f"Missing reviewed narrative claim: {snippet}")
    print("Verified 28 result rows, 12 recall rows, four split rows and 84 linked runs")


if __name__ == "__main__":
    main()
