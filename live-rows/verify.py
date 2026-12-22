"""Recompute live-row TTFT comparisons from the archived matched batches."""

import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent / "results"


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def check():
    coverage = rows("coverage")
    data = rows("pairs")
    assert len(coverage) == 8 and all(x["ok"] == "True" for x in coverage)
    assert len(data) == len({(x["case"], x["g"]) for x in data}) == 168
    assert sum(int(x["requests"]) for x in coverage) == 4 * sum(
        int(x["count"]) for x in data
    ) == 21120
    cases = {x["case"] for x in data}
    assert len(cases) == 14
    for case in cases:
        assert {int(x["g"]) for x in data if x["case"] == case} == set(range(12))

    report = rows("summary")
    seen = set()
    for stats in report:
        ref, arm = stats["ref"], stats["arm"]
        subset, case = stats["subset"], stats["case"]
        key = (ref, arm, subset, case)
        assert key not in seen
        seen.add(key)
        group = [x for x in data if case == "ALL" or x["case"] == case]
        if subset == "pair_clean":
            group = [
                x for x in group
                if x[ref + "_noise"] == x[arm + "_noise"] == "False"
            ]
        elif subset == "four_clean":
            group = [x for x in group if x["clean"] == "1"]
        else:
            assert subset == "all"
        assert int(stats["n"]) == len(group)
        before = [float(x[ref + "_p50"]) for x in group]
        after = [float(x[arm + "_p50"]) for x in group]
        savings = [100 * (1 - b / a) for a, b in zip(before, after)]
        assert sum(v > 0 for v in savings) == int(stats["wins"]), key
        for column, values in [
            ("baseline", before), ("variant", after), ("pct", savings),
            ("base_read", [float(x[ref + "_read"]) for x in group]),
            ("arm_read", [float(x[arm + "_read"]) for x in group]),
        ]:
            assert abs(median(values) - float(stats[column])) < 0.000006, key
        if case == "ALL" and subset != "pair_clean":
            print(f"{ref} -> {arm}  {subset:10}  {median(savings):+6.2f}%  "
                  f"{stats['wins']}/{len(group)} faster")
    assert len(seen) == 6 * 3 * 15

    stable = [r for r in rows("check_all") if r["qsa"] == "stable"]
    assert len(stable) == 96
    assert all(r["tokens"] == "8" and r["logits_match"] == r["pre_rows_match"] == "1"
               for r in stable)
    probes = [r for r in rows("probes") if r["tag"] == "s0_4097"]
    assert {(r["lane"], r["rank"]) for r in probes} == {
        (lane, rank) for lane in "ABCD" for rank in ("0", "1")
    }
    for r in probes:
        assert r["real"] == "4097" and r["n"] == "8192"
        assert r["sent"] == ("4097" if r["lane"] in "BD" else "8192")
    print("Verified 168 matched groups, 21,120 requests and controlled checks.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification.")
    check()
