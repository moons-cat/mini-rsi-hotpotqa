import math
import numpy as np
import argparse, json, platform
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from data import D, load, save, prepare, digest
from agent import task, learn, client

OUT = Path("outputs")
REPORT = Path("reports/technical_report.md")


def usage(calls):
    values = [c["tokens"] for c in calls]
    return dict(
        requests=len(values), tokens="unknown" if "unknown" in values else sum(values)
    )


def metrics(rows, calls):
    n = len(rows)
    return dict(
        n=n,
        em=100 * sum(r["em"] for r in rows) / n,
        f1=100 * sum(r["f1"] for r in rows) / n,
        doc_recall=100 * sum(r["doc_recall"] for r in rows) / n,
        full_coverage=100 * sum(r["full_coverage"] for r in rows) / n,
        reads=sum(len(r["reads"]) for r in rows) / n,
        invalid=100
        * sum(r["invalid"] for r in rows)
        / sum(len(r["steps"]) for r in rows),
        loaded=100 * sum(bool(r["skill"]) for r in rows) / n,
        **usage(calls),
    )


def exact_p(w, l):
    n = w + l
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2**n)


def paired(records):
    result = {}
    keys = ["em", "f1", "doc_recall", "full_coverage"]
    after = records["V3"]
    ids = [r["id"] for r in after]
    if len(set(ids)) != 100 or len(ids) != 100:
        raise ValueError("unpaired evaluation")
    rng = np.random.default_rng(42)
    # Same paired draws for all metrics; preserve the two sample strata.
    draws = []
    for kind in ("bridge", "comparison"):
        idx = [i for i, r in enumerate(after) if r["kind"] == kind]
        draws.append(rng.choice(idx, (10000, len(idx)), replace=True))
    samples = np.concatenate(draws, axis=1)
    if samples.shape[1] != 100:
        raise ValueError("unknown type")
    for ref in ("V0", "V1"):
        before = records[ref]
        if [r["id"] for r in before] != ids:
            raise ValueError("unpaired evaluation")
        diffs = [
            dict(id=a["id"], **{k: b[k] - a[k] for k in keys})
            for a, b in zip(before, after)
        ]
        stats = {}
        for k in keys:
            x = np.array([d[k] for d in diffs])
            w, l = int((x > 0).sum()), int((x < 0).sum())
            stats[k] = dict(
                wins=w,
                losses=l,
                ties=len(x) - w - l,
                pp=100 * x.mean(),
                ci95=np.percentile(100 * x[samples].mean(axis=1), [2.5, 97.5]).tolist(),
            )
            if k in ("em", "full_coverage"):
                stats[k]["mcnemar_p"] = exact_p(w, l)
        result[ref] = dict(metrics=stats, changes=diffs)
    return result


def figures(folder, m):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for bar, labels, name in [
        (False, ["V0", "V1", "V2", "V3"], "curve"),
        (True, ["V0", "V1", "V3"], "comparison"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for key, offset, color in [("em", -0.18, "#175574"), ("f1", 0.18, "#dc7937")]:
            y = [m[k][key] for k in labels]
            if bar:
                ax.bar(
                    [i + offset for i in range(3)],
                    y,
                    0.36,
                    label=key.upper(),
                    color=color,
                )
            else:
                ax.plot(range(4), y, "o-", label=key.upper(), color=color)
        ax.set_xticks(range(len(labels)), labels)
        ax.set(
            ylim=(0, 105),
            ylabel="Score (%)",
            title="HotpotQA Distractor | validation subset (n=100)",
        )
        ax.legend(ncol=2)
        fig.tight_layout()
        fig.savefig(folder / (name + ".png"), dpi=160)
        plt.close(fig)


def report(folder, m, records, config):
    REPORT.parent.mkdir(exist_ok=True, parents=True)
    head = "# Mini-RSI 实验结果\n\n"
    text = (
        head
        + "## 运行记录\n\n"
        + str(folder.as_posix())
        + "\n\n"
        + json.dumps(
            {k: v for k, v in config.items() if k not in ("prompts", "learner_format")},
            ensure_ascii=False,
        )
        + "\n\n"
    )
    for group in (["L1", "L2", "L3"], ["V0", "V1", "V3", "V2"]):
        text += "|阶段|题数|EM %|F1 %|文档召回 %|全覆盖 %|平均读取|无效 %|加载 %|请求|tokens|\n|---|---|---|---|---|---|---|---|---|---|---|\n"
        for k in group:
            text += (
                "|"
                + k
                + "|"
                + "|".join(
                    f"{v:.2f}" if isinstance(v, float) else str(v)
                    for v in m[k].values()
                )
                + "|\n"
            )
        text += "\n"
    for k in ["V0", "V1"]:
        text += f"V3 相对 {k} 的 EM 和 F1 分别变化 {m['V3']['em']-m[k]['em']:+.2f} 和 {m['V3']['f1']-m[k]['f1']:+.2f} 个百分点。\n\n"
    for ref, d in paired(records).items():
        for metric, row in d["metrics"].items():
            lo, hi = row["ci95"]
            text += f"V3 对 {ref} 的 {metric} 变化为 {row['pp']:+.2f} 个百分点，95% 区间 [{lo:.2f}, {hi:.2f}]。"
            if "mcnemar_p" in row:
                text += f" McNemar p={row['mcnemar_p']:.4g}。"
            text += "\n\n"
    for name in ["curve", "comparison"]:
        text += f"![{name}](../{folder.as_posix()}/{name}.png)\n\n"
    for i in range(1, 4):
        h = load(folder / f"update{i}.json")
        text += (
            f"### V{i} 提炼结果（{h['status']}）\n\n    "
            + json.dumps(h["new"], ensure_ascii=False)
            + "\n\n"
        )
    pairs = [
        (a, b) for k in ["V3", "V1", "V2"] for a, b in zip(records["V0"], records[k])
    ]
    used = next((b for a, b in pairs if b["skill"]), None)
    bad = next(
        ((a, b) for a, b in pairs if b["em"] < a["em"] or b["f1"] < a["f1"]), None
    )
    bad = bad or next(((a, b) for a, b in pairs if b["skill"] and not b["em"]), None)
    text += "### 逐题核查\n\n"
    for label, example in [("加载与执行", used), ("退化或加载后未完全匹配", bad)]:
        text += label + "\n\n"
        for r in example if isinstance(example, tuple) else [example]:
            text += (
                "    "
                + json.dumps(
                    {k: v for k, v in r.items() if k != "steps"}, ensure_ascii=False
                )
                + "\n\n"
                if r
                else "未观察到对应案例。\n\n"
            )
    if not any(r["skill"] for rs in records.values() for r in rs):
        text += "仅完成流程，未观察到有效 Skill 复用。"
    text += "加载只表明指令进入上下文，不能证明模型采纳了它或由此改善。逐步观察见 records.jsonl。"
    (folder / "technical_report.md").write_text(
        text.replace("../", "../../"), encoding="utf8"
    )
    REPORT.write_text(text, encoding="utf8")


def run(mode, limit, root=OUT, resume=None):
    folder = root / (mode.upper() + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    folder.mkdir(parents=True)
    print(folder)
    config = dict(mode=mode, python=platform.python_version(), status="incomplete")
    call = None
    try:
        split = D / "expanded"
        manifest = load(split / "manifest.json")
        if mode == "run":
            if set(manifest["excluded_test_ids"]) & set(manifest["groups"]["test"]):
                raise ValueError("old test overlap")
            save(
                folder / "protocol.json",
                dict(
                    comparison="V3 vs V0 primary, V3 vs V1 secondary. Both EM and F1 must increase for a joint gain. V2 descriptive only.",
                    sample_sha256=digest(split / "manifest.json"),
                    files={
                        f: digest(Path(f)) for f in ("main.py", "agent.py", "data.py")
                    },
                    plan="3 x 30 train, 100 unused validation, stratified paired bootstrap 10000 seed 42 percentile 95%, two-sided exact McNemar EM and coverage; unadjusted exploratory",
                ),
            )
        save(folder / "manifest.json", manifest)
        if resume is not None:
            if mode != "run" or load(resume / "manifest.json") != manifest:
                raise ValueError("resume mismatch")
        call = client(folder, mode, limit, config, resume)
        save(folder / "config.json", config)
        m, records = {}, {}

        def snapshot(i, lib):
            save(folder / f"skills_v{i}.json", lib)
            save(folder / "skills.json", lib)

        def batch(k, lib, rows):
            start = len(call.calls)
            call.group = k
            records[k] = []
            for row in rows:
                call.id = row["id"]
                before = len(call.calls)
                r = task(call, row, lib)
                r.update(group=k, **usage(call.calls[before:]))
                records[k].append(r)
                with (folder / "records.jsonl").open("a", encoding="utf8") as f:
                    print(json.dumps(r, ensure_ascii=False), file=f)
            m[k] = metrics(records[k], call.calls[start:])
            save(folder / "metrics.json", m)
            return records[k]

        def sample(k):
            p = split / f"{k}.json"
            if digest(p) != manifest["samples"][k]:
                raise ValueError("sample changed")
            rows = load(p)
            if [r["id"] for r in rows] != manifest["groups"][k]:
                raise ValueError("sample ID mismatch")
            return rows

        smoke = mode == "smoke"
        lib = []
        snapshot(0, lib)
        if smoke:
            extra = sample("smoke")
        for i in range(1, 2 if smoke else 4):
            k = f"L{i}"
            rows = batch(k, lib, extra[:1] if smoke else sample(k))
            call.id = None
            h = learn(call, lib, rows)
            save(folder / f"update{i}.json", h)
            m[k].update(usage([c for c in call.calls if c["group"] == k]))
            lib = h["new"]
            snapshot(i, lib)
        if smoke:
            batch("reuse", lib, extra[1:])
        else:
            frozen = [load(folder / f"skills_v{i}.json") for i in range(4)]
            save(
                folder / "frozen.json",
                {f"V{i}": digest(folder / f"skills_v{i}.json") for i in range(4)},
            )
            test = sample("test")
            for i, lib in enumerate(frozen):
                batch(f"V{i}", lib, test)
            save(folder / "paired.json", paired(records))
        m["total"] = usage(call.calls)
        save(folder / "metrics.json", m)
        if mode == "run":
            figures(folder, m)
            report(folder, m, records, dict(config, status="complete", **m["total"]))
        config["status"] = "complete"
    except Exception as e:
        config["error"] = (
            str(e)
            if str(e)
            in (
                "infrastructure_error",
                "budget_exhausted",
                "WAITING_FOR_API",
                "context_budget_exceeded",
            )
            else type(e).__name__
        )
        raise
    finally:
        if call:
            config.update(usage(call.calls))
        save(folder / "config.json", config)
        if mode != "mock":
            save(root / "status.json", dict(config, folder=str(folder)))
    return folder


if __name__ == "__main__":
    load_dotenv(".env")
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["prepare", "mock", "smoke", "run"], required=True)
    p.add_argument("--rounds", type=int, choices=[3], default=3)
    p.add_argument("--max-api-calls", type=int)
    p.add_argument("--resume-from", type=Path)
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.mode == "prepare":
        try:
            prepare()
        except Exception as exc:
            save(
                OUT / "prepare_error.json",
                dict(status="DATA_UNAVAILABLE", error=type(exc).__name__),
            )
            raise SystemExit("DATA_UNAVAILABLE") from None
    else:
        ceiling = 20 if args.mode == "smoke" else 2500
        run(
            args.mode,
            ceiling if args.max_api_calls is None else min(ceiling, args.max_api_calls),
            resume=args.resume_from,
        )
