from collections import Counter
from statistics import mean

from .common import ARMS, CFG, OUT, read, write_metadata
from .prompts import rank, SYSTEM, END


def sampling_audit(table):
    rows = []
    for arm in ARMS:
        for it in range(1, CFG["iterations"] + 1):
            record = read(OUT / arm / str(it) / "optimizer.json")
            base = record["input"][0]["content"]
            retries = record.get("retry_inputs", {})
            for retry in retries.values():
                if not retry[0]["content"].startswith(base):
                    raise ValueError("Retry changed history")
            samples = record["samples"]
            reasons = Counter(s["rejected"] for s in samples if s["rejected"])
            retry = [s for s in samples if str(s["seed"] - CFG["seed"] - 100*it) in retries]
            for index, sample in enumerate(samples):
                offset = index - sample["index"]
                if sample["seed"] != CFG["seed"] + 100*it + offset:
                    raise ValueError("Inconsistent sampling schedule")
            rows.append(dict(arm=arm, iteration=it, sampled=len(samples), rejected=reasons.total(),
                             retry_samples=len(retry), accepted_with_reminder=sum(not s["rejected"] for s in retry),
                             duplicate=reasons["duplicate"], markup_or_metric=reasons["markup or metric"],
                             fixed_or_meta=reasons["fixed field or meta instruction"],
                             other=sum(v for k,v in reasons.items() if k not in
                                       ("duplicate", "markup or metric", "fixed field or meta instruction"))))
    table("sampling.csv", rows)


def comparisons(table, summary):
    
    rows = []
    for arm in ARMS:
        for ref in ("H0", "H1", "H2", "M3", "E0", "E1", "E3", "E4", "Strong V1", "Strong V2"):
            if arm == ref:
                continue
            a, b = [summary[k]["pairs"] for k in (arm, ref)]
            if set(a) != set(b):
                raise ValueError("Unpaired comparison")
            delta = [a[p]["J"]-b[p]["J"] for p in a]
            omitted = [mean(delta[:i] + delta[i+1:]) for i in range(len(delta))]
            rows.append(dict(method=arm, reference=ref, delta_J=mean(delta),
                             better=sum(d>1e-10 for d in delta), tied=sum(abs(d)<=1e-10 for d in delta),
                             worse=sum(d< -1e-10 for d in delta),
                             min_leave_one_out=min(omitted), max_leave_one_out=max(omitted)))
    table("paired_differences.csv", rows)


def export_winners():
    manual = rank(read(OUT / "seeds.json"))[0]
    (OUT/"H0").mkdir(exist_ok=True)
    write_metadata(OUT / "H0/best.json", manual)
    (OUT / "H0/best.txt").write_text(manual["prompt"]+"\n")
    winners = {"H0": manual, **read(OUT / "locked.json")["winners"]}
    lines = ["# Phase 2 训练集选定的写作指令", "",
             "H0 仅从两个人工起点中选择。各组均使用相同的[固定模板](../phase2/prompts.py)，"
             "将以下文字填在用户消息末段的 Writing strategy 后。", "",
             "## 固定系统消息", "", SYSTEM, "", "## 固定结尾", "", END.strip(), ""]
    for arm, winner in winners.items():
        slot = "人工起点"
        if arm != "H0":
            for it in range(1, CFG["iterations"] + 1):
                items = read(OUT / arm / str(it) / "round.json")["candidates"]
                if winner in items:
                    slot = f"第 {it} 轮候选 {items.index(winner)+1}"
        lines.extend([f"## {arm} · {slot}", "",
                      f"训练 J 为 {winner['metrics']['J']:.6f}，指令长度为 {winner['instruction_tokens']} tokens。"
                      f"[训练证据](train/{winner['id']}/result.json) · [纯文本]({arm}/best.txt)", "",
                      "~~~text", winner["prompt"], "~~~", ""])
    (OUT/"best_prompts.md").write_text("\n".join(lines))
