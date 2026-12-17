import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
REPO = PROJECT.parent
METRICS = ("FEC", "BEC", "TG", "EG", "BU", "Comp.", "FR", "FF", "RD", "J-FG")


def replace(path, old, new):
    content = path.read_text()
    assert old in content, f"Expected report text changed: {path}"
    path.write_text(content.replace(old, new))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def main():
    subprocess.run([sys.executable, str(ROOT / "summarize.py")], check=True)
    summary = json.loads((ROOT / "summary.json").read_text())
    assert summary["complete"] and summary["completed_tasks"] == 8
    assert sum(row["requests"] for row in summary["rows"]) == 192
    assert git("branch", "--show-current") == "main"
    assert not git("diff", "--cached", "--name-only"), "Unrelated staged changes must not be committed"
    git("fetch", "git@github.com:Huangqm1234/CIS5300_final.git", "main")
    assert git("rev-parse", "HEAD") == git("rev-parse", "FETCH_HEAD"), "Local and remote main diverged"

    result = json.loads((ROOT / "scores/plan_test_b150.scores.json").read_text())
    values = []
    for metric in METRICS:
        value = result["metrics"][metric]
        if metric == "Comp.":
            rendered = f"{value['passed']}/{value['total']}"
            valid = sum(row["metrics"][metric] is not None for row in result["requests"])
            missing = len(result["requests"]) - valid
        else:
            rendered = "null" if value is None else f"{value:.2f}"
            valid, missing = (result["eligibility"][metric][key] for key in ("valid", "missing"))
        values.append(f"{rendered} ({valid}/{missing})")
    comparison = PROJECT / "COMPARISON.md"
    replace(comparison, "| 150 | M3 | " + " | ".join(["待评分"] * len(METRICS)) + " |",
            "| 150 | [M3](outputs/m3_v2_eval_20261205_01/scores/plan_test_b150.scores.json) | " + " | ".join(values) + " |")
    replace(comparison, "当前快照：M3 完成 7/8 组；test 150 评分待补。", "当前快照：M3 完成全部 8/8 组、192 条请求。")
    replace(PROJECT / "README.md", "截至本次提交，冻结 FocusAdapt-V2 评测已完成 M3 的 7/8 组；test 150 的 32 条摘要已保存，\n补跑评分尚在进行。",
            "冻结 FocusAdapt-V2 评测已完成 M3 的全部 8/8 组、192 条请求；test 150 补跑评分已纳入。")
    replace(PROJECT / "ANALYSIS_GUIDE.md", "## 当前结论与未完成项", "## 当前结果与恢复记录")
    replace(PROJECT / "ANALYSIS_GUIDE.md",
            "截至本次提交，M3 已完成 7/8 组；test 150 的原始摘要完整，评分因任务重启失败后正在补跑\n（作业 1594419）。该组不得填零或从其他预算推断。此次 GitHub 提交是当前结果快照，后续结果需再次同步。",
            "M3 已完成全部 8/8 组、192 条请求。test 150 曾因任务重启及目录迁移失败；修复路径后，\n按原顺序复用 489 次已保存的逐条 FP16 评审（包括 null），并补齐其余 280 次调用。\n冻结评分器、模型版本及解析逻辑未改变；恢复来源与哈希保存在评分配置和 manifest 中。")
    status_path = ROOT / "status/plan_test_b150.json"
    status = json.loads(status_path.read_text())
    status.update(state="complete", stage="complete", job_id="1594426", generated_requests=32)
    status.pop("error", None)
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    files = [PROJECT / name for name in ("README.md", "ANALYSIS_GUIDE.md", "COMPARISON.md")]
    files += [ROOT / name for name in (
        "REPORT.md", "summary.json", "results.csv", "manifest.json", "jobs.json",
        "scores/plan_test_b150.scores.json", "score_resume_test150.py", "resume_test150.sh", "publish_completed.py")]
    git("add", "--", *(str(path.relative_to(REPO)) for path in files))
    print(git("commit", "-m", "Complete M3 test-150 scoring and publish all eight V2 evaluations"), flush=True)
    print(git("push", "origin", "main"), flush=True)
    print("PUBLISHED " + git("rev-parse", "HEAD"), flush=True)


if __name__ == "__main__":
    main()
