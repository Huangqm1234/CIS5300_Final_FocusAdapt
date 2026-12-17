import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.table import Table, TableStyleInfo


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/evaluation_audit/1_7b_dev_codex/human_review"
DEST = BASE / "review_result"
LABELS = ("ENTAILED", "CONTRADICTED", "NOT_ESTABLISHED", "AMBIGUOUS")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def style_sheet(sheet, widths, table_name, judgment_column=None):
    sheet.freeze_panes = "A2"
    sheet.sheet_view.showGridLines = False
    sheet.sheet_view.zoomScale = 80
    sheet.auto_filter.ref = sheet.dimensions
    table = Table(displayName=table_name, ref=sheet.dimensions)
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
    sheet.add_table(table)
    for col, width in enumerate(widths, 1):
        sheet.column_dimensions[openpyxl.utils.get_column_letter(col)].width = width
    for row in sheet:
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
            cell.font = Font(name="Calibri", size=11)
            if isinstance(cell.value, str):
                cell.data_type = "s"
        if row[0].row > 1:

            lines = max(sum(max(1, (sum(2 if ord(c) > 127 else 1 for c in line) + int(width) - 4) // (int(width) - 3))
                            for line in str(cell.value or "").split("\n"))
                        for cell, width in zip(row, widths))
            sheet.row_dimensions[row[0].row].height = min(409, max(60, lines * 16 + 12))
    for cell in sheet[1]:
        cell.fill = PatternFill("solid", fgColor="17365D")
        cell.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    sheet.row_dimensions[1].height = 30
    if judgment_column:
        validation = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=False)
        validation.showDropDown = False
        validation.showErrorMessage = True
        validation.errorStyle = "stop"
        sheet.add_data_validation(validation)
        validation.add(f"{judgment_column}2:{judgment_column}{sheet.max_row}")


def main():
    files = [DEST / "human_review_中文(1).xlsx", DEST / "human_review_中文1xlsx.xlsx"]
    queue_path = BASE.parent / "human_review_queue.csv"
    mapping_path = BASE / "audit_key_row_mapping.csv"
    authored_path = DEST / "adjudication_authored.jsonl"
    inputs = files + [queue_path, mapping_path, authored_path, BASE / "human_review.xlsx"]
    input_hashes = {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    sheets = [openpyxl.load_workbook(p).active for p in files]
    original = openpyxl.load_workbook(BASE / "human_review.xlsx").active
    queue, mapping = csv_rows(queue_path), csv_rows(mapping_path)
    decisions = [json.loads(line) for line in authored_path.read_text(encoding="utf-8").splitlines()]
    adjudications = {d["excel_row"]: d for d in decisions}
    assert len(queue) == len(mapping) == 60
    assert len({r["audit_key"] for r in queue}) == 60
    assert all(s.max_row == 61 and s.max_column == 3 for s in sheets)
    assert len(adjudications) == len(decisions) == 38

    merged = []
    disagreement_rows = set()
    for excel_row, (source, key_row) in enumerate(zip(queue, mapping), 2):
        assert key_row == {"excel_row": str(excel_row), "audit_key": source["audit_key"]}
        assert original.cell(excel_row, 1).value == source["claim"]
        assert (original.cell(excel_row, 2).value or "") == source["section_text"]
        assert all(sheets[0].cell(excel_row, c).value == sheets[1].cell(excel_row, c).value for c in (1, 2))
        labels = [s.cell(excel_row, 3).value for s in sheets]
        assert all(label in LABELS for label in labels)
        if labels[0] == labels[1]:
            assert excel_row not in adjudications
            result = {"label": labels[0], "confidence": None, "reason_zh": "按用户要求保留两份输入的一致判断；未另行进行 AI 裁决。", "evidence_quotes": []}
            provenance, selected = "input_agreement", "A+B"
        else:
            disagreement_rows.add(excel_row)
            result = adjudications[excel_row]
            assert result["label"] in labels
            assert result["confidence"] in ("high", "medium", "low")
            assert result["reason_zh"] and result["evidence_quotes"]
            assert all(quote and quote in source["section_text"] for quote in result["evidence_quotes"])
            provenance = "AI_adjudication"
            selected = "A" if result["label"] == labels[0] else "B"
        merged.append({"excel_row": excel_row, "audit_key": source["audit_key"],
                       "claim": source["claim"], "section_text": source["section_text"],
                       "claim_zh_submitted": sheets[0].cell(excel_row, 1).value,
                       "section_text_zh_submitted": sheets[0].cell(excel_row, 2).value,
                       "input_A_judgment": labels[0], "input_B_judgment": labels[1],
                       "final_judgment": result["label"], "decision_source": provenance,
                       "selected_input": selected, "ai_confidence": result["confidence"],
                       "reason_zh": result["reason_zh"], "evidence_quotes": result["evidence_quotes"]})
    assert disagreement_rows == set(adjudications)

    workbook = openpyxl.Workbook()
    english = workbook.active
    english.title = "Merged Review"
    chinese = workbook.create_sheet("中文合并")
    trace = workbook.create_sheet("判定来源与理由")
    english.append(["Gold Fact", "Generated Section", "Final Judgment"])
    chinese.append(["参考事实", "生成段落", "最终判断"])
    trace.append(["Excel 行号", "输入 A", "输入 B", "最终判断", "判定来源", "采纳输入", "AI 信心", "理由", "英文原文证据"])
    for r in merged:
        english.append([r["claim"], r["section_text"], r["final_judgment"]])
        chinese.append([r["claim_zh_submitted"], r["section_text_zh_submitted"], r["final_judgment"]])
        trace.append([r["excel_row"], r["input_A_judgment"], r["input_B_judgment"], r["final_judgment"],
                      r["decision_source"], r["selected_input"], r["ai_confidence"], r["reason_zh"], "\n\n".join(r["evidence_quotes"])])
    style_sheet(english, [54, 105, 24], "MergedReview", "C")
    style_sheet(chinese, [54, 105, 24], "ChineseReview", "C")
    style_sheet(trace, [12, 24, 24, 24, 23, 14, 12, 90, 95], "DecisionProvenance")
    workbook.save(DEST / "merged_review.xlsx")
    (DEST / "merged_review.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged), encoding="utf-8")
    with (DEST / "merged_judgments.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["excel_row", "audit_key", "input_A_judgment", "input_B_judgment", "final_judgment", "decision_source", "selected_input", "ai_confidence"]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged)

    reopened = openpyxl.load_workbook(DEST / "merged_review.xlsx")
    assert reopened.sheetnames == ["Merged Review", "中文合并", "判定来源与理由"]
    for sheet, fields in ((reopened.worksheets[0], ("claim", "section_text")),
                          (reopened.worksheets[1], ("claim_zh_submitted", "section_text_zh_submitted"))):
        assert (sheet.max_row, sheet.max_column) == (61, 3)
        assert sheet.freeze_panes == "A2" and sheet.auto_filter.ref == "A1:C61"
        for r in merged:
            i = r["excel_row"]
            assert [sheet.cell(i, c).value or "" for c in (1, 2)] == [r[f] for f in fields]
            assert sheet.cell(i, 3).value == r["final_judgment"]
            assert all(sheet.cell(i, c).alignment.wrap_text for c in (1, 2))
        validation = list(sheet.data_validations.dataValidation)
        assert len(validation) == 1 and str(validation[0].sqref) == "C2:C61"
        assert validation[0].type == "list" and validation[0].formula1 == '"' + ",".join(LABELS) + '"'
    assert len(csv_rows(DEST / "merged_judgments.csv")) == 60
    assert [json.loads(line) for line in (DEST / "merged_review.jsonl").read_text(encoding="utf-8").splitlines()] == merged
    assert input_hashes == {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    report = {"status": "COMPLETE", "source_files": {"A": files[0].name, "B": files[1].name},
              "input_sha256": input_hashes, "total_cases": 60, "input_agreement_cases": 22,
              "AI_adjudicated_cases": 38, "remaining_cases": 0,
              "input_counts": {k: dict(Counter(r[f"input_{k}_judgment"] for r in merged)) for k in ("A", "B")},
              "final_counts": dict(Counter(r["final_judgment"] for r in merged)),
              "adjudicated_counts": dict(Counter(r["final_judgment"] for r in merged if r["decision_source"] == "AI_adjudication")),
              "selected_input_on_disagreements": dict(Counter(r["selected_input"] for r in merged if r["decision_source"] == "AI_adjudication")),
              "AI_confidence_counts": dict(Counter(d["confidence"] for d in decisions)),
              "checks": ["60 unique audit keys and source row mapping", "submitted Chinese text identical between files",
                         "38 disagreements covered exactly once by authored decisions", "all AI quotes literal English substrings",
                         "all 22 agreed labels preserved", "full English and Chinese text preserved in reopened XLSX",
                         "all final labels valid and nonempty", "dropdowns, freeze, filters and wrapping verified",
                         "JSONL/CSV round-trip", "all input hashes unchanged"],
              "provenance_note": "A/B identify files, not independently verified reviewer identities. 22 input agreements plus 38 AI adjudications; not 60 pure human ground-truth labels. Historical NLI/Codex label columns in the source queue are not used for merging or choosing labels. This is post-review adjudication, not a new blind audit."}
    write_json(DEST / "merge_validation.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "input_sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
