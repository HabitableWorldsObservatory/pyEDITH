"""
Verification & Validation Report generator.

Reads the machine-readable evidence produced by pytest
(test_results.xml and coverage.xml) and builds a PDF report with:
  - a summary / TLDR box
  - a clickable table of contents
  - separate Verification and Validation sections
  - a code-coverage section
  - plain-English blurbs for non-developers

Usage (from the project root):
  python evidence/generate_report.py \
      --project pyEDITH --version v2.0.0 \
      --commit $(git rev-parse --short HEAD) \
      --tests evidence/test_results.xml \
      --coverage evidence/coverage.xml \
      --out evidence/vv_report.pdf
"""

import argparse
import os
from datetime import datetime, timezone
import xml.etree.ElementTree as ET

from fpdf import FPDF

# --- Colours (RGB) --------------------------------------------------------
NASA_BLUE = (11, 61, 145)
PASS_GREEN = (23, 138, 23)
FAIL_RED = (192, 57, 43)
GREY = (150, 150, 150)


# ---------------------------------------------------------------------------
# Part 1: read the test results file
# ---------------------------------------------------------------------------
def read_test_results(path):
    """Parse the JUnit XML pytest produced, sorting tests into V&V buckets."""
    if not path or not os.path.exists(path):
        # Allow a demo PDF to be built with no evidence present.
        return {
            "tests_total": 0,
            "tests_passed": 0,
            "tests_failed": 0,
            "tests_skipped": 0,
            "failed_tests": [],
            "verification_tests": [],
            "validation_tests": [],
            "uncategorised_tests": [],
        }

    tree = ET.parse(path)
    root = tree.getroot()
    suites = root.findall(".//testsuite") or [root]

    total = failed = skipped = 0
    failed_tests = []
    verification, validation, uncategorised = [], [], []

    for suite in suites:
        total += int(suite.get("tests", 0))
        failed += int(suite.get("failures", 0)) + int(suite.get("errors", 0))
        skipped += int(suite.get("skipped", 0))

        for case in suite.findall("testcase"):
            name = f"{case.get('classname', '')}::{case.get('name', '')}"

            failure = case.find("failure")
            error = case.find("error")
            skip = case.find("skipped")

            if failure is not None or error is not None:
                problem = failure if failure is not None else error
                status = "FAIL"
                message = problem.get("message") or (problem.text or "").strip()
                failed_tests.append({"name": name, "message": message[:300]})
            elif skip is not None:
                status = "SKIP"
            else:
                status = "PASS"

            record = {"name": name, "status": status, "duration": case.get("time", "")}

            category = _categorise(case, name)
            if category == "verification":
                verification.append(record)
            elif category == "validation":
                validation.append(record)
            else:
                uncategorised.append(record)

    passed = total - failed - skipped
    return {
        "tests_total": total,
        "tests_passed": passed,
        "tests_failed": failed,
        "tests_skipped": skipped,
        "failed_tests": failed_tests,
        "verification_tests": verification,
        "validation_tests": validation,
        "uncategorised_tests": uncategorised,
    }


def _categorise(case, name):
    """
    Decide whether a test is verification, validation, or neither.

    Strategy 1: a pytest marker recorded as an XML <property>.
    Strategy 2 (fallback): the folder / test name.
      -> TUNE THE STRINGS BELOW to match your real layout.
    """
    props = case.find("properties")
    if props is not None:
        for p in props.findall("property"):
            value = (p.get("value") or "").lower()
            if "validation" in value:
                return "validation"
            if "verification" in value:
                return "verification"

    lowered = name.lower()
    # Your existing folder of validation tests:
    if "validation" in lowered:  # e.g. validation_tests_battery
        return "validation"
    if "verification" in lowered or "trend" in lowered or "unit" in lowered:
        return "verification"

    return "uncategorised"


# ---------------------------------------------------------------------------
# Part 2: read the coverage file
# ---------------------------------------------------------------------------
def read_coverage(path):
    """Parse the Cobertura coverage XML pytest-cov writes."""
    if not path or not os.path.exists(path):
        return {"coverage_percent": "n/a", "coverage_by_module": []}

    tree = ET.parse(path)
    root = tree.getroot()
    overall = float(root.get("branch-rate", 0.0)) * 100

    modules = []
    for cls in root.findall(".//class"):
        name = cls.get("filename", cls.get("name", "?"))
        rate = float(cls.get("branch-rate", 0.0)) * 100
        modules.append({"name": name, "percent": round(rate, 1)})
    modules.sort(key=lambda m: m["percent"])  # worst first

    return {"coverage_percent": round(overall, 1), "coverage_by_module": modules}


# ---------------------------------------------------------------------------
# Part 3: build the PDF
# ---------------------------------------------------------------------------
class ReportPDF(FPDF):
    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", size=8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def _heading(pdf, text, link=None):
    if link is not None:
        pdf.set_link(link)  # this link now points HERE
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(*NASA_BLUE)
    pdf.cell(0, 10, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)


def _blurb(pdf, text):
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(90, 90, 90)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 5, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(1)


def _test_table(pdf, tests):
    if not tests:
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 6, "(No tests in this category.)", new_x="LMARGIN", new_y="NEXT")
        return
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(140, 7, "Test", border=1)
    pdf.cell(20, 7, "Result", border=1)
    pdf.cell(20, 7, "Time (s)", border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", size=8)
    for t in tests:
        colour = (
            PASS_GREEN
            if t["status"] == "PASS"
            else FAIL_RED if t["status"] == "FAIL" else GREY
        )
        pdf.set_text_color(0, 0, 0)
        pdf.cell(140, 6, t["name"][:95], border=1)
        pdf.set_text_color(*colour)
        pdf.cell(20, 6, t["status"], border=1)
        pdf.set_text_color(0, 0, 0)
        try:
            dur = f"{float(t['duration']):.3f}"
        except (ValueError, TypeError):
            dur = ""
        pdf.cell(20, 6, dur, border=1, new_x="LMARGIN", new_y="NEXT")


def build_pdf(facts, out_path):
    pdf = ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # Create one clickable-link id per section up front.
    links = {
        "summary": pdf.add_link(),
        "verification": pdf.add_link(),
        "validation": pdf.add_link(),
        "coverage": pdf.add_link(),
        "uncategorised": pdf.add_link(),
    }

    # --- Title ---
    pdf.set_font("Helvetica", "B", 20)
    pdf.set_text_color(*NASA_BLUE)
    pdf.cell(0, 12, "Verification & Validation Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)

    # --- Summary box (TLDR) ---
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 7, f"Software:  {facts['project_name']}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(
        0,
        7,
        f"Release:   {facts['version']}  (commit {facts['commit']})",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.cell(0, 7, f"Generated: {facts['generated_at']}", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 12)
    if facts["all_passed"]:
        pdf.set_text_color(*PASS_GREEN)
        pdf.cell(0, 9, "Overall verdict: PASS", new_x="LMARGIN", new_y="NEXT")
    else:
        pdf.set_text_color(*FAIL_RED)
        pdf.cell(0, 9, "Overall verdict: FAIL", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    # --- Table of Contents (clickable) ---
    _heading(pdf, "Table of Contents")
    pdf.set_font("Helvetica", size=11)
    pdf.set_text_color(*NASA_BLUE)
    toc_entries = [
        ("1.  Summary", links["summary"]),
        ("2.  Verification  (did we build the thing right?)", links["verification"]),
        ("3.  Validation    (did we build the right thing?)", links["validation"]),
        ("4.  Code Coverage", links["coverage"]),
    ]
    if facts["uncategorised_tests"]:
        toc_entries.append(("5.  Uncategorised tests", links["uncategorised"]))
    for text, link in toc_entries:
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 7, text, new_x="LMARGIN", new_y="NEXT", link=link)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)
    # --- Section 1: Summary ---
    _heading(pdf, "1. Summary", link=links["summary"])
    _blurb(
        pdf,
        "This section gives the headline result: how many tests ran, "
        "how many passed, and the overall pass/fail verdict for this "
        "release.",
    )
    pdf.set_font("Helvetica", size=11)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        0,
        7,
        f"{facts['tests_passed']} passed, {facts['tests_failed']} failed, "
        f"{facts['tests_skipped']} skipped (out of {facts['tests_total']}).",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    if facts["failed_tests"]:
        pdf.ln(1)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "Failures:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=9)
        for t in facts["failed_tests"]:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                0, 6, f"- {t['name']}: {t['message']}", new_x="LMARGIN", new_y="NEXT"
            )
    pdf.ln(4)

    # --- Section 2: Verification ---
    _heading(pdf, "2. Verification", link=links["verification"])
    _blurb(
        pdf,
        'Verification answers the question: "Did we build the thing right?" '
        "These tests check that the code behaves correctly on its own terms - "
        "that the logic and mathematics are internally consistent. This "
        "includes unit tests (checking individual pieces of code) and trend "
        "tests (checking that quantities scale as physics demands, e.g. that "
        "energy scales with mass). A passing result here means the machinery "
        "is sound; it does NOT by itself prove the answers match reality - "
        "that is what Validation (Section 3) addresses.",
    )
    _test_table(pdf, facts["verification_tests"])
    pdf.ln(4)

    # --- Section 3: Validation ---
    _heading(pdf, "3. Validation", link=links["validation"])
    _blurb(
        pdf,
        'Validation answers the question: "Did we build the right thing?" '
        "These tests check that the code produces answers that are actually "
        'true about the world. This includes "golden" regression tests '
        "(comparing results against known-correct reference values so we catch "
        "any unintended change) and cross-checks against other codes or "
        "instruments. A passing result here means the code's outputs agree "
        "with trusted external truth.",
    )
    _test_table(pdf, facts["validation_tests"])
    pdf.ln(4)

    # --- Section 4: Code Coverage ---
    _heading(pdf, "4. Code Coverage", link=links["coverage"])
    _blurb(
        pdf,
        "Code coverage measures how much of the software was actually "
        'exercised by the tests above. "Branch" coverage is a strict '
        "measure: for every decision point (every 'if'), it checks that both "
        "the true and false paths were tested. A high percentage means little "
        "of the code went unchecked; untested code is where hidden bugs lurk.",
    )
    pdf.set_font("Helvetica", size=11)
    pdf.set_x(pdf.l_margin)
    pdf.cell(
        0,
        7,
        f"Overall branch coverage: {facts['coverage_percent']}%",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(2)
    if facts["coverage_by_module"]:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(140, 7, "Module", border=1)
        pdf.cell(30, 7, "Coverage", border=1, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", size=9)
        for m in facts["coverage_by_module"]:
            pdf.cell(140, 6, str(m["name"])[:80], border=1)
            pdf.cell(30, 6, f"{m['percent']}%", border=1, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # --- Section 5: Uncategorised (only if there are any) ---
    if facts["uncategorised_tests"]:
        _heading(pdf, "5. Uncategorised Tests", link=links["uncategorised"])
        _blurb(
            pdf,
            "These tests have not yet been labelled as Verification or "
            "Validation. To sort them, mark each test with "
            "@pytest.mark.verification or @pytest.mark.validation (or move it "
            "into the appropriate test folder). They are listed here so none "
            "is overlooked.",
        )
        _test_table(pdf, facts["uncategorised_tests"])

    pdf.output(out_path)
    print(f"Wrote report to {out_path}")


# ---------------------------------------------------------------------------
# Glue
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--tests", required=True)
    parser.add_argument("--coverage", default=None)
    parser.add_argument("--out", default="vv_report.pdf")
    args = parser.parse_args()

    facts = {
        "project_name": args.project,
        "version": args.version,
        "commit": args.commit,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    facts.update(read_test_results(args.tests))
    facts.update(read_coverage(args.coverage))
    facts["all_passed"] = facts["tests_failed"] == 0

    build_pdf(facts, out_path=args.out)


if __name__ == "__main__":
    main()
