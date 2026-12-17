"""Tests for site/ (project page and the PDF printed from it): its numbers come from committed tables."""
from __future__ import annotations

import hashlib
import re

import pandas as pd
import pytest
from bs4 import BeautifulSoup

from src import config

SITE = config.ROOT / "site"
PDF = config.ROOT / "reports" / "summary.pdf"
STAMP = config.ROOT / "reports" / "summary.sources.sha256"
WORKFLOW = config.ROOT / ".github" / "workflows" / "pages.yml"
DIRECTION = {"A": "B->A", "B": "A->B"}
MODELS = ("imported", "pooled", "local")
AXIS = (0.70, 0.90, 6.0, 94.0)  # chart axis: AUROC range -> x range in % of the SVG width


@pytest.fixture(scope="module")
def page():
    return BeautifulSoup((SITE / "index.html").read_text(encoding="utf-8"), "html.parser")


@pytest.fixture(scope="module")
def tab():
    return pd.read_csv(config.SUMMARY_DIR / "summary_results.csv")


def _row(tab, hospital, metric, quantity):
    r = tab[(tab.direction == DIRECTION[hospital]) & (tab.metric == metric) & (tab.quantity == quantity)]
    assert len(r) == 1, (hospital, metric, quantity)
    return r.iloc[0]


def _num(v, digits, signed=False):
    return f"{v:{'+' if signed else ''}.{digits}f}".replace("-", "−")


def _with_ci(r, digits, scale=1.0, signed=False):
    low, high = (_num(x * scale, digits) for x in (r.ci_low, r.ci_high))
    return f"{_num(r.value * scale, digits, signed)} [{low}, {high}]"


def _norm(text):
    return re.sub(r"\s+", " ", text).strip()


def _keyed(page, key):
    """Text of every element that shows the number `key` (at least one)."""
    found = [_norm(e.get_text()) for e in page.select(f'[data-key="{key}"]')]
    assert found, key
    return found


def _readme():
    text = (config.ROOT / "README.md").read_text(encoding="utf-8")
    return _norm(re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text).replace("**", "").replace("*", ""))


@pytest.mark.parametrize("hospital", ["A", "B"])
@pytest.mark.parametrize("model", MODELS)
def test_auroc_values_and_chart_positions(page, tab, hospital, model):
    r = _row(tab, hospital, "auroc", model)
    key = f"{hospital}.auroc.{model}"
    texts = _keyed(page, key)
    assert len(texts) == 2 and all(_with_ci(r, 3) in t for t in texts), texts  # chart and table

    lo, hi, x0, x1 = AXIS
    want = [x0 + (v - lo) / (hi - lo) * (x1 - x0) for v in (r.ci_low, r.ci_high, r.value)]
    g = page.select_one(f'svg g[data-key="{key}"]')
    line, dot = g.select_one("line"), g.select_one("circle")
    got = [float(v.rstrip("%")) for v in (line["x1"], line["x2"], dot["cx"])]
    assert got == pytest.approx(want, abs=0.01)


def test_chart_axis_matches_the_scale_used_for_the_marks(page):
    lo, hi, x0, x1 = AXIS
    assert page.select_one(".axis-start").get_text() == f"{lo:.2f}"
    for svg in page.select("svg"):
        ticks = svg.select(".ticks text")
        assert len(ticks) >= 2
        for t in ticks:
            want = x0 + (float(t.get_text()) - lo) / (hi - lo) * (x1 - x0)
            assert float(t["x"].rstrip("%")) == pytest.approx(want, abs=0.01)


@pytest.mark.parametrize("hospital", ["A", "B"])
@pytest.mark.parametrize("metric,scale", [("patient_sensitivity", 100.0), ("false_alarm_patient_pct", 1.0)])
def test_patient_percentages_and_differences(page, tab, hospital, metric, scale):
    for model in ("imported", "pooled"):
        r = _row(tab, hospital, metric, model)
        assert _keyed(page, f"{hospital}.{metric}.{model}") == [_num(r.value * scale, 1) + "%"]
    r = _row(tab, hospital, metric, "pooled - imported")
    assert _keyed(page, f"{hospital}.{metric}.change") == [_with_ci(r, 1, scale, signed=True)]


def test_patient_counts_in_the_text(page, tab):
    def count(hospital, metric):
        r = _row(tab, hospital, metric, "pooled - imported")
        return round(r.value), int(r.n_group)

    b_caught, b_alert = count("B", "septic_patients_detected"), count("B", "nonseptic_patients_alerted")
    a_caught, a_alert = count("A", "septic_patients_detected"), count("A", "nonseptic_patients_alerted")
    text = _norm(page.get_text())
    for want in (
        f"catches {b_caught[0]} more of the {b_caught[1]} septic",
        f"alerts on {b_alert[0]} more of the {b_alert[1]:,} non-septic",
        f"catches {-a_caught[0]} fewer of the {a_caught[1]} septic",
        f"alerts on {-a_alert[0]} fewer of the {a_alert[1]:,} non-septic",
    ):
        assert want in text


def test_threshold_result_matches_the_phase4_table(page):
    r = pd.read_csv(config.ROOT / "results" / "phase4" / "tables" / "rq3_results.csv")
    r = r[(r.tier == "headline") & (r.arm == "threshold") & (r.metric == "utility")]
    for hospital, direction in DIRECTION.items():
        row = r[r.direction == direction]
        assert len(row) == 1
        row = row.iloc[0].rename({"low": "ci_low", "high": "ci_high"})
        assert _keyed(page, f"{hospital}.threshold.utility") == [_with_ci(row, 3, signed=True)]


def test_no_number_or_key_sentence_differs_from_the_readme(page):
    """Any number on the page that the README does not contain is a new claim or a typo."""
    soup = BeautifulSoup(str(page), "html.parser")
    for e in soup.select(".ticks, .axis-start, .contact"):  # axis labels; email and repo address
        e.decompose()
    readme = _readme()
    number = r"[+−]?\d+(?:,\d{3})*(?:\.\d+)?%?"
    known = set(re.findall(number, readme))
    text = _norm(soup.body.get_text(" "))
    missing = sorted({n for n in re.findall(number, text) if n not in known and n.lstrip("+−") not in known})
    assert not missing, missing
    assert _norm(page.select_one(".answer").get_text()) in readme
    for li in page.select(".plain li"):
        assert _norm(li.get_text()) in readme


def test_page_loads_nothing_from_other_sites(page):
    assert not page.select("script, iframe, object, embed, style")
    loaded = [e.get("src") for e in page.select("[src]")]
    loaded += [e["href"] for e in page.select("link[rel=stylesheet], link[rel=icon]")]
    assert loaded and all(not re.match(r"(https?:)?//", u) for u in loaded), loaded
    css = (SITE / "style.css").read_text(encoding="utf-8")
    assert "@import" not in css and "url(" not in css


def test_head_and_links(page):
    assert page.html["lang"] == "en"
    assert page.title.get_text() and page.select_one("meta[name=viewport]")
    assert 50 <= len(page.select_one("meta[name=description]")["content"]) <= 200
    for prop in ("og:title", "og:description", "og:type", "og:url", "og:image", "og:image:alt"):
        assert page.select_one(f'meta[property="{prop}"]')["content"], prop
    assert page.select_one("meta[name='twitter:card']")
    image = page.select_one('meta[property="og:image"]')["content"]
    assert image.startswith("https://") and (SITE / image.rsplit("/", 1)[1]).is_file()
    hrefs = {a["href"] for a in page.select("a[href]")}
    assert {"https://github.com/DungLe-304/sepsis-external-validation",
            "https://www.linkedin.com/in/dung-le430/", "summary.pdf"} <= hrefs
    for svg in page.select("svg"):
        assert svg["role"] == "img"
        assert all(page.find(id=i) for i in svg["aria-labelledby"].split())


def test_pdf_was_printed_from_the_current_page():
    """scripts/print_summary.sh records the page it printed; a later edit needs a new print."""
    assert PDF.read_bytes().startswith(b"%PDF")
    recorded = dict(reversed(line.split()) for line in STAMP.read_text().splitlines())
    assert set(recorded) == {"site/index.html", "site/style.css", "reports/summary.pdf"}
    for name, digest in recorded.items():
        now = hashlib.sha256((config.ROOT / name).read_bytes()).hexdigest()
        assert now == digest, f"{name} changed: run scripts/print_summary.sh"


def test_pdf_is_one_us_letter_page():
    pdf = PDF.read_bytes()
    assert len(re.findall(rb"/Type\s*/Page\b", pdf)) == 1
    assert re.findall(rb"/MediaBox\s*\[([^\]]*)\]", pdf) == [b"0 0 612 792"]


def test_workflow_publishes_only_the_site_and_the_pdf():
    text = WORKFLOW.read_text(encoding="utf-8")
    copies = re.findall(r"^\s*(cp .+)$", text, flags=re.M)
    assert copies == ["cp -R site/. _site/", "cp reports/summary.pdf _site/summary.pdf"]
    assert re.findall(r"^\s*path: (.+)$", text, flags=re.M) == ["_site"]
