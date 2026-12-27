"""
eval/svg_charts.py: standalone SVG line charts for the learning guide.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_svg_charts.py
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

from research.llm_lab.eval import svg_charts as sc

NS = {"s": "http://www.w3.org/2000/svg"}


def chart(**kw) -> ET.Element:
    series = kw.pop("series", [sc.Series("train", [(0, 8.0), (10, 6.0), (20, 5.0)]),
                               sc.Series("dev", [(0, 8.1), (20, 5.05)], slot=2)])
    return ET.fromstring(sc.line_chart(series, title="Loss", x_label="update", y_label="nats", **kw))


def test_nice_ticks_are_round_and_cover_the_range():
    assert sc.nice_ticks(0, 8.3) == [0, 2, 4, 6, 8]
    assert sc.nice_ticks(0.92, 1.07) == [0.95, 1.0, 1.05]
    assert sc.nice_ticks(3, 3) == [3]


def test_one_path_per_series_a_legend_for_two_and_a_title():
    root = chart(refs=[sc.Ref("n-gram", 5.5)])
    assert len(root.findall(".//s:path[@class='line series']", NS)) == 2
    texts = [t.text for t in root.findall(".//s:text", NS)]
    assert "Loss" in texts and "n-gram" in texts and texts.count("train") == 2 and texts.count("dev") == 2   # legend + end
    assert root.find("s:title", NS).text == "Loss" and root.get("role") == "img"
    assert len(root.findall(".//s:line[@class='ref']", NS)) == 1


def test_a_single_series_has_no_legend():
    root = chart(series=[sc.Series("lr", [(0, 1e-5), (99, 1e-3), (3354, 1e-4)])])
    assert [t.text for t in root.findall(".//s:text", NS)].count("lr") == 1          # the end label only


def test_scales_put_the_extremes_on_the_plot_edges():
    fr = sc.Frame(0, 10, 2, 4, width=200, height=100)
    assert fr.px(0) == fr.left and fr.px(10) == 200 - fr.right
    assert fr.py(2) == 100 - fr.bottom and fr.py(4) == fr.top
    log = sc.Frame(0, 1, 1e-5, 1e-3, width=200, height=100, log_y=True)
    assert abs(log.py(1e-4) - (log.py(1e-5) + log.py(1e-3)) / 2) < 1e-9             # a decade is a fixed height


def test_end_labels_never_overlap():
    placed = sc.spread([[100, 0, "a"], [104, 0, "b"], [50, 0, "c"]])
    ys = [row[0] for row in placed]
    assert [row[2] for row in placed] == ["c", "a", "b"] and all(b - a >= 14 for a, b in zip(ys, ys[1:]))


def test_dark_mode_and_hover_titles_are_in_the_file():
    svg = sc.line_chart([sc.Series("x", [(i, i * i) for i in range(500)])], title="T", x_label="a", y_label="b")
    assert "prefers-color-scheme: dark" in svg and sc.DARK["s1"] in svg
    root = ET.fromstring(svg)
    hits = root.findall(".//s:circle[@class='hit']", NS)
    assert 0 < len(hits) <= sc.MAX_HOVER_POINTS + 1 and hits[-1].find("s:title", NS).text.endswith("at 499")
