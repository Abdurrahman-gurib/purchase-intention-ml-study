"""End-to-end tests of the web application in a real browser (Playwright, Chromium)."""
import json
import urllib.error
import urllib.request

from conftest import SHOTS

MODELS = ["Logistic Regression", "Random Forest", "ANN"]


def get_json(url):
    return json.loads(urllib.request.urlopen(url, timeout=20).read())


def post_json(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def images_loaded(page):
    return page.evaluate("() => [...document.images].every(i => i.complete && i.naturalWidth > 0)")


def test_health_reports_database_and_seeded_log(base_url):
    h = get_json(base_url + "/api/health")
    assert h["status"] == "ok"
    assert h["database"] in ("postgresql", "sqlite")
    assert h["experiment_runs"] > 40


def test_overview_shows_dataset_and_three_models(page, base_url):
    page.goto(base_url + "/")
    assert "Overview" in page.title()
    assert page.locator("#dataset-stats .stat").count() == 4
    rows = page.locator("#final-table tbody tr")
    assert rows.count() == 3
    names = [rows.nth(i).locator("td").first.inner_text() for i in range(3)]
    assert names == MODELS
    for i in range(3):                                   # every score is a probability-like number
        for j in range(1, 7):
            assert 0.0 <= float(rows.nth(i).locator("td").nth(j).inner_text()) <= 1.0
    page.wait_for_load_state("networkidle")
    assert images_loaded(page)
    page.screenshot(path=SHOTS / "01_overview.png", full_page=True)


def test_research_questions_page(page, base_url):
    page.goto(base_url + "/research-questions")
    assert page.locator("#rq1-table tbody tr").count() >= 6
    assert page.locator("#rq2-table tbody tr").count() == 12       # 3 models x 4 treatments
    page.wait_for_load_state("networkidle")
    assert images_loaded(page)
    page.screenshot(path=SHOTS / "02_research_questions.png", full_page=True)


def test_experiment_log_filter_and_pagination(page, base_url):
    page.goto(base_url + "/experiments")
    total = int(page.locator("#log-count").inner_text().split()[0])
    assert total > 40
    assert page.locator("#log-table tbody tr").count() == 25
    page.click("#next")
    assert "Page 2" in page.inner_text("body")
    page.select_option("#stage", "RQ2")
    page.select_option("#model", "ANN")
    page.click("#log-filter button[type=submit]")
    filtered = int(page.locator("#log-count").inner_text().split()[0])
    assert 0 < filtered < total
    rows = page.locator("#log-table tbody tr")
    for i in range(rows.count()):
        cells = rows.nth(i).locator("td")
        assert cells.nth(2).inner_text() == "RQ2" and cells.nth(3).inner_text() == "ANN"
    page.screenshot(path=SHOTS / "03_experiment_log.png", full_page=True)


def test_experiment_log_download(page, base_url):
    page.goto(base_url + "/experiments")
    with page.expect_download() as d:
        page.click("text=Download CSV")
    assert d.value.suggested_filename == "experiment_log.csv"


def test_prediction_form_high_intent_and_browsing(page, base_url):
    before = get_json(base_url + "/api/health")["predictions"]
    page.goto(base_url + "/predict")
    page.click("[data-preset=intent]")
    assert page.input_value("#PageValues") == "35"
    page.click("#submit")
    page.wait_for_selector("#result")
    probs = [float(page.locator(f"[data-model='{m}']").inner_text().rstrip("%")) for m in MODELS]
    assert all(0 <= p <= 100 for p in probs)
    assert page.inner_text("#decision") == "Purchase"
    page.screenshot(path=SHOTS / "04_prediction_high_intent.png", full_page=True)

    page.click("[data-preset=browsing]")
    page.click("#submit")
    page.wait_for_selector("#result")
    assert page.inner_text("#decision") == "No purchase"
    low = [float(page.locator(f"[data-model='{m}']").inner_text().rstrip("%")) for m in MODELS]
    assert max(low) < min(probs)                           # every model ranks the browsing session lower
    assert get_json(base_url + "/api/health")["predictions"] == before + 2


def test_prediction_history_reads_back_from_database(page, base_url):
    status, body = post_json(base_url + "/api/predict", {"ProductRelated": 77, "PageValues": 12.5, "Month": "Dec"})
    assert status == 200
    page.goto(base_url + "/predictions")
    first = page.locator("#pred-table tbody tr").first.locator("td")
    assert first.nth(0).inner_text() == str(body["id"])
    assert first.nth(6).inner_text() == "77" and first.nth(8).inner_text() == "Dec"
    page.screenshot(path=SHOTS / "05_prediction_history.png", full_page=True)


def test_api_predict_valid_and_invalid(base_url):
    status, body = post_json(base_url + "/api/predict", {"PageValues": 60, "ProductRelated": 40, "Month": "Nov"})
    assert status == 200
    assert set(body["probabilities"]) == set(MODELS)
    assert body["decision"] in ("Purchase", "No purchase")
    assert body["votes_for_purchase"] == sum(p >= 0.5 for p in body["probabilities"].values())
    status, body = post_json(base_url + "/api/predict", {"Month": "Smarch"})
    assert status == 400 and "Month" in body["error"]
    status, body = post_json(base_url + "/api/predict", {"ProductRelated": "many"})
    assert status == 400 and "ProductRelated" in body["error"]


def test_page_value_raises_purchase_probability(base_url):
    """Sanity check of the models: the strongest feature moves every model in the expected direction."""
    _, low = post_json(base_url + "/api/predict", {"PageValues": 0})
    _, high = post_json(base_url + "/api/predict", {"PageValues": 80})
    for m in MODELS:
        assert high["probabilities"][m] > low["probabilities"][m]


def test_unknown_figure_is_404(base_url):
    try:
        urllib.request.urlopen(base_url + "/figures/does_not_exist.png")
        assert False
    except urllib.error.HTTPError as e:
        assert e.code == 404


def test_mobile_layout_has_no_horizontal_scroll(browser, base_url):
    ctx = browser.new_context(viewport={"width": 390, "height": 800})
    p = ctx.new_page()
    for path in ("/", "/research-questions", "/experiments", "/predict", "/predictions"):
        p.goto(base_url + path)
        assert p.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth + 1"), path
    p.screenshot(path=SHOTS / "06_mobile_predict.png")
    ctx.close()


def chart_ready(page, canvas_id):
    return page.evaluate("id => !!(window.Chart && Chart.getChart(id) && Chart.getChart(id).data.datasets.length)", canvas_id)


def test_overview_has_introduction_guide_and_interactive_chart(page, base_url):
    page.goto(base_url + "/")
    assert "Purpose of the study" in page.inner_text("#purpose")
    assert page.locator("#site-guide a").count() == 4
    assert page.locator("#key-findings li").count() >= 4
    page.wait_for_function("() => window.Chart && Chart.getChart('metric-chart')")
    assert page.evaluate("() => Chart.getChart('metric-chart').data.datasets.map(d => d.label)") == MODELS
    page.click("#site-guide a.accent")                      # the guide leads to the session explorer
    assert page.url.endswith("/explore")


def test_data_page_explains_dataset_with_charts(page, base_url):
    page.goto(base_url + "/data")
    assert page.locator("#feature-table tbody tr").count() == 4
    assert page.locator("#numeric-table tbody tr").count() == 10
    page.wait_for_function("() => window.Chart && Chart.getChart('balance-chart')")
    counts = page.evaluate("() => Chart.getChart('balance-chart').data.datasets[0].data")
    assert sum(counts) == 12205 and counts[1] == 1908
    page.wait_for_load_state("networkidle")
    assert images_loaded(page)
    page.screenshot(path=SHOTS / "07_data.png", full_page=True)


def test_models_page_shows_tuning_and_importance(page, base_url):
    page.goto(base_url + "/models")
    assert page.locator("#model-table tbody tr").count() == 3
    assert page.locator(".tuning-table").count() == 3
    assert page.locator(".tuning-table tbody tr").count() == 32          # 8 + 12 + 12 configurations
    page.wait_for_function("() => window.Chart && Chart.getChart('tuning-chart') && Chart.getChart('importance-chart')")
    assert page.evaluate("() => Chart.getChart('importance-chart').data.labels[0]") == "PageValues"
    page.screenshot(path=SHOTS / "08_models.png", full_page=True)


def test_research_question_charts_are_interactive(page, base_url):
    page.goto(base_url + "/research-questions")
    page.wait_for_function("() => window.Chart && Chart.getChart('rq1-chart') && Chart.getChart('rq2-chart')")
    f1 = page.evaluate("() => Chart.getChart('rq1-chart').data.datasets[0].data.map(p => p.y)")
    page.click("[data-rq1=t]")
    seconds = page.evaluate("() => Chart.getChart('rq1-chart').data.datasets[0].data.map(p => p.y)")
    assert f1 != seconds and len(f1) == 6
    before = page.evaluate("() => Chart.getChart('rq2-chart').data.datasets[0].data")
    page.click("[data-rq2=recall]")
    after = page.evaluate("() => Chart.getChart('rq2-chart').data.datasets[0].data")
    assert before != after
    assert page.evaluate("() => Chart.getChart('rq2-chart').options.scales.y.title.text") == "Recall"


def test_prediction_result_has_chart_and_instructions(page, base_url):
    page.goto(base_url + "/predict?preset=engaged")
    assert page.locator("#how-to li").count() == 3
    page.click("#submit")
    page.wait_for_selector("#result")
    page.wait_for_function("() => window.Chart && Chart.getChart('result-chart')")
    values = page.evaluate("() => Chart.getChart('result-chart').data.datasets[0].data")
    assert len(values) == 3 and all(0 <= v <= 1 for v in values)
    page.screenshot(path=SHOTS / "09_prediction_chart.png", full_page=True)


def test_explorer_loads_a_real_test_session(page, base_url):
    page.goto(base_url + "/explore")
    page.wait_for_function("() => window.exploreReady && window.Chart && Chart.getChart('explore-chart') && Chart.getChart('explore-chart').data.datasets.length === 3")
    assert page.locator("#x-session option").count() > 50
    assert page.inner_text("#s-actual") == "Purchase"
    assert page.inner_text("#s-lr").endswith("%")
    assert page.locator("#x-inputs tbody tr").count() >= 8
    assert "Majority decision" in page.inner_text("#x-verdict")
    page.screenshot(path=SHOTS / "10_explorer.png", full_page=True)


def test_explorer_controls_change_the_chart(page, base_url):
    page.goto(base_url + "/explore")
    ready = "() => window.Chart && Chart.getChart('explore-chart') && Chart.getChart('explore-chart').data.datasets.length > 0"
    page.wait_for_function(ready)
    title = "() => Chart.getChart('explore-chart').options.scales.x.title.text"
    first = page.evaluate(title)
    page.select_option("#x-model", "Random Forest")
    assert page.evaluate("() => Chart.getChart('explore-chart').data.datasets.map(d => d.label)") == ["Random Forest"]
    page.select_option("#x-feature", "ExitRates")
    page.wait_for_function("(t) => Chart.getChart('explore-chart').options.scales.x.title.text !== t", arg=first)
    page.check("input[name=x-label][value='0']")
    page.wait_for_function("() => document.getElementById('s-actual').textContent === 'No purchase'")
    page.evaluate("() => { const s = document.getElementById('x-threshold'); s.value = s.min; s.dispatchEvent(new Event('input')); }")
    low = page.get_attribute("#x-verdict", "data-flagged")
    page.evaluate("() => { const s = document.getElementById('x-threshold'); s.value = s.max; s.dispatchEvent(new Event('input')); }")
    high = page.get_attribute("#x-verdict", "data-flagged")
    assert page.inner_text("#x-threshold-value") == "0.90"
    rf = float(page.inner_text("#s-rf").rstrip("%")) / 100
    assert low == ("1" if rf >= 0.1 else "0") and high == ("1" if rf >= 0.9 else "0")


def test_explorer_api_validates_and_is_consistent(base_url):
    ids = get_json(base_url + "/api/test-sessions?label=1")["ids"]
    d = get_json(base_url + f"/api/explore?id={ids[0]}&feature=PageValues")
    assert d["actual"] == 1 and set(d["curve"]) == set(MODELS)
    assert all(len(v) == len(d["x"]) and all(0 <= p <= 1 for p in v) for v in d["curve"].values())
    for bad in ("/api/explore?id=999999&feature=PageValues", f"/api/explore?id={ids[0]}&feature=Nope"):
        try:
            urllib.request.urlopen(base_url + bad, timeout=20)
            raise AssertionError("expected 400")
        except urllib.error.HTTPError as e:
            assert e.code == 400
