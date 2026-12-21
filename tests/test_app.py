"""Application layer: configuration, weather API failure handling, AI assistant (mocked OpenAI), services and page smoke tests."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest
import requests

from src.ai import assistant as asst
from src.ai.tools import TOOL_MAP, TOOLS, run_tool
from src.data import weather_api as wx
from src.utils import config

# ------------------------------------------------------------------ configuration
def test_defaults_merge_and_diff_roundtrip(tmp_path):
    f = tmp_path / "settings.json"
    s = config.load_settings(f)
    assert s["generator"]["n_days"] == 730 and s["feasibility"]["thresholds"]["recommend_score"] == 68.0
    s["inventory"]["service_level"] = 0.9
    config.save_settings(s, f)
    saved = json.loads(f.read_text())
    assert saved == {"inventory": {"service_level": 0.9}}  # only differences from the defaults are stored
    assert config.load_settings(f)["inventory"]["service_level"] == 0.9
    assert config.load_settings(f)["inventory"]["coverage_days"] == config.DEFAULT_SETTINGS["inventory"]["coverage_days"]


def test_corrupt_settings_file_falls_back_to_defaults(tmp_path):
    f = tmp_path / "settings.json"
    f.write_text("{ not json")
    assert config.load_settings(f) == config._env_overrides(config.deep_merge(config.DEFAULT_SETTINGS, {}))


def test_env_overrides_and_get_setting(monkeypatch):
    monkeypatch.setenv("RAINBIZ_SEED", "123")
    monkeypatch.setenv("RAINBIZ_ALLOW_MODEL_DOWNLOAD", "true")
    s = config.load_settings()
    assert s["generator"]["seed"] == 123 and s["vision"]["allow_model_download"] is True
    assert config.get_setting(s, "feasibility.thresholds.caution_score") == 45.0
    assert config.get_setting(s, "nope.nothing", "dflt") == "dflt"


def test_paths_are_relative_to_project_root():
    assert config.rel(config.PATHS.db_path) == "rainbiz.db"
    assert not config.rel(config.PATHS.images).startswith("/")
    assert config.resolve("dataset/images").is_absolute()


def test_api_key_is_read_from_environment_only(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert config.openai_api_key() is None
    monkeypatch.setenv("OPENAI_API_KEY", "  sk-test-123  ")
    assert config.openai_api_key() == "sk-test-123"
    assert "sk-test-123" not in json.dumps(config.load_settings())


# ------------------------------------------------------------------ weather API
@pytest.fixture()
def wx_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(wx, "_cache_dir", lambda: tmp_path)
    return tmp_path


LOC = wx.WeatherLocation("Test", 23.8, 90.4)


def test_weather_offline_raises_friendly_error(wx_tmp, monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("no network")
    monkeypatch.setattr(wx.requests, "get", boom)
    monkeypatch.setattr(wx.time, "sleep", lambda s: None)
    with pytest.raises(wx.WeatherAPIError, match="Could not reach Open-Meteo"):
        wx.fetch_forecast(LOC)
    ok, msg = wx.check_connection(LOC)
    assert ok is False and "Open-Meteo" in msg


def test_weather_http_errors(wx_tmp, monkeypatch):
    monkeypatch.setattr(wx.requests, "get", lambda *a, **k: NS(status_code=429, json=lambda: {}))
    with pytest.raises(wx.WeatherAPIError, match="rate limit"):
        wx.fetch_forecast(LOC)
    monkeypatch.setattr(wx.requests, "get", lambda *a, **k: NS(status_code=500, json=lambda: {"reason": "boom"}))
    with pytest.raises(wx.WeatherAPIError, match="HTTP 500"):
        wx.fetch_forecast(LOC, days=3)


def test_weather_bad_payload_and_invalid_location(wx_tmp, monkeypatch):
    monkeypatch.setattr(wx.requests, "get", lambda *a, **k: NS(status_code=200, json=lambda: {"unexpected": 1}))
    with pytest.raises(wx.WeatherAPIError, match="daily data"):
        wx.fetch_forecast(LOC, days=2)
    with pytest.raises(wx.WeatherAPIError):
        wx.fetch_forecast(wx.WeatherLocation("bad", 123.0, 0.0))


def test_weather_success_is_parsed_and_cached(wx_tmp, monkeypatch):
    payload = {"daily": {"time": ["2026-12-15", "2026-12-16"], "precipitation_sum": [0.0, 12.5], "temperature_2m_max": [28, 27], "temperature_2m_min": [20, 21],
                         "relative_humidity_2m_mean": [70, 85]}}
    calls = {"n": 0}

    def ok(*a, **k):
        calls["n"] += 1
        return NS(status_code=200, json=lambda: payload)
    monkeypatch.setattr(wx.requests, "get", ok)
    df = wx.fetch_forecast(LOC, days=2, cache_hours=3)
    assert list(df["rainfall_mm"]) == [0.0, 12.5] and df["is_forecast"].eq(1).all() and "Forecast" in df["source"].iloc[0]
    df2 = wx.fetch_forecast(LOC, days=2, cache_hours=3)
    assert calls["n"] == 1 and "cached" in df2["source"].iloc[0]


# ------------------------------------------------------------------ live-context fixtures (skip when the dataset/models were not built)
@pytest.fixture(scope="module")
def ctx():
    from src.pipeline import dataset_ready, models_ready
    if not (dataset_ready() and models_ready()):
        pytest.skip("dataset/models not built (run python scripts/build_all.py)")
    from src.services import AppContext
    return AppContext.load()


def test_tool_schemas_are_valid():
    names = [t.name for t in TOOLS]
    assert len(names) == len(set(names)) >= 15
    for t in TOOLS:
        s = t.schema()
        assert s["type"] == "function" and s["function"]["parameters"]["type"] == "object" and t.description
        json.dumps(s)


def test_all_tools_return_json_and_never_raise(ctx):
    args = {"forecast_demand": {"product_id": "SHP-01", "horizon_days": 7}, "inventory_recommendation": {"product_id": "SHP-01"},
            "supplier_price_analysis": {"product_id": "SHP-01"}, "compare_products": {"product_id_a": "SHP-01", "product_id_b": "CMP-01"},
            "competitor_comparison": {"candidate_ref": "NEW-02"}, "image_similarity": {"candidate_ref": "NEW-02"}, "market_demand_estimate": {"candidate_ref": "NEW-02"},
            "financial_feasibility": {"candidate_ref": "NEW-02"}, "scenario_analysis": {"candidate_ref": "NEW-02"}, "feasibility_assessment": {"candidate_ref": "NEW-02"}}
    for t in TOOLS:
        out = run_tool(ctx, t.name, args.get(t.name, {}))
        json.dumps(out)
        assert "error" not in out, (t.name, out.get("error"))


def test_tool_errors_are_returned_not_raised(ctx):
    assert "error" in run_tool(ctx, "nope", {})
    assert "error" in run_tool(ctx, "forecast_demand", {"product_id": "ZZZ-99"})
    assert "error" in run_tool(ctx, "feasibility_assessment", {"candidate_ref": "NEW-99"})


def test_tool_numbers_match_the_engines(ctx):
    """The assistant tool must return exactly what the UI service layer computes (no separate maths)."""
    out = run_tool(ctx, "forecast_demand", {"product_id": "SHP-01", "horizon_days": 7})
    assert out["total_expected_units"] == pytest.approx(float(ctx.forecast("SHP-01", 7).frame["prediction"].sum()))
    rec = run_tool(ctx, "inventory_recommendation", {"product_id": "SHP-02"})["recommendation"]
    assert rec["order_qty"] == ctx.inventory_recommendation("SHP-02")["recommendation"].order_qty
    fa = run_tool(ctx, "feasibility_assessment", {"candidate_ref": "NEW-01"})
    spec, emb = ctx.resolve_candidate("NEW-01")
    assert fa["recommendation"] == ctx.assess(spec, emb)["recommendation"]


def test_offline_assistant_answers_without_key(ctx, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    bot = asst.BusinessAssistant(ctx)
    assert not bot.available
    r = bot.chat([{"role": "user", "content": "Is NEW-02 feasible to launch?"}])
    assert not r.used_llm and "NEW-02" not in r.text or "Rainora" in r.text
    assert any(w in r.text for w in ("Launch Recommended", "Launch with Caution", "Not Recommended"))
    assert "offline" in (r.error or "").lower()
    assert "order" in asst.offline_answer(ctx, "how many should I order?").lower()
    assert "break-even" in asst.offline_answer(ctx, "break-even for NEW-01").lower()
    assert "sk-" not in r.text


class _FakeOpenAI:
    """Mimics ``client.chat.completions.create`` with one tool call followed by a final answer."""

    def __init__(self, tool="feasibility_assessment", args='{"candidate_ref": "NEW-02"}'):
        self.chat = NS(completions=self)
        self.calls = []
        self._tool, self._args = tool, args

    def create(self, **kw):
        self.calls.append(kw)
        if len(self.calls) == 1:
            tc = NS(id="call_1", function=NS(name=self._tool, arguments=self._args))
            return NS(choices=[NS(message=NS(content=None, tool_calls=[tc]))])
        tool_msgs = [m for m in kw["messages"] if m["role"] == "tool"]
        assert tool_msgs, "tool result must be fed back to the model"
        return NS(choices=[NS(message=NS(content="FINAL ANSWER using " + tool_msgs[-1]["content"][:20], tool_calls=None))])


def test_assistant_tool_loop_with_mocked_openai(ctx):
    bot = asst.BusinessAssistant(ctx, session_key="sk-fake")
    fake = _FakeOpenAI()
    r = bot.chat([{"role": "user", "content": "Is NEW-02 feasible?"}], client=fake)
    assert r.used_llm and r.error is None and r.text.startswith("FINAL ANSWER")
    assert [c["name"] for c in r.tool_calls] == ["feasibility_assessment"] and r.tool_calls[0]["result"]["recommendation"]
    assert fake.calls[0]["tools"] and fake.calls[0]["messages"][0]["role"] == "system"
    assert "never invent" in fake.calls[0]["messages"][0]["content"].lower()
    assert "sk-fake" not in json.dumps(fake.calls[0]["messages"])


def test_assistant_survives_bad_tool_arguments_and_unknown_tools(ctx):
    bot = asst.BusinessAssistant(ctx, session_key="sk-fake")
    r = bot.chat([{"role": "user", "content": "x"}], client=_FakeOpenAI("forecast_demand", "{not json"))
    assert r.text.startswith("FINAL ANSWER") and "error" in r.tool_calls[0]["result"]
    r = bot.chat([{"role": "user", "content": "x"}], client=_FakeOpenAI("does_not_exist", "{}"))
    assert "error" in r.tool_calls[0]["result"]


@pytest.mark.parametrize("exc_name,needle", [("AuthenticationError", "key"), ("RateLimitError", "rate limit"), ("APIConnectionError", "network"), ("NotFoundError", "model")])
def test_openai_errors_become_friendly_messages_without_leaking_the_key(ctx, monkeypatch, exc_name, needle):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    exc = type(exc_name, (Exception,), {})("request failed for sk-secret-value")

    class Boom:
        def __init__(self):
            self.chat = NS(completions=self)

        def create(self, **kw):
            raise exc
    r = asst.BusinessAssistant(ctx).chat([{"role": "user", "content": "hi"}], client=Boom())
    assert r.error and needle in r.error.lower() and "sk-secret-value" not in r.error and r.text == ""
    other = asst._friendly_error(type("WeirdError", (Exception,), {})("token sk-secret-value leaked?"))
    assert "sk-secret-value" not in other and "***" in other


def test_llm_status_reports_without_exposing_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-abc")
    st = asst.llm_status()
    assert st["configured"] and "sk-abc" not in json.dumps(st)
    monkeypatch.delenv("OPENAI_API_KEY")
    assert asst.llm_status()["source"] == "none"


# ------------------------------------------------------------------ services
def test_weather_plan_falls_back_when_open_meteo_unavailable(ctx, monkeypatch, tmp_path):
    monkeypatch.setattr(wx, "_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(wx.requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("offline")))
    monkeypatch.setattr(wx.time, "sleep", lambda s: None)
    plan = ctx.weather_plan("open_meteo", 7)
    assert "unavailable" in plan.label.lower() and any("Open-Meteo" in n for n in plan.notes)
    fc = ctx.forecast("SHP-01", 7, weather_source="open_meteo")
    assert len(fc.frame) == 7


def test_forecast_properties(ctx):
    for h in (7, 14, 30):
        f = ctx.forecast("SHP-03", h).frame
        assert len(f) == h and (f["lower"] <= f["prediction"] + 1e-9).all() and (f["prediction"] <= f["upper"] + 1e-9).all() and (f["prediction"] >= 0).all()
    dry = ctx.forecast("SHP-03", 14, "B_RF", "scenario", "dry").frame["prediction"].sum()
    wet = ctx.forecast("SHP-03", 14, "B_RF", "scenario", "wet").frame["prediction"].sum()
    assert wet > dry


def test_candidate_assessment_for_user_candidate_without_images(ctx, tmp_path, monkeypatch):
    spec, _ = ctx.resolve_candidate("NEW-01")
    res = ctx.assess({**spec, "product_id": "UC-TEST"}, None, "model")
    assert res["recommendation"] in ("Launch Recommended", "Launch with Caution", "Not Recommended Under Current Assumptions")
    assert res["demand"]["low"] <= res["demand"]["base"] <= res["demand"]["high"]
    user = ctx.assess({**spec, "user_estimated_monthly_sales": None}, None, "user")
    assert user["recommendation"] == "Insufficient Evidence" and "demand estimate" in user["missing_inputs"]


# ------------------------------------------------------------------ UI smoke tests
PAGES = ["dashboard", "dataset_studio", "existing_business", "demand_forecasting", "inventory", "supplier_analysis", "competitor_analysis", "brand_launch",
         "multimodal_lab", "ai_assistant", "research_evaluation", "settings"]


def test_all_pages_render_without_exceptions(ctx):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=240).run()
    assert not at.exception
    for p in PAGES:
        at.switch_page(f"pages/{p}.py").run()
        assert not at.exception, (p, [e.value for e in at.exception])


def test_assistant_page_answers_offline(ctx, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=240).run()
    at.switch_page("pages/ai_assistant.py").run()
    at.chat_input[0].set_value("Which wholesale prices are favourable?").run()
    assert not at.exception
    assert any("Wholesale prices" in m.markdown[0].value for m in at.chat_message if m.markdown)
