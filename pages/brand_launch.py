"""Operation 2 - New umbrella brand launch: create candidate products (with images) and assess feasibility."""
from __future__ import annotations

import copy
import dataclasses
import datetime as dt
import json
import math

import pandas as pd
import streamlit as st

from src.business import feasibility_engine as fe
from src.database.repository import RepositoryError
from src.utils import charts, ui

ui.ensure_app(__file__)
from src.utils.config import resolve
from src.utils.helpers import fmt_money, fmt_num, to_jsonable
from src.vision.image_processor import ImageValidationError
from src.vision.uploads import save_candidate_image

ctx = ui.require_ctx()
ui.header("New Brand Launch", "Create a candidate umbrella brand/product, then test whether launching it looks financially and commercially feasible")
ui.synthetic_notice(ctx)
cur = ctx.currency
prods = ctx.products

tabs = st.tabs(["1 · Create brand & product", "2 · Feasibility assessment", "3 · Saved brands & assessments"])

# ======================================================================= create
with tabs[0]:
    samples = {k: v for k, v in ctx.candidate_refs().items() if k.startswith("NEW-")}
    start = st.selectbox("Start from", ["Blank form"] + list(samples), format_func=lambda k: k if k == "Blank form" else samples[k])
    base: dict = {}
    if start != "Blank form":
        base, _ = ctx.resolve_candidate(start)
    g = lambda k, d: base.get(k, d)  # noqa: E731
    segs = sorted(ctx.prefs["customer_segment"].unique())
    types = sorted(prods["product_type"].unique())
    with st.form("new_brand"):
        st.markdown("##### Brand")
        a, b, c = st.columns(3)
        brand = a.text_input("Brand name *", value=g("brand_name", ""))
        seg = b.selectbox("Target customer segment", segs, index=segs.index(g("target_segment", segs[0])) if g("target_segment", segs[0]) in segs else 0)
        launch = c.date_input("Expected launch date", dt.date.today() + dt.timedelta(days=60))
        desc = st.text_area("Brand description", value=g("description", ""), height=70)
        a, b, c, d = st.columns(4)
        horizon = a.number_input("Sales horizon (months)", 3, 36, 12)
        mkt = b.number_input(f"Marketing budget ({cur})", 0.0, 1e8, float(g("marketing_budget", 3000.0)), 100.0)
        opex = c.number_input(f"Other fixed costs / month ({cur})", 0.0, 1e7, float(g("other_fixed_opex_per_month", 0.0)), 50.0)
        invest = d.number_input(f"Initial investment ({cur})", 0.0, 1e8, float(g("initial_investment", 11000.0)), 100.0, help="Total up-front cash needed; ROI = net operating profit / this amount.")
        st.markdown("##### Product")
        a, b, c, d = st.columns(4)
        pname = a.text_input("Product name *", value=g("product_name", ""))
        ptype = b.selectbox("Umbrella type *", types, index=types.index(g("product_type", types[0])) if g("product_type", types[0]) in types else 0)
        cols = sorted(prods["colour"].unique())
        colour = c.selectbox("Main colour", cols, index=cols.index(g("colour", "Navy")) if g("colour", "Navy") in cols else 0)
        colour2 = d.selectbox("Secondary colour", cols, index=cols.index(g("secondary_colour", cols[0])) if g("secondary_colour", cols[0]) in cols else 0)
        a, b, c, d = st.columns(4)
        mats = sorted(prods["material"].unique())
        styles = sorted(prods["design_style"].unique())
        mech = sorted(prods["opening_mechanism"].unique())
        handles = sorted(prods["handle_type"].unique())
        material = a.selectbox("Material", mats, index=mats.index(g("material", mats[0])) if g("material", mats[0]) in mats else 0)
        style = b.selectbox("Design style", styles, index=styles.index(g("design_style", styles[0])) if g("design_style", styles[0]) in styles else 0)
        opening = c.selectbox("Opening mechanism", mech, index=mech.index(g("opening_mechanism", mech[0])) if g("opening_mechanism", mech[0]) in mech else 0)
        handle = d.selectbox("Handle type", handles, index=handles.index(g("handle_type", handles[0])) if g("handle_type", handles[0]) in handles else 0)
        a, b, c, d = st.columns(4)
        canopy = a.number_input("Canopy size (inches)", 10.0, 60.0, float(g("canopy_size", 23.0) or 23.0), 1.0)
        folds = b.selectbox("Fold count", [0, 2, 3, 5], index=[0, 2, 3, 5].index(int(g("fold_count", 3) or 0)) if int(g("fold_count", 3) or 0) in [0, 2, 3, 5] else 2)
        wp = c.checkbox("Windproof", value=bool(g("windproof", 0)))
        wr = d.slider("Waterproof rating (1-5)", 1, 5, int(g("waterproof_rating", 4) or 4))
        st.markdown("##### Price and costs (per unit unless stated)")
        a, b, c, d = st.columns(4)
        price = a.number_input(f"Selling price ({cur}) *", 0.0, 10000.0, float(g("price", 17.0)), 0.5)
        prod_c = b.number_input("Production / purchase cost", 0.0, 10000.0, float(g("production_cost", 6.8)), 0.1)
        pack_c = c.number_input("Packaging", 0.0, 1000.0, float(g("packaging_cost", 0.7)), 0.1)
        trans_c = d.number_input("Transportation", 0.0, 1000.0, float(g("transportation_cost", 0.8)), 0.1)
        a, b, c, d = st.columns(4)
        mk_c = a.number_input("Marketing per unit", 0.0, 1000.0, float(g("marketing_cost_per_unit", 1.0)), 0.1)
        st_c = b.number_input("Storage per unit", 0.0, 1000.0, float(g("storage_cost_per_unit", 0.3)), 0.1)
        ot_c = c.number_input("Other variable cost", 0.0, 1000.0, float(g("other_variable_cost", 0.2)), 0.1)
        fx_c = d.number_input(f"Fixed launch cost ({cur}, one-off)", 0.0, 1e8, float(g("fixed_launch_cost", 4000.0)), 100.0)
        est = st.number_input("Your own estimate of monthly sales (units; optional, 0 = none)", 0, 1_000_000, int(g("user_estimated_monthly_sales", 0) or 0))
        st.markdown("##### Product images (optional but recommended)")
        ups = st.file_uploader("Upload up to 3 images (open / folded / detail). PNG, JPG or WEBP.", type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True)
        submitted = st.form_submit_button("Save brand and product", type="primary")
    if submitted:
        try:
            if not brand.strip() or not pname.strip():
                raise RepositoryError("Brand name and product name are required.")
            if price <= 0:
                raise RepositoryError("Selling price must be greater than zero.")
            bid = ctx.repo.create_brand(brand, desc, seg, launch.isoformat(), int(horizon), float(mkt), float(invest), float(opex))
            cid = ctx.repo.add_candidate_product(bid, product_name=pname, product_type=ptype, colour=colour, secondary_colour=colour2, material=material, design_style=style,
                                                 canopy_size=canopy, fold_count=folds, opening_mechanism=opening, handle_type=handle, windproof=int(wp), waterproof_rating=wr,
                                                 selling_price=price, production_cost=prod_c, packaging_cost=pack_c, transportation_cost=trans_c, marketing_cost_per_unit=mk_c,
                                                 storage_cost_per_unit=st_c, other_variable_cost=ot_c, fixed_launch_cost=fx_c, user_estimated_monthly_sales=est or None,
                                                 source_product_id=None if start == "Blank form" else start)
            saved, errs = 0, []
            for i, f in enumerate(ups[:3]):
                try:
                    save_candidate_image(ctx.repo, cid, f.getvalue(), f.name, ("open", "folded", "detail")[i])
                    saved += 1
                except ImageValidationError as exc:
                    errs.append(f"{f.name}: {exc}")
            ui.reset_ctx()
            st.success(f"Saved brand **{brand}** and product **{pname}** as `{cid}` with {saved} image(s). Continue in step 2.")
            for e in errs:
                st.warning(e)
            st.session_state["assess_ref"] = cid
        except RepositoryError as exc:
            st.error(str(exc))

# ======================================================================= saved
with tabs[2]:
    br = ctx.repo.list_brands()
    st.markdown("**Saved brands**")
    if br.empty:
        st.info("No brands saved yet. Create one in step 1.")
    else:
        ui.show_df(br)
        cp = ctx.repo.list_candidate_products()
        st.markdown("**Candidate products**")
        ui.show_df(cp[["candidate_product_id", "brand_id", "product_name", "product_type", "colour", "selling_price", "production_cost", "fixed_launch_cost", "created_at"]])
        with st.expander("Delete a saved brand (removes its products, images and assessments)"):
            bsel = st.selectbox("Brand", br["brand_id"].tolist(), format_func=lambda i: f"{i} - {br.set_index('brand_id').loc[i, 'brand_name']}")
            if st.checkbox("I understand this cannot be undone") and st.button("Delete brand"):
                ctx.repo.delete_brand(int(bsel))
                ui.reset_ctx()
                st.success("Deleted.")
    st.markdown("**Saved assessments**")
    al_ = ctx.repo.list_assessments()
    if al_.empty:
        st.caption("No assessments saved yet.")
    else:
        ui.show_df(al_.round(2))
        ui.download_df(al_, "saved_assessments.csv", key="dl_asm")

# ======================================================================= assess
def _fin(v, fmt="{:,.0f}", unit=""):
    return "n/a" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{unit}{fmt.format(v)}"


with tabs[1]:
    refs = ctx.candidate_refs()
    keys = list(refs)
    pre = st.session_state.get("assess_ref")
    ref = st.selectbox("Candidate to assess", keys, index=keys.index(pre) if pre in keys else 0, format_func=lambda r: refs[r])
    spec, emb = ctx.resolve_candidate(ref)
    a, b = st.columns([1, 3])
    with a:
        im = ctx.repo.images(candidate_product_id=ref) if ref.startswith("UC-") else ctx.repo.images(product_id=ref)
        if not im.empty:
            paths = [(resolve(r.image_path), f"{r.image_view}" + (" (synthetic)" if r.synthetic_flag else "")) for r in im.itertuples()]
            paths = [(p, c) for p, c in paths if p.exists()]
            if paths:
                st.image([str(p) for p, _ in paths], caption=[c for _, c in paths], width=105)
        else:
            st.info("No image for this candidate. The assessment then uses attributes only (lower data reliability).")
    with b:
        basis_lbl = st.radio("Demand basis", ["Model-generated estimate (cold-start model)", "My own estimate"], horizontal=True,
                             help="The model estimates sales from product attributes, market features and image similarity. 'My own estimate' uses the monthly sales figure you entered.")
        basis = "model" if basis_lbl.startswith("Model") else "user"
        if basis == "user" and not spec.get("user_estimated_monthly_sales"):
            st.warning("This candidate has no estimate of its own. The assessment will report insufficient evidence.")
        with st.expander("What-if overrides (this run only)"):
            o1, o2, o3, o4 = st.columns(4)
            spec["price"] = o1.number_input("Selling price", 0.0, 10000.0, float(spec["price"]), 0.5, key="ov_p")
            spec["production_cost"] = o2.number_input("Production cost", 0.0, 10000.0, float(spec.get("production_cost", 0)), 0.1, key="ov_c")
            spec["marketing_budget"] = o3.number_input("Marketing budget", 0.0, 1e8, float(spec.get("marketing_budget", 0)), 100.0, key="ov_m")
            spec["fixed_launch_cost"] = o4.number_input("Fixed launch cost", 0.0, 1e8, float(spec.get("fixed_launch_cost", 0)), 100.0, key="ov_f")
        with st.expander("Decision thresholds and factor weights (this run only; defaults in Settings)"):
            fs = copy.deepcopy(ctx.settings)
            t = fs["feasibility"]["thresholds"]
            cc = st.columns(4)
            t["recommend_score"] = cc[0].number_input("Recommend at score >=", 0.0, 100.0, float(t["recommend_score"]), key="t1")
            t["caution_score"] = cc[1].number_input("Caution at score >=", 0.0, 100.0, float(t["caution_score"]), key="t2")
            t["min_gross_margin_pct"] = cc[2].number_input("Min gross margin %", 0.0, 100.0, float(t["min_gross_margin_pct"]), key="t3")
            t["min_contribution_margin_pct"] = cc[3].number_input("Min contribution margin %", 0.0, 100.0, float(t["min_contribution_margin_pct"]), key="t4")
            cc = st.columns(3)
            t["max_break_even_share_of_base_sales"] = cc[0].number_input("Max break-even / base sales", 0.05, 5.0, float(t["max_break_even_share_of_base_sales"]), 0.05, key="t5")
            t["max_investment_payback_months"] = cc[1].number_input("Max payback (months)", 1, 60, int(t["max_investment_payback_months"]), key="t6")
            t["min_reliability_for_confident"] = cc[2].number_input("Min data reliability for confident call", 0.0, 100.0, float(t["min_reliability_for_confident"]), key="t7")
    run_ctx = dataclasses.replace(ctx, settings=fs)
    with st.spinner("Assessing..."):
        res = run_ctx.assess(spec, emb, basis)
    rec, score = res["recommendation"], res.get("overall_score")
    st.divider()
    if rec == fe.INSUFFICIENT or res["missing_inputs"]:
        st.error("**Insufficient evidence** - missing or unusable inputs: " + "; ".join(res["missing_inputs"]) if res["missing_inputs"] else "**Insufficient evidence** for a confident decision.")
        if res.get("provisional_recommendation"):
            st.caption(f"Provisional indication from the available inputs: {res['provisional_recommendation']}")
    ui.outcome_banner(rec, score, res["evidence_status"])
    if res["amber_flags"] or res["red_flags"]:
        for f_ in res["red_flags"]:
            st.error(f_)
        for f_ in res["amber_flags"]:
            st.warning(f_)
    st.markdown("**Why this outcome**")
    for r in res["reasons"]:
        st.markdown(f"- {r}")
    if not res.get("scenarios"):
        st.info("Provide the missing inputs (or switch the demand basis) to see unit economics, scenarios and the full score breakdown.")
        st.stop()

    ue, sc = res["unit_economics"], res["scenarios"]
    base = sc["base"]
    st.subheader("Unit economics (per umbrella)")
    ui.kpi_row([("Selling price", fmt_money(ue["price"], cur, 2), ""), ("Landed unit cost", fmt_money(ue["landed_unit_cost"], cur, 2), "production + packaging + transport"),
                ("Contribution / unit", fmt_money(ue["contribution_per_unit"], cur, 2), "price - all variable costs", "good" if ue["contribution_per_unit"] > 0 else "bad"),
                ("Gross margin", f"{ue['gross_margin_pct']:.1f}%", "(price - landed cost) / price"), ("Contribution margin", f"{ue['contribution_margin_pct']:.1f}%", ""),
                ("Break-even", _fin(ue["break_even_units"]) + (" units" if ue["break_even_units"] else ""), "fixed costs / contribution" if ue["break_even_units"] else "contribution <= 0: cannot break even",
                 "good" if ue["break_even_units"] else "bad")])
    st.subheader("Base-scenario outcome over the sales horizon")
    ui.kpi_row([("Units sold", fmt_num(base["units"]), f"{res['spec'].get('horizon_months', 12)} months incl. ramp-up"), ("Revenue", fmt_money(base["revenue"], cur), ""), ("Gross profit", fmt_money(base["gross_profit"], cur), ""),
                ("Net operating profit", fmt_money(base["net_profit"], cur), f"fixed costs {fmt_money(base['fixed_costs'], cur)}", "good" if base["net_profit"] > 0 else "bad"),
                ("ROI", f"{base['roi_pct']:.0f}%" if base["roi_pct"] is not None else "n/a", f"on {fmt_money(res['financial_inputs']['initial_investment'], cur)} invested"),
                ("Payback", f"{base['payback_months']} months" if base["payback_months"] else "not within horizon", "")])

    t1, t2, t3, t4, t5 = st.tabs(["Scenarios", "Demand estimate", "Score breakdown", "Market & competitors", "Sensitivity & report"])
    with t1:
        rows = [{"Scenario": k.title(), "Units": v["units"], f"Revenue ({cur})": v["revenue"], f"Gross profit ({cur})": v["gross_profit"], f"Net operating profit ({cur})": v["net_profit"],
                 "ROI %": v["roi_pct"], "Break-even units": v["break_even_units"], "Payback (months)": v["payback_months"], "Sales x": v["assumptions"]["sales_multiplier"],
                 "Cost x": v["assumptions"]["cost_multiplier"], "Price x": v["assumptions"]["price_multiplier"]} for k, v in sc.items()]
        ui.show_df(pd.DataFrame(rows).round(1))
        c1, c2, c3 = st.columns(3)
        c1.plotly_chart(charts.scenario_bars(sc, "revenue", f"Revenue ({cur})"), width="stretch")
        c2.plotly_chart(charts.scenario_bars(sc, "net_profit", f"Net operating profit ({cur})"), width="stretch")
        c3.plotly_chart(charts.scenario_bars(sc, "roi_pct", "ROI (%)", ".0f"), width="stretch")
        st.plotly_chart(charts.cumulative_profit(res["scenario_monthly"]), width="stretch")
        st.caption("Scenarios scale demand (and costs/price) around the base estimate and include a ramp-up from launch plus the seasonal pattern of umbrella demand. They are assumption-driven, not predictions.")
    with t2:
        d = res["demand"]
        ui.kpi_row([("Low", fmt_num(d["low"], 0), "units / month"), ("Base", fmt_num(d["base"], 0), "units / month"), ("High", fmt_num(d["high"], 0), "units / month"),
                    ("Market-share cap", fmt_num(d["cap_units"], 0), "applied" if d["cap_applied"] else "not binding")])
        st.markdown("**Provenance of every number**")
        for p in res["provenance"] if "provenance" in res else d["provenance"]:
            st.markdown(f"- {p}")
        for w_ in d.get("warnings", []):
            st.warning(w_)
        si = pd.DataFrame({"month": list(d["seasonal_index"].keys()), "seasonal index": list(d["seasonal_index"].values())})
        st.plotly_chart(charts.bars(si, "month", "seasonal index", "Seasonal demand index used in the scenarios (1 = average month)", height=280, fmt=".2f"), width="stretch")
    with t3:
        fac = pd.DataFrame(res["factors"])
        c1, c2 = st.columns([1, 2])
        c1.plotly_chart(charts.gauge(float(score or 0), "Overall feasibility score", res["thresholds"]["caution_score"], res["thresholds"]["recommend_score"]), width="stretch")
        fac["colour"] = fac["rating"]
        c2.plotly_chart(charts.bars(fac, "label", "score", "Factor scores (0-100)", color="rating", colour_map=charts.RATING_COLOURS, horizontal=True, height=360), width="stretch")
        ui.show_df(fac[["label", "value", "score", "weight", "contribution", "rating", "explanation"]].round(2))
        rl = res["reliability"]
        st.markdown(f"**Data reliability: {rl['score']:.0f}/100**")
        for n in rl["notes"]:
            st.markdown(f"- {n}")
    with t4:
        mk = res["market"]
        pp, inten, dif, al = mk["price_positioning"], mk["intensity"], mk["differentiation"], mk["preference_alignment"]
        ui.kpi_row([("Price position", pp.get("label", "-"), f"{pp.get('premium_pct', 0):+.0f}% vs competitor median ({fmt_money(pp.get('median_competitor_price', 0), cur, 2)})"),
                    ("Competitor intensity", f"{inten.get('index', 0):.0f}/100", f"{inten.get('same_type_competitors', 0)} same-type competitors"),
                    ("Differentiation", f"{dif.get('score', 0):.0f}/100", "attributes" + (" + visual" if pd.notna(dif.get("visual_score")) else " only")),
                    ("Customer preference fit", f"{al['score']:.0f}/100", f"best segment: {al['best_segment']}")])
        cl = pd.DataFrame(mk["closest_competitors"])
        if not cl.empty:
            ui.show_df(cl.round(2))
        seg = pd.DataFrame(al["by_segment"])
        if not seg.empty:
            xcol = next((c for c in seg.columns if "segment" in c), seg.columns[0])
            ycol = next((c for c in seg.columns if "score" in c), seg.columns[-1])
            st.plotly_chart(charts.bars(seg, xcol, ycol, "Preference fit by customer segment", height=300, fmt=".0f"), width="stretch")
    with t5:
        st.markdown("**Price sensitivity** (everything else equal)")
        rows = []
        for mult in (0.85, 0.92, 1.0, 1.08, 1.15):
            s2 = {**spec, "price": spec["price"] * mult}
            r2 = run_ctx.assess(s2, emb, basis)
            b2 = r2["scenarios"]["base"]
            rows.append({"Price": round(s2["price"], 2), "vs plan": f"{(mult - 1) * 100:+.0f}%", "Contribution/unit": r2["unit_economics"]["contribution_per_unit"], "Net profit": b2["net_profit"],
                         "ROI %": b2["roi_pct"], "Score": r2["overall_score"], "Outcome": r2["recommendation"]})
        ui.show_df(pd.DataFrame(rows).round(1))
        st.caption("Note the model's demand estimate does not respond to your price change except through price-fit and competitor positioning features; treat as indicative.")
        st.markdown("**Save / export**")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Save this assessment to the database", type="primary"):
                bid = None
                if ref.startswith("UC-"):
                    cp = ctx.repo.list_candidate_products()
                    bid = int(cp[cp["candidate_product_id"] == ref].iloc[0]["brand_id"])
                aid = ctx.repo.save_assessment(res, brand_id=bid, candidate_product_id=ref if ref.startswith("UC-") else None, source_product_id=None if ref.startswith("UC-") else ref)
                st.success(f"Saved as assessment #{aid}.")
        with c2:
            st.download_button("Download full assessment (JSON)", json.dumps(to_jsonable(res), indent=2).encode(), file_name=f"assessment_{ref}.json", mime="application/json")

