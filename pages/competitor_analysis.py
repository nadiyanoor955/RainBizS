"""Operation 2 - Competitor & market analysis: provenance-aware records, manual entry, CSV import, positioning."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from src.database.repository import RepositoryError
from src.utils import charts, ui

ui.ensure_app(__file__)
from src.utils.config import resolve
from src.utils.helpers import fmt_money, fmt_num

ctx = ui.require_ctx()
ui.header("Competitor & Market Analysis", "Who else sells umbrellas, at what price, and how fresh and trustworthy is that information?")
ui.synthetic_notice(ctx)
cur = ctx.currency
ct = ctx.comp_table()
repo = ctx.repo

tabs = st.tabs(["Market overview", "Add competitor product", "Import CSV", "Compare with a design"])

with tabs[0]:
    if ct.empty:
        st.info("No competitor records yet. Add them manually or import a CSV.")
    else:
        stale = int((ct["freshness"] != "Fresh").sum()) if "freshness" in ct else 0
        syn = int(ct["synthetic_flag"].sum()) if "synthetic_flag" in ct else 0
        ui.kpi_row([("Competitor products", str(len(ct)), f"{ct['competitor_brand'].nunique()} brands"), ("Median price", fmt_money(ct["retail_price"].median(), cur, 2), f"range {ct['retail_price'].min():.0f}-{ct['retail_price'].max():.0f}"),
                    ("Est. monthly units", fmt_num(ct["estimated_monthly_sales"].sum()), "all competitors (where known)"),
                    ("Synthetic records", f"{syn}/{len(ct)}", "not real market data", "warn" if syn else "good"), ("Stale / undated", str(stale), f"older than {ctx.settings['market']['stale_after_days']} days", "warn" if stale else "good")])
        ui.show_df(ct.round(2), height=360)
        ui.download_df(ct, "competitor_records.csv", key="dl_ct")
        a, b = st.columns(2)
        a.plotly_chart(charts.bars(ct.sort_values("retail_price"), "product_name", "retail_price", f"Retail price ({cur})", horizontal=True, height=420, fmt=".0f"), width="stretch")
        sh = ct.groupby("competitor_brand")["estimated_monthly_sales"].sum().reset_index()
        b.plotly_chart(charts.pie(sh, "competitor_brand", "estimated_monthly_sales", "Estimated sales share by brand"), width="stretch")
        ct2 = ct.dropna(subset=["estimated_monthly_sales"])
        st.plotly_chart(charts.scatter(ct2, "retail_price", "estimated_monthly_sales", color="product_type", title="Price vs estimated monthly sales", hover=["product_name"], height=380), width="stretch")
        with st.expander("Delete a record"):
            rid = st.selectbox("Record", ct["record_id"].tolist(), format_func=lambda r: f"{r} - {ct.set_index('record_id').loc[r, 'product_name']}") if "record_id" in ct else None
            if rid is not None and st.button("Delete selected competitor record"):
                repo.delete_competitor_record(int(rid))
                ui.reset_ctx()
                st.success("Deleted. Reload the page to refresh.")

with tabs[1]:
    st.write("Record a competitor umbrella you observed. Please state the **source** and **date** so that freshness and reliability can be tracked.")
    with st.form("add_comp"):
        a, b, c = st.columns(3)
        brand = a.text_input("Competitor brand *")
        pname = b.text_input("Product name *")
        ptype = c.selectbox("Umbrella type *", sorted(ctx.products["product_type"].unique()))
        a, b, c, d = st.columns(4)
        price = a.number_input(f"Retail price ({cur}) *", 0.0, 10000.0, 20.0, 0.5)
        units = b.number_input("Est. monthly sales (units; 0 = unknown)", 0, 1_000_000, 0)
        qual = c.slider("Quality score (1-10)", 1.0, 10.0, 6.0, 0.5)
        rate = d.slider("Customer rating (1-5)", 1.0, 5.0, 4.0, 0.1)
        a, b, c = st.columns(3)
        pos = a.selectbox("Market position", ["Budget", "Mid-range", "Premium"], index=1)
        src = b.text_input("Data source *", placeholder="e.g. store visit, Amazon listing, distributor price list")
        when = c.date_input("Data date *", dt.date.today())
        colour = st.selectbox("Main colour", sorted(ctx.products["colour"].unique()))
        sub = st.form_submit_button("Add competitor product", type="primary")
    if sub:
        try:
            if not src.strip():
                raise RepositoryError("Please state the data source.")
            pid = repo.upsert_competitor_product({"competitor_brand": brand, "product_name": pname, "product_type": ptype, "retail_price": price,
                                                  "estimated_monthly_sales": units or None, "market_position": pos, "product_quality_score": qual, "customer_rating": rate,
                                                  "data_source": src, "data_date": when.isoformat(), "colour": colour, "synthetic_flag": 0})
            ui.reset_ctx()
            st.success(f"Added {pname} as {pid}. Upload its image later by replacing `dataset/images/competitor/{pid}/` files if you have one.")
        except RepositoryError as exc:
            st.error(str(exc))

with tabs[2]:
    st.write("Import competitor records from CSV. Required columns: " + ", ".join(f"`{c}`" for c in ["competitor_id", "competitor_brand", "product_id", "product_name", "product_type", "retail_price"]) +
             ". Recommended: `estimated_monthly_sales, market_position, product_quality_score, customer_rating, availability, data_source, data_date`. "
             "Records without a source/date are accepted but marked **unknown freshness** and lower the data-reliability score.")
    tmpl = pd.DataFrame([{"competitor_id": "C99", "competitor_brand": "ExampleBrand", "product_id": "CMP-X01", "product_name": "Example Umbrella", "product_type": "Compact Folding",
                          "retail_price": 19.99, "estimated_monthly_sales": 120, "market_position": "Mid-range", "product_quality_score": 6.5, "customer_rating": 4.1,
                          "availability": "In stock", "data_source": "Store visit", "data_date": dt.date.today().isoformat(), "synthetic_flag": 0}])
    ui.download_df(tmpl, "competitor_import_template.csv", "Download example template", key="tmpl_c")
    up = st.file_uploader("Competitor CSV", type=["csv"], key="comp_csv")
    if up is not None:
        try:
            df = pd.read_csv(up)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read CSV: {exc}")
            st.stop()
        ui.show_df(df.head(15))
        res, _ = repo.import_csv("competitor_market", df, validate_only=True)
        issues = res.to_frame()
        if not issues.empty:
            ui.show_df(issues)
        if res.ok:
            if st.button("Import competitor records", type="primary"):
                _, n = repo.import_csv("competitor_market", df)
                ui.reset_ctx()
                st.success(f"Imported {n} competitor records.")
        else:
            st.error("Validation failed - fix the listed errors and re-upload.")

with tabs[3]:
    refs = ctx.candidate_refs()
    ref = st.selectbox("Candidate design", list(refs), format_func=lambda r: refs[r], key="comp_cand")
    spec, emb = ctx.resolve_candidate(ref)
    from src.business import market_engine as me
    pp = me.price_positioning(float(spec["price"]), ct, spec["product_type"])
    inten = me.competitor_intensity(spec, ct)
    ui.kpi_row([("Planned price", fmt_money(spec["price"], cur, 2), pp.get("label", "") + (f" ({pp.get('premium_pct', 0):+.0f}% vs median)" if pp.get("available") else "")),
                ("Competitor intensity", f"{inten.get('index', 0):.0f}/100", f"{inten.get('same_type_competitors', 0)} same-type competitors"),
                ("Price percentile", f"{pp.get('price_percentile', 0):.0f}", "among competitors")])
    cl = me.closest_competitors(spec, ct, ctx.embeddings, emb, ctx.products, top=5)
    st.markdown("**Closest competitors** (attribute similarity + visual similarity when images exist)")
    ui.show_df(cl.round(2))
    cols = st.columns(min(len(cl) + 1, 6))
    imgs = ctx.repo.images()
    def first_img(pid: str):
        r = imgs[imgs["product_id"].eq(pid) | imgs["candidate_product_id"].eq(pid)]
        r = r[r["image_view"] == "open"] if (r["image_view"] == "open").any() else r
        return resolve(r.iloc[0]["image_path"]) if len(r) else None
    p0 = first_img(ref)
    if p0 is not None and p0.exists():
        cols[0].image(str(p0), caption=f"Your design: {spec['product_name']}", width="stretch")
    for col, r in zip(cols[1:], cl.itertuples()):
        p = first_img(r.product_id)
        if p is not None and p.exists():
            col.image(str(p), caption=f"{r.product_name} (sim {r.combined_similarity:.2f})", width="stretch")
    ui.note("Visual similarity measures how alike two images look to the encoder; it does not prove customers see the products as substitutes or that demand will be similar.")
