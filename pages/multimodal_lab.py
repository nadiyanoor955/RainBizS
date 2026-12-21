"""Multimodal Analysis Lab: product images, embeddings, visual similarity, uploads and the numerical-vs-multimodal results."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA

from src import pipeline
from src.utils import charts, ui

ui.ensure_app(__file__)
from src.utils.config import PATHS, resolve
from src.vision import similarity as sim
from src.vision.feature_extractor import available_encoders, encode_uploaded
from src.vision.image_processor import ImageValidationError, load_image, visual_descriptors
from src.vision.uploads import open_upload

ctx = ui.require_ctx()
ui.header("Multimodal Analysis Lab", "Product images + numerical data: what the vision pipeline sees, how similar designs are, and whether images improve forecasts")
ui.synthetic_notice(ctx)
imgs = ctx.repo.images()
prods = ctx.products.set_index("product_id")
es = ctx.embeddings
tabs = st.tabs(["Image gallery", "Embeddings", "Visual similarity", "Upload & compare", "Multimodal results"])


def img_path(r) -> "Path":  # noqa: F821
    return resolve(r.image_path)


# ============================================================= gallery
with tabs[0]:
    grp = st.radio("Group", ["Existing", "Competitor", "New-Brand Candidate", "My candidates"], horizontal=True)
    if grp == "My candidates":
        mine = imgs[imgs["candidate_product_id"].notna()]
        ids = sorted(mine["candidate_product_id"].unique())
        sel = st.selectbox("Candidate", ids) if ids else None
        sub = mine[mine["candidate_product_id"] == sel] if sel else mine.iloc[0:0]
        if not ids:
            st.info("No uploaded candidate images yet. Upload images when creating a product in New Brand Launch.")
    else:
        ids = ctx.products[ctx.products["product_group"] == grp]["product_id"].tolist()
        sel = st.selectbox("Product", ids, format_func=lambda p: f"{p} - {prods.loc[p, 'product_name']}")
        sub = imgs[imgs["product_id"] == sel]
    if sel and not sub.empty:
        cols = st.columns(len(sub))
        for col, r in zip(cols, sub.itertuples()):
            p = img_path(r)
            if p.exists():
                col.image(str(p), caption=f"{r.image_view}" + (" · synthetic illustration" if r.synthetic_flag else " · real/user image"), width="stretch")
            else:
                col.error(f"Missing file: {r.image_path}")
        ui.show_df(sub[["image_id", "image_view", "width", "height", "primary_colour", "secondary_colour", "umbrella_type", "material", "handle_type", "design_style", "image_source", "status"]])
        with st.expander("Visual descriptors computed from the first image"):
            try:
                d = visual_descriptors(load_image(img_path(sub.iloc[0])))
                c1, c2 = st.columns(2)
                c1.json({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items() if k not in ("dominant_colours", "mean_rgb")})
                c2.markdown("**Dominant colours**")
                for dc in d["dominant_colours"]:
                    c2.markdown(f'<span style="display:inline-block;width:18px;height:18px;background:rgb{tuple(dc["rgb"])};border:1px solid #999;vertical-align:middle"></span> {dc["name"]} ({dc["share"]:.0%})', unsafe_allow_html=True)
            except (ImageValidationError, OSError) as exc:
                st.warning(f"Could not analyse image: {exc}")
    st.caption(f"{len(imgs)} images registered · {int(imgs['synthetic_flag'].sum())} synthetic illustrations · {int((imgs['synthetic_flag'] == 0).sum())} real or user-provided. "
               "To use real photographs, overwrite the PNG files in `dataset/images/...` keeping the same file names, then re-scan in the Embeddings tab. See `docs/IMAGE_GENERATION_PROMPTS.md`.")

# ============================================================= embeddings
with tabs[1]:
    enc = available_encoders(bool(ctx.settings["vision"]["allow_model_download"]))
    ui.kpi_row([("Active encoder", ctx.encoder, "from Settings: " + ctx.settings["vision"]["encoder"]), ("Embedding dimension", str(es.dim) if es else "-", "per image"),
                ("Images embedded", str(len(es.image_ids)) if es else "0", "cached on disk"), ("Products embedded", str(len(es.by_product())) if es else "0", "mean of views")])
    ui.show_df(pd.DataFrame([{"encoder": k, "available": v["available"], "note": v["reason"], "description": v["description"]} for k, v in enc.items()]))
    st.caption("Embeddings are cached in `dataset/processed/` and recomputed incrementally only for new or changed images (tracked by SHA-256).")
    a, b = st.columns(2)
    if a.button("Re-scan images and update embeddings", type="primary"):
        with st.spinner("Scanning images and encoding changed ones..."):
            out = pipeline.refresh_embeddings(ctx.settings)
        ui.reset_ctx()
        st.success(f"Encoder {out['encoder']} · {out['n_images']} images · stats: " + ", ".join(f"{k}={v}" for k, v in out.items() if k not in ("encoder", "dim", "n_images")))
    if b.button("Force full recompute"):
        with st.spinner("Re-encoding every image..."):
            out = pipeline.refresh_embeddings(ctx.settings, force=True)
        ui.reset_ctx()
        st.success(f"Recomputed {out['n_images']} embeddings with {out['encoder']}.")
    if es is not None:
        ids, M = es.product_matrix()
        Z = PCA(n_components=2, random_state=0).fit_transform(M - M.mean(0))
        df = pd.DataFrame({"x": Z[:, 0], "y": Z[:, 1], "product_id": ids})
        df["group"] = df["product_id"].map(lambda p: prods.loc[p, "product_group"] if p in prods.index else "Other")
        df["name"] = df["product_id"].map(lambda p: prods.loc[p, "product_name"] if p in prods.index else p)
        fig = go.Figure()
        for i, (g, d) in enumerate(df.groupby("group")):
            fig.add_scatter(x=d["x"], y=d["y"], mode="markers+text", text=d["product_id"], textposition="top center", name=g, marker=dict(size=11, color=charts.PALETTE[i % 8]), hovertext=d["name"])
        st.plotly_chart(charts.style(fig, "Product embedding map (PCA of image embeddings)", 440), width="stretch")
        st.caption("Products that look alike sit close together. The map is a 2-D projection; distances are approximate.")

# ============================================================= similarity
with tabs[2]:
    if es is None:
        st.info("No embeddings available. Re-scan in the Embeddings tab.")
    else:
        pbp = es.by_product()
        pid = st.selectbox("Find products that look similar to", sorted(pbp), format_func=lambda p: f"{p} - {prods.loc[p, 'product_name']}" if p in prods.index else p)
        scope = st.radio("Compare against", ["All", "Competitor", "Existing", "New-Brand Candidate"], horizontal=True)
        res = sim.compare_to_catalogue(pbp[pid], es, ctx.products, group=None if scope == "All" else scope, exclude={pid}).head(5)
        ui.show_df(res.round(3))
        cols = st.columns(6)
        first = imgs[(imgs["product_id"] == pid) | (imgs["candidate_product_id"] == pid)]
        if not first.empty and img_path(first.iloc[0]).exists():
            cols[0].image(str(img_path(first[first["image_view"] == "open"].iloc[0] if (first["image_view"] == "open").any() else first.iloc[0])), caption="Query", width="stretch")
        for col, r in zip(cols[1:], res.itertuples()):
            m = imgs[imgs["product_id"] == r.product_id]
            if not m.empty:
                col.image(str(img_path(m[m["image_view"] == "open"].iloc[0] if (m["image_view"] == "open").any() else m.iloc[0])), caption=f"{r.product_name} ({r.cosine_max:.2f})", width="stretch")
        if pid.startswith(("NEW-", "UC-")):
            ds = sim.differentiation_score(pid, es, ctx.products)
            st.metric("Visual differentiation vs competitors", f"{ds['score']:.0f}/100", help=f"Nearest competitor similarity {ds['nearest_similarity']:.2f}")
        cen = st.checkbox("Mean-centre embeddings (sharper contrast between products)", value=True)
        M = sim.product_similarity_matrix(es, centered=cen)
        M.index = [f"{i}" for i in M.index]
        st.plotly_chart(charts.heatmap(M, "Cosine similarity between products", 620, fmt=".1f"), width="stretch")
        ui.note(sim.DISCLAIMER)

# ============================================================= upload
with tabs[3]:
    st.write("Upload any umbrella picture to see its visual descriptors and the catalogue products it most resembles. The file is analysed in memory and not stored.")
    up = st.file_uploader("Umbrella image", type=["png", "jpg", "jpeg", "webp", "bmp"], key="lab_up")
    if up is not None:
        try:
            img = open_upload(up.getvalue(), up.name)
        except ImageValidationError as exc:
            st.error(str(exc))
            st.stop()
        a, b = st.columns([1, 2])
        a.image(img, caption=f"{img.size[0]}x{img.size[1]}px", width="stretch")
        d = visual_descriptors(img)
        with b:
            st.markdown(f"**Dominant colour:** {d['primary_colour_name']} · brightness {d['brightness']:.2f} · saturation {d['saturation']:.2f} · pattern complexity {d['pattern_complexity']:.0f}")
            if es is not None:
                vec = encode_uploaded(img, ctx.encoder, bool(ctx.settings["vision"]["allow_model_download"]))
                res = sim.compare_to_catalogue(vec, es, ctx.products).head(5)
                ui.show_df(res.round(3))
                st.session_state["lab_vec"] = vec
        if es is not None:
            ref = st.selectbox("Detailed side-by-side with catalogue product", ctx.products["product_id"].tolist(), format_func=lambda p: f"{p} - {prods.loc[p, 'product_name']}")
            m = imgs[(imgs["product_id"] == ref)]
            if not m.empty and img_path(m.iloc[0]).exists():
                other = load_image(img_path(m.iloc[0]))
                cmp = sim.visual_comparison(img, other)
                c1, c2 = st.columns(2)
                c1.image(img, caption="Your image", width="stretch")
                c2.image(other, caption=prods.loc[ref, "product_name"], width="stretch")
                st.write(f"Colour difference (CIE ΔE): **{cmp['colour_delta_e']:.1f}** · similar: {', '.join(cmp['similar']) or '-'} · different: {', '.join(cmp['different']) or '-'}")
                st.caption(cmp["disclaimer"])

# ============================================================= results
with tabs[4]:
    rs = ctx.research_summary()
    fm = rs["forecast_metrics"]
    if fm is None:
        st.info("No experiment results yet. Run them in **Research & Model Evaluation**.")
    else:
        st.markdown("#### 1. Does adding weather, metadata and images improve forecasts for existing products?")
        t = fm[(fm["split"] == "test") & (fm["horizon_group"] == "All horizons")].sort_values("WAPE")
        t = t.assign(label=t["model_key"])
        st.plotly_chart(charts.bars(t, "label", "WAPE", "Test WAPE by model (lower is better)", height=340, fmt=".1f"), width="stretch")
        ui.show_df(t[["model_key", "family", "algorithm", "MAE", "RMSE", "WAPE"]].round(2))
        sg = rs["forecast_significance"]
        if sg is not None:
            st.markdown("**Paired block-bootstrap significance** (positive = challenger better)")
            ui.show_df(sg.round(3))
        fi = json.loads((PATHS.research_results / "forecast_feature_importance.json").read_text()) if (PATHS.research_results / "forecast_feature_importance.json").exists() else {}
        if "C_RF" in fi:
            top = pd.DataFrame(fi["C_RF"][:15], columns=["feature", "importance"])
            st.plotly_chart(charts.bars(top, "feature", "importance", "Model C (Random Forest): most important features", horizontal=True, height=420, fmt=".3f"), width="stretch")
        st.markdown("#### 2. Can images help forecast a product that has no sales history (cold start)?")
        cs = rs["coldstart_metrics"]
        if cs is not None:
            lp = cs[cs["scheme"] == "leave_one_product_out"].sort_values("WAPE")
            ui.show_df(lp[["feature_set", "model", "MAE", "WAPE", "WAPE_ci_low", "WAPE_ci_high", "spearman", "R2_log"]].round(2))
            st.plotly_chart(charts.bars(lp.assign(label=lp["feature_set"] + " / " + lp["model"]), "label", "WAPE", "Leave-one-product-out WAPE (lower is better)", horizontal=True, height=360, fmt=".1f"), width="stretch")
        ui.note("Interpretation is in the generated report (Research & Model Evaluation). In this synthetic setting images carry limited extra signal beyond metadata for products with history; "
                "they help most for comparing designs and as a similarity signal for cold-start estimation. Real photographs may behave differently.")
