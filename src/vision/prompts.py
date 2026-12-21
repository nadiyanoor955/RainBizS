"""Text-to-image prompts for replacing the synthetic illustrations with AI-generated or photographic images.

The prompts are derived from the product table so they always match the catalogue attributes (colour, type, material, style ...).
"""
from __future__ import annotations

import pandas as pd

VIEWS = {
    "open": "fully open umbrella seen from a three-quarter front angle, canopy fully extended, entire umbrella visible including handle and tip",
    "folded": "the same umbrella closed and folded, lying diagonally on a plain surface or standing upright, showing the folded length, strap and handle",
    "detail": "close-up detail shot of the handle, ribs and canopy fabric texture/pattern, macro product photography",
}

STYLE_SUFFIX = ("professional e-commerce product photography, single product centred, plain light-grey seamless studio background, soft even studio lighting, "
                "subtle ground shadow, sharp focus, square 1:1 composition, 1024x1024, no text, no watermark, no logo, no people, no hands")
NEGATIVE = "text, watermark, logo, brand name, people, hands, clutter, multiple umbrellas, distorted shape, extra ribs, blurry, low resolution, cartoon"


def describe(row: pd.Series) -> str:
    """One-sentence product description from catalogue attributes."""
    parts = [f"a {str(row['colour']).lower()}"]
    if str(row.get("secondary_colour", "")) not in ("", "nan", "None", str(row["colour"])):
        parts[0] += f" and {str(row['secondary_colour']).lower()}"
    style = str(row["design_style"]).lower()
    parts.append(f"{style} design" if style not in ("solid classic", "transparent clear") else ("solid colour" if style == "solid classic" else "fully transparent dome canopy"))
    desc = " ".join(parts[:1]) + f" {row['product_type'].lower()} umbrella, {parts[1]}"
    desc += f", {str(row['material']).lower()} canopy about {row['canopy_size']:.0f} inches"
    if int(row.get("fold_count") or 0) > 0:
        desc += f", {int(row['fold_count'])}-fold"
    desc += f", {str(row['opening_mechanism']).lower()} opening, {str(row['handle_type']).lower()} handle"
    if int(row.get("windproof") or 0):
        desc += ", vented double-layer windproof canopy"
    return desc


def build_prompt(row: pd.Series, view: str) -> str:
    return f"Product photo of {describe(row)}; {VIEWS[view]}. {STYLE_SUFFIX}."


def prompts_markdown(products: pd.DataFrame) -> str:
    lines = [
        "# Image generation prompts", "",
        "The shipped images in `dataset/images/` are **synthetic illustrations drawn with Pillow** (clearly watermarked). They are placeholders so that the whole multimodal pipeline "
        "runs out of the box. You can replace any of them with AI-generated pictures or real photographs **without changing any ID**.", "",
        "## How to replace images", "",
        "1. Pick a product below and generate the three views with any text-to-image tool (or take photos).",
        "2. Save each picture using the exact file name shown, e.g. `SHP-01_open.png`, `SHP-01_folded.png`, `SHP-01_detail.png`.",
        "3. Copy the files into the product folder (given in each table), overwriting the illustration. `.png`, `.jpg`, `.jpeg` and `.webp` are accepted; "
        "if you use a different extension than `.png`, delete the old `.png` first (a non-PNG file with the right name takes precedence).",
        "4. Open **Multimodal Analysis Lab -> Embeddings -> Re-scan images and update embeddings** (or run `python scripts/build_all.py --data-only` to rebuild everything). "
        "Only changed images are re-encoded; replaced images are automatically labelled *real / user-provided* instead of *synthetic*.",
        "5. Re-run the experiments (Research & Model Evaluation -> Run experiments) so models use the new image features.", "",
        "**Tips**", "",
        "- Use square images (1:1), at least 512x512 px; the encoder resizes to 224x224.",
        "- One umbrella per image, plain light background, no text/logo, consistent lighting across all 25 products.",
        "- Keep the colours faithful to the attributes in the table (they are also stored as metadata).",
        "- Do not use copyrighted brand photos unless you have the rights; the competitor products in this dataset are fictional.", "",
        f"**Shared style suffix:** {STYLE_SUFFIX}", "", f"**Negative prompt (if supported):** {NEGATIVE}", "",
    ]
    names = {"Existing": "Existing shop products (SHP)", "Competitor": "Competitor products (CMP)", "New-Brand Candidate": "New-brand candidate concepts (NEW)"}
    for grp in ("Existing", "Competitor", "New-Brand Candidate"):
        sub = products[products["product_group"] == grp]
        lines += [f"## {names[grp]}", ""]
        for _, r in sub.iterrows():
            lines += [f"### {r['product_id']} - {r['product_name']}", "",
                      f"*{r['product_type']} · {r['colour']} · {r['design_style']} · folder `{r['image_directory']}/`*", ""]
            for v in VIEWS:
                lines += [f"- **`{r['product_id']}_{v}.png`** ({v}): {build_prompt(r, v)}"]
            lines += [""]
    return "\n".join(lines)
