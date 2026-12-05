# Graphical abstract build guide

Both variants were generated and refined with Codex’s built-in `image_gen`. Variant B is the primary artwork and the source for the ACS export.

## Canvas and palette

Use a 2:1 white canvas (`#FFFFFF`) with a single horizontal band of illustration and open white space. Keep a clear margin around the artwork. If using halos in a BioRender rebuild, use feathered ice blue (`#EAF3F8`) and mint (`#D8F1E9`) behind individual icons at low opacity, with no border. Use regular-weight Arial or Helvetica and keep all text off the strokes and ribbons.

| Use | Hex |
| --- | --- |
| Text | `#243246` |
| Historical chemistry, model icon | `#637A94` |
| Later chemistry, assay dots | `#D89A49` |
| Falling rank ribbon | `#D26757` |
| Rising rank ribbon and DMTA loop | `#087F81` |
| Prediction band and optional mint halo | `#D8F1E9` |
| Optional ice-blue halo | `#EAF3F8` |
| Connector and unbounded interval | `#9BA7AE` |

## BioRender icon searches

| Exact search keyword | How to use the icon |
| --- | --- |
| `96-well plate` | Place a small isometric plate midway between the date motifs in A. The generated plate is a schematic. Use an 8 × 12 well asset for a faithful native BioRender rebuild. |
| `small molecule` | Use two distinguishable glossy heavy-atom connectivity motifs. Choose muted slate for the earlier motif and teal with amber accents for the later motif. |
| `decision tree` | In B, use a miniature branching tree beside the network icon as an example of the model families compared. |
| `neural network` | Show the frozen MLP and fully fine-tuned foundation model as distinct network icons in A. Pair a compact network with the tree in B. |
| `circular arrow` | Wrap the mint prediction band in a thin teal cycle for document-batched design–make–test–analyse feedback. |

## Variant A · Three-beat flow

Run a curved timeline from the slate molecule through the microplate to the teal and amber molecule. In the middle, cross a falling coral ribbon with a rising teal ribbon. Put the rank annotations beside the ribbon ends and the tau comparison below. Finish with the circular feedback arrow, a narrowing translucent mint prediction band, and two color-coded absolute coverage errors.

Copy (15 space-delimited items, including numerical labels) — `≤2021`, `≥2024`, `Frozen-MLP #1→#11`, `Full-FT #11→#1`, `τ 0.62→0.07`, `DMTA`, `Batched ACI`, `90% target`, `1.1/2.4 pp`.

The ranked curves depict the PPB Fu scaffold-to-strict-temporal example. MiniMol frozen MLP falls from 1 to 11 and MoLFormer-XL full fine-tuning rises from 11 to 1. The tau values summarize mean agreement across 11 endpoints for random versus scaffold and random versus strict temporal, respectively. The 1.1 and 2.4 values are mean absolute deviations from nominal 90% coverage, in percentage points, for Batched ACI and standard split conformal, respectively. The date thresholds apply to nine of the eleven endpoints.

## Variant B · Two-half editorial layout

Place the date line below the two molecule motifs. Leave a gap between the family icons and the crossing paths so the paths read as aggregate turnover. Use one low-contrast connector arrow to lead to the DMTA loop. Set the 90% target adjacent to the ribbon and set the infinity glyph over a pale, open dashed line outside the loop.

Copy (9 space-delimited items, including numerical labels and the infinity symbol) — `≤2021→≥2024`, `91% top-1 turnover`, `DMTA`, `Batched ACI`, `90%`, `∞`.

The 91% represents the ten of eleven endpoints whose random-split winner changes under strict temporal evaluation. The infinity symbol refers to unbounded intervals for the separate density-ratio method. Both figures use illustrative molecule, trajectory, ribbon and dot geometry.

## Files and export

| File | Pixels |
| --- | --- |
| `graphical_abstract_biorender_v2.png` | 1774 × 887 |
| `graphical_abstract_biorender_minimal.png` | 1774 × 887 |
| `graphical_abstract_biorender.png` | 1774 × 887, identical to Variant B |
| `graphical_abstract_biorender_acs.png` | 1950 × 1050, 600 DPI |

The raster exports normalize faint near-white neutral texture to white. For the ACS edition, proportionally scale Variant B to 1950 × 975 and center it vertically in the 1950 × 1050 white canvas. Padding is 37 px above and 38 px below. At 600 DPI, the canvas is 3.25 × 1.75 in.

Scientific references are the [manuscript draft](../work/jcim_manuscript/JCIM_MANUSCRIPT_DRAFT.md), [Supporting Information](../work/jcim_manuscript/SUPPORTING_INFORMATION.md), and [reviewer supplemental checks](../outputs/analysis/reviewer2_supplemental_checks.json).

## Exact built-in imagegen prompts

### Variant A initial generation

```text
Use case: scientific-educational
Create an original ultra-minimal BioRender-style graphical abstract for ACS JCIM, in a wide 2:1 landscape composition (16:9 acceptable). Compose three seamless visual beats along a single low horizontal band with approximately 45% open pure-white #FFFFFF canvas. White margins all around and clean whitespace between beats. Publication artwork with smooth rounded 2.5D shapes, extremely fine subtle shading inside objects, gentle highlights, and small soft borderless ice-blue and mint halos only if useful. Restrained color: slate #637A94, coral #D26757, teal #087F81, amber #D89A49, mint #D8F1E9, ink #243246, neutral gray #9BA7AE. No panels, frames, pills, headings, subtitles, watermark, gradient background, or text except the quoted labels below. Use small refined Arial-style regular lettering with strong contrast, generous clear space and no overprinting.

Left beat: an airy smoothly curved time arrow moves from one slate-blue small molecule through a tiny tilted isometric ADMET microplate to a clearly distinct teal/amber molecule. Use elegant glossy ball-and-stick molecular icons with clean connectivity and closed ring silhouettes, no visible element letters. These are illustrative, not identified compounds. Keep the plate restrained, a pale blue body with a regular tight grid of shallow wells, no text. Put “≤2021” by the old molecule and “≥2024” by the new molecule.

Middle beat: two very smooth thin, lightly shaded ribbons cross once in a clear X. Coral starts from a small frosted neural-network icon at upper left and ends lower right, with the text “Frozen-MLP #1→#11” adjacent to its lower end. Deep teal starts from a small graph-transformer icon at lower left and ends upper right, with “Full-FT #11→#1” adjacent to its upper end. Use clearly distinct network geometries. Put “τ 0.62→0.07” below the crossing in open whitespace. The tau is Greek lowercase τ. The two ribbons are specific examples, so omit all other trajectories and unlabeled rank markings.

Right beat: a slender circular teal arrow wraps a gently tightening translucent mint prediction ribbon containing a few deliberately schematic assay dots. The arrow follows the edge of the loop and has one clear arrowhead. Place “DMTA” on the outer side and “Batched ACI” inside a clear white gap, with “90% target” close to the prediction ribbon. Beneath, set “1.1/2.4 pp” on one baseline, with 1.1 in solid teal and 2.4 in readable muted gray. The pair expresses mean absolute coverage error in percentage points, so use no ± signs, extra percent signs, or extra chart annotations.

Render each quoted label verbatim, minus quotation marks, once. Preserve ≤, ≥, τ, #, →, both decimal points in the tau label, and both decimal points in the coverage errors. Fit every label comfortably inside the canvas.
```

### Variant A spacing and plate edit

```text
Use case: scientific-educational
Edit the supplied ACS JCIM graphical abstract. Keep its wide 2:1 landscape ratio, its three borderless beats, the two molecules with the same clean ring connectivity, the coral and teal X crossing in the same directions, the round feedback arrow and narrowing mint band, and precisely the same text. The main correction is to rebalance the composition: center the complete artwork vertically on a perfectly flat pure white #FFFFFF background with equal clean whitespace above and below, and generous left and right margins so no object sits near an edge. Keep the white canvas free of texture and use only soft internal shading on the icons. Set all wording in restrained, regular-weight Arial-style typography and put “Batched ACI” on a single line. Render the microplate as a small isometric 96-well plate with a uniform 8 by 12 grid of tiny recesses. Use the exact labels “≤2021”, “≥2024”, “Frozen-MLP #1→#11”, “Full-FT #11→#1”, “τ 0.62→0.07”, “DMTA”, “Batched ACI”, “90% target”, and “1.1/2.4 pp”. Keep the rank labels near their respective ribbon tips. Preserve color association: 1.1 teal and 2.4 neutral gray. No additional wording, frames, badges, background shapes or decorations.
```

### Variant A final plate edit

```text
Use case: scientific-educational
Make a localized microplate correction to the supplied wide scientific graphical abstract. Preserve the entire existing artwork, white margins, molecular icons, the X crossing, feedback ring, typography, and every existing glyph in place. Replace only the small pale-blue microplate between the two molecules with a recognizable standard 96-well assay plate drawn at the same scale and perspective. The plate's top face has eight rows of twelve circular wells in a uniform rectangular lattice, with the twelve-well rows parallel to its long edge. Make each well much smaller than the current ones so the complete grid fits naturally. Render the grid with restraint, no row or column labels. Preserve these nine exact labels: “≤2021”, “≥2024”, “Frozen-MLP #1→#11”, “Full-FT #11→#1”, “τ 0.62→0.07”, “DMTA”, “Batched ACI”, “90% target”, and “1.1/2.4 pp”. The entire background is flat #FFFFFF white.
```

### Variant B initial generation

```text
Use case: scientific-educational
Create one original ultra-clean BioRender-style graphical abstract for ACS JCIM in a wide landscape composition, preferably 2:1, with pure white #FFFFFF background. Two open editorial halves, separated only by breathing room and one simple sleek horizontal flow arrow, with approximately 45% empty white area. Keep the narrative on a horizontal band through the center and give it generous white margins. Render precise BioRender-style 2.5D shaded flat-vector graphics, rounded fine strokes, subtle inner shading and restrained gloss. Palette slate #637A94, muted amber #D89A49, soft coral #D26757, deep teal #087F81, transparent mint #D8F1E9, ink #243246 and quiet neutral gray #9BA7AE. Optional tiny feathered pale ice-blue and mint halos. No visible zone boundaries, boxes, cards, pills, borders, headings, decorative labels, gradients on the background, textures or watermark.

Left half: two compact glossy stylized ball-and-stick small molecules with distinct silhouettes, clean connections, coherent closed ring geometry, and no element letters evolve from cool slate to warm teal/amber. Beneath them use the single date line “≤2021→≥2024”. To the right of the molecules put a very small, crisp model icon pair (subtle branching tree and compact teal neural network) as a schematic of model families, followed by a clean single X of two smoothly crossing coral and teal curves. The icon pair floats before the crossing and does not label individual curves. Put the understated text “91% top-1 turnover” directly beneath the crossing. No additional arrows in this half.

Right half: a translucent mint-teal prediction ribbon that gently narrows around a few schematic assay dots, wrapped by a sleek circular arrow with a clean decisive teal arrowhead. The result should feel like a self-correcting loop and read clearly at journal thumbnail size. Use “DMTA” near the circular arrow, “Batched ACI” in a white pocket near the top of the ribbon, and “90%” adjacent to a small dashed target mark. A tiny pale-gray open dashed interval off to the side carries the label “∞”, visually separate from the mint ribbon, suggesting occasional unbounded intervals in an alternative method.

Use precisely the six quoted strings above, once each, and no other text. Render every character verbatim, including ≤, →, ≥, 91%, the hyphen in top-1, 90%, and ∞. Use light regular Arial-style lettering, ink-dark main labels, no typographic crowding, no decorative dots outside the diagrams, no title.
```

### Variant B final edit

```text
Use case: scientific-educational
Refine the supplied two-half ACS JCIM graphical abstract. Preserve its wide 2:1 format, model-icon pair, coral–teal X crossing, one central connector arrow, and mint prediction ribbon wrapped by a circular feedback arrow. Keep the typography and every label verbatim: “≤2021→≥2024”, “91% top-1 turnover”, “DMTA”, “Batched ACI”, “90%”, and “∞”. Give the entire composition more left and right breathing room by uniformly reducing the artwork just enough for even white margins, and use a perfectly flat pure white #FFFFFF background without any texture. Simplify the two molecules into distinct, clean glossy heavy-atom connectivity silhouettes. The slate icon is one closed six-member carbon ring with a two-atom chain from one vertex. The teal/amber icon is one closed six-member ring linked by one straight single connector to a separate closed five-member ring. Draw one smooth bond cylinder per connected pair, no parallel sticks, no hydrogens, and no detached or dangling cylinders. The icon geometry is schematic heavy-atom connectivity. At the right, replace the capped gray dashed interval with a faint short dashed line that fades at both ends, with “∞” above it. Preserve the existing detached placement of that symbol. No new text, shapes, boxes, headings, extra arrows or decoration.
```
