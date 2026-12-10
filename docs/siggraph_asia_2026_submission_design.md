# SIGGRAPH Asia 2026 — Technical Papers submission design

Scope: this note records (a) the page-budget rules that apply to our submission
and (b) the structural choices we made so the source tree matches those rules
without shuffling content at the last minute. It is deliberately short — the
authoritative source is the call for papers itself.

Sources consulted (April 2026):

- `https://asia.siggraph.org/2026/submissions/technical-papers/`
- `https://asia.siggraph.org/2026/submissions/submission-information/`

## Tracks

SIGGRAPH Asia runs two overlapping papers tracks. Authors pick one at
submission time; the track determines **where** the accepted paper is
published, not the review process.

| Track           | Publication venue                    | Page budget                                       |
|-----------------|--------------------------------------|---------------------------------------------------|
| Journal track   | ACM TOG, presented at the conference | No hard page cap; must be journal-quality length  |
| Conference track| ACM Conference Proceedings           | See dual-track rules below                        |
| Dual track      | Either (decided at acceptance)       | **≤ 7 pages body + unlimited refs + ≤ 2 fig pages** |

We submit **dual-track** so the acceptance committee can route the paper to
either venue. That forces us to live inside the conference-track budget, which
is the tightest of the three.

## Dual-track page budget (the hard rules)

- **Main body: ≤ 7 pages.** Everything except references and figures-only
  pages — intro, related work, method, results, discussion, conclusion,
  acknowledgments.
- **References: unlimited pages.** Counted separately, placed at the end of
  the main body.
- **Figures-only pages: ≤ 2.** Extra pages that hold **figures and captions
  only** — no body text, no tables. Typically used for large multi-panel
  figures that would break the column flow. Any text or table on these pages
  invalidates the page (it reverts to counting as body).
- **Appendix: not allowed in the main PDF.** Supplementary material goes in a
  separate supplementary PDF (or zip).
- **Representative image (teaser / hero):** a separate JPEG ≥ 1500 × 1200 px
  at 300 dpi, uploaded via the submission portal. Does **not** count against
  pages even when also rendered inside the paper via `\teaserfigure`.

Journal-track submissions have no hard cap but are expected to match journal
length (~12–25 pages). Conference-track only submissions have the same ≤ 7 + 2
rule as dual.

## What this means for us

Our repo layout reflects this directly:

```
paper/SIGGRAPH-techpaper-submission/
  sample-acmtog-SIGGRAPH-submission.tex   # main paper (≤ 7 + refs + ≤ 2 fig pages)
  supplementary.tex                        # appendix + complementary analyses
  complementary.tex                        # included by supplementary.tex
  figures/hero_ll_happy.jpg                # also submitted separately as teaser
  references.bib
```

### Main paper — what stays

| Piece                                     | Where it lives                     | Why                                   |
|-------------------------------------------|------------------------------------|---------------------------------------|
| Teaser / hero figure                      | `\teaserfigure` before `\maketitle`| Doesn't count, sets up the story      |
| Introduction, related work, method, results, discussion, conclusion | Body, pages 1–7 | Standard TOG flow               |
| Author contributions, acknowledgments     | End of body                        | Short; keeps footer clean             |
| References                                | After body                         | Unlimited                             |
| Figure 5 `figure_one_anim` (head/spine + EE) | Figures-only page 1             | Large panel, doesn't fit in column    |
| Figure 6 `fig:fidelity_violin`            | Figures-only page 2                | Large violin across methods           |

Two figures-only pages is the hard cap, so those slots are reserved for the
two widest composites. All inline figures (teaser, Fig 1 training pipeline,
Fig 2 AFI bar, Table 1, Fig 3 losses) stay inside the 7-page body.

### Supplementary — what moved out

Everything below used to live behind `\appendix` in the main PDF. Under the
dual-track rules an appendix is not allowed, so each block moved verbatim to
`supplementary.tex`:

- Architecture & training decisions (software stack, event-based training,
  hybrid reward rationale, per-animation challenges). Hybrid reward retains
  `\label{hybrid-rewards}` because the Discussion cites it.
- Animation-fidelity metric discussion (best / worst motions, choice of
  metrics).
- `\input{complementary}` — cross-paper metric landscape table, AFI vs NPSS,
  foot-contact correlation heatmap, jitter vs AFI scatter, per-motion detail
  on three diverse references, retargeting-fidelity table.

The supplementary PDF builds standalone (its own preamble, `\maketitle`, and
`\bibliography`), so referees can read it without the main PDF.

### Layout constraints that bit us

- **Table 1 must not contain `\includegraphics`.** LaTeX allows it, but
  mixing a rendered bar chart inside a `\begin{table}` produces two captions
  (table caption + floating image), confuses the List of Figures, and makes
  the image float separately from the number labels. Fix: pull the bar chart
  out into its own `\begin{figure}` (Fig 2, `fig:afi_bars`) right before the
  table.
- **One duplicate bib key.** `references.bib` had both
  `peng_deepmimic:_2018` and `Peng:2018:DeepMimic`. Both were cited in the
  main tex, producing two "DeepMimic 2018" entries in the bibliography.
  Unified on `peng_deepmimic:_2018` across main and supplementary. Several
  similar twins exist (`zhang_add_2025` / `Zhang:2025:ADD`,
  `peng_amp_2021` / `Peng:2021:AMP`) but are only cited once each, so
  they're harmless until we edit one.
- **Anonymous + review options.** We build with
  `\documentclass[acmtog,anonymous,review]{acmart}`. `anonymous` strips
  author block and acknowledgments in the submission build; `review`
  enables line numbers and 1.5× line spacing. Final camera-ready will drop
  both.

### Representative image (hero) spec

Output spec for the portal upload:

- Format: JPEG, sRGB, quality ≥ 95.
- Aspect: 16:9. Default render is 1920 × 1080, which exceeds the portal
  minimum of 1500 × 1200 in pixel count and matches the page width when
  embedded as `\teaserfigure`. For a 300-dpi variant pass
  `--samples 256 --width 3840 --height 2160` to `render_hero_figure.py`.
- Composition: profile-leaning oblique 3/4 view. Camera placement is
  `hips_end + walk_dir * 4.0 - side * 5.6` at eye height (1.75 m) with a
  64 mm lens. The frame is shifted via Blender's per-camera offsets
  (`shift_x = -0.08`, `shift_y = -0.02`) so the procession sits in the
  lower-left of the canvas without clipping the leftmost (latest, t = 3 s)
  snapshot or the front character's feet.
- Content: 7 timestamped snapshots of the deployed policy at 0.5 s intervals,
  rendered with the LL FBX skinned mesh + PBR materials (`Female_MAT01..03`).
  REF kinematic ghosts at the same timestamps are overlaid behind, body
  meshes at α ≈ 0.10 and the dense hair mesh (`Bun`) at a separate α ≈ 0.025
  so it reads as silhouette rather than a stacked-triangles blob. Freestyle
  silhouette outlines run only over the ghost collection.
- Floor: shader-based infinite grid (0.5 m fine, 1.0 m bold) with a radial
  alpha fade past 12 m so the plane edge never appears.
- Lighting: warm 30°-tilt sun (≈2.2 W) plus cool counter-fill (≈0.4 W);
  white world background blends into the paper canvas.
- Caption: report the composite animation fidelity index (AFI) on the clip.

### Build

```bash
tectonic -X compile paper/SIGGRAPH-techpaper-submission/sample-acmtog-SIGGRAPH-submission.tex
tectonic -X compile paper/SIGGRAPH-techpaper-submission/supplementary.tex
```

Both PDFs must build cleanly before submission; tectonic handles bib + reruns
automatically.

## Current status

- Main PDF: 11 total pages = 8 body + 1 refs overlap + 2 refs + 2 figures-only.
  **Body is currently 8 pages → must be trimmed to 7** before submission.
  Simplest wins: collapse the numbered-list conclusions, shorten "Future work"
  to a paragraph, fold "Author Contributions" into acknowledgments.
- Supplementary PDF: 6 pages. No cap applies.
- Representative image: rendered at `figures/hero_ll_happy.jpg` (1920 × 1080,
  16:9). Skinned-mesh + pose pipeline matches the sagittal renderer; PBR
  materials, ghost-hair α, and frame-shift composition are documented in the
  hero spec above. Bump samples + resolution for the 300-dpi portal variant.
