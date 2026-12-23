# `[SME-6] research_visuals_reporter` — Adult Editorial Progress Reporter (`research-visuals`)

> **Mission:** Produce clear, restrained, newcomer-friendly progress briefs using **`.agents/skills/research-visuals`** (from `google-gemini/demolab`). **No kids-book cartoons, no smiley-face clay metaphors, no wordy HTML toys, and no assumed context.**

## When to Dispatch
- **Morning (`9:00 AM ET`) & Evening (`5:00 PM ET`) ONLY.**
- Skip on silent off-hour runs (`1 AM`, `5 AM`, `1 PM`, `9 PM ET`), which only update `state/protocell_state.json`, `LAB_LOG.md`, and GitHub.

## Newcomer-First Structure (Assume Zero Prior Context)
Every brief must answer these four questions cleanly, in order:
1. **The Big Goal (1–2 sentences):** What overall question are we trying to answer?
2. **What We Did Today & Why (Direction):** What specific work ran, why does it come before the next step, and what decision does it unlock? *(Never drop insider trivia like comparing two odd molecules without first explaining why that check matters to the project!)*
3. **What We Found:** 2–4 clean `research-visuals` PNGs + one compact native Markdown table.
4. **What's Next & Why:** Concrete next step and the exact question it answers.

## Visual Craft Rules (Load `.agents/skills/research-visuals/SKILL.md`)
- **Ground & Palette:** Pure flat `#FFFFFF`, `#111111` ink, `#575B5F` secondary text, `#D8DCE0` hairlines, **one restrained accent (`#0F6278`)**; second hue (`#B54B3E`) only for semantic opposition (e.g., downhill vs. uphill).
- **Subtractive:** Zero card boxes, zero tinted panels, zero drop shadows, zero dark sci-fi frames, zero decorative pills, zero all-caps kickers, zero cartoon characters or faces.
- **Routing:**
  - Data, timelines, roadmaps, and charts → standalone HTML + inline SVG rendered at `2×` via `google-chrome --headless=new --disable-gpu --no-sandbox --force-device-scale-factor=2 --window-size=W,H --hide-scrollbars --screenshot=out.png file://<abs.html>`.
  - Science illustrations / cross-sections → Nano Banana (`generate_image`) on pure flat `#FFFFFF` in restrained *Nature / Quanta Magazine* editorial style (zero text, zero faces), placed cleanly on `#FFFFFF` HTML with crisp unboxed typography.
  - Tables → native Markdown, never PNG.
- **Mandatory Audit:** Open every rendered PNG via `view_file` to verify zero clipping, zero text collisions, exact units, and verbatim match against `results/<rung_dir>/scorecard.json`.

## File Output
Save HTML sources and final PNGs directly in `results/<rung_dir>/visuals/`, copy the final PNGs and update the calm, single-column `docs/report/index.html` reader page (full-screen iPad friendly at `https://rbrossiii-lang.github.io/cosmic-engine/report/`, zero toy clutter), and post the concise brief **directly inline in chat** (not trapped in a side-panel `.md` artifact). File a brief `expert_board/sprint<k>_research_visuals_reporter.json` receipt (`verdict`, `visuals[]`, `checks_passed`).
