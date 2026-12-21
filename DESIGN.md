# DESIGN.md: Arah Visual SkillPath v2

Reading this as: an academic career-prediction and learning-gap workbench for students and examiners, in an editorial-cartography style, dial ENERGY 1 / RHYTHM 2 / MOTION 1.

## 1. Liveliness Dials
- **ENERGY 1 (Calm):** Analytical university workbench prioritized for reading predicted career probabilities, feature importance rankings, confusion matrices, and recommended course lists without visual noise.
- **RHYTHM 2 (Balanced with deliberate breaks):** Alternates a compact KPI strip, horizontal probability charts, skill-gap tag pairs, structured course rows, interpretability charts, and benchmark heatmaps instead of repeating identical card grids.
- **MOTION 1 (Static / functional transitions only):** No entrance bounce or continuous animations; state feedback happens through immediate rendering and native hover/focus transitions.

## 2. Palette (2 Core Brand Colors + Neutral Base + 1 Deliberate Accent)
- **Neutral Canvas (`#F7F5F0`):** Warm paper ivory reduces glare during long analysis sessions and distinguishes the tool from sterile pure-white templates.
- **Neutral Surface (`#FFFFFF`) & Hairline (`#D6D1C7`):** Crisp panel surfaces and 1px structural borders separate workspace zones without heavy drop shadows.
- **Primary Ink (`#182026`) & Secondary Ink (`#4A5560`):** Verified at 15.14:1 and 6.98:1 contrast on `#F7F5F0`, exceeding WCAG AA 4.5:1.
- **Core Brand Color (`#164E63`, Deep Petroleum Teal):** Used for the primary action button, top career probability bar, global feature importance bars, and matched skill tags.
- **Deliberate Accent (`#B45309` / `#92400E` text, Burnt Amber):** Reserved strictly for the #1 recommended course badge, active user feature explanation bars, grouped-CV comparison bars, and skill-gap tags.
- **Error Surface (`#FEF2F2` background, `#7F1D1D` text):** Signals incomplete user input or overly strict course filters with actionable instructions.

## 3. Typography & Reason
- **Headings (`Source Serif 4`, fallback Georgia/serif):** Establishes an academic workbench identity rather than a generic startup SaaS look.
- **Body & Controls (`IBM Plex Sans`, fallback system sans):** Neutral technical legibility at small table sizes (`14px` to `16px`).
- **Numeric Readouts (`IBM Plex Mono`, fallback monospace):** Applied strictly to probabilities, TF-IDF scores, hours, and model evaluation metrics so tabular numbers align vertically.

## 4. Layout, Spacing, Radius & Hierarchy Rules
- **Single Focal Point per Tab:** Tab 1 centers on career predictions, skill gaps, and complementary courses; Tab 2 centers on local & global feature importance plus Decision Tree rules; Tab 3 centers on model benchmarking, confusion matrix, and dataset audit findings.
- **No Nested Boxes:** Recommended courses render as flat horizontal rows separated by 1px borders (`border-radius: 6px`), avoiding card-inside-card wrappers.
- **Radius Discipline:** `6px` for containers and inputs, `4px` for primary action buttons and skill tags.
- **Accessibility & Touch Targets:** Minimum `44px` height on buttons and tab triggers, high-contrast `:focus-visible` outline (`#164E63` 2px solid), and responsive single-column stacking under mobile viewports.
- **Identity Motif:** Left-aligned tabular rank index (`01`, `02`, `03`) paired with direct matched-skill (`teal`) and skill-gap (`+ amber`) tags bridging ML career prediction to actionable learning.
