# DESIGN.md: Arah Visual SkillPath

Reading this as: an academic curriculum pathfinding workbench for students and examiners, in an editorial-cartography style, dial ENERGY 1 / RHYTHM 2 / MOTION 1.

## 1. Liveliness Dials
- **ENERGY 1 (Calm):** Analytical university workbench prioritized for reading dense course sequences, graph edges, and $f(n)=g(n)+h(n)$ tables without visual noise.
- **RHYTHM 2 (Balanced with deliberate breaks):** Alternates a compact summary strip, structured step sequence rows, an interactive DAG diagram, and comparative benchmark charts instead of repeating identical card grids.
- **MOTION 1 (Static / functional transitions only):** No entrance bounce or continuous animations; state feedback happens through immediate rendering and native hover/focus transitions.

## 2. Palette (2 Core Brand Colors + Neutral Base + 1 Deliberate Accent)
- **Neutral Canvas (`#F7F5F0`):** Warm paper ivory reduces glare during long study-plan reading and distinguishes the tool from sterile pure-white templates (R-01, R-29).
- **Neutral Surface (`#FFFFFF`) & Hairline (`#D6D1C7`):** Crisp panel surfaces and 1px structural borders separate workspace zones without heavy drop shadows (R-12).
- **Primary Ink (`#182026`) & Secondary Ink (`#4A5560`):** Verified at 15.14:1 and 6.98:1 contrast on `#F7F5F0`, exceeding WCAG AA 4.5:1 (R-25).
- **Core Brand Color (`#164E63`, Deep Petroleum Teal):** Used for the primary action button, active route nodes in the DAG, and primary headers (`9.11:1` white-on-teal contrast).
- **Deliberate Accent (`#B45309` / `#92400E` text, Burnt Amber):** Reserved strictly for the optimal A* step index marker, target skill nodes, and bottleneck warning callouts (never sprayed on every widget).
- **Error Surface (`#FEF2F2` background, `#7F1D1D` text, `9.16:1`):** Signals infeasible constraint states with explicit text explaining blocked prerequisite chains (R-27, C-4).

## 3. Typography & Reason (R-06, R-31)
- **Headings (`Source Serif 4`, fallback Georgia/serif):** Establishes an academic syllabus and editorial identity rather than a generic startup SaaS look.
- **Body & Controls (`IBM Plex Sans`, fallback system sans):** Neutral technical legibility at small table sizes (`14px` to `16px`).
- **Numeric Search Readouts (`IBM Plex Mono`, fallback monospace):** Applied strictly to $g(n)$, $h(n)$, $f(n)$, hours, and node counts so tabular numbers align vertically (never used for decorative terminal banners).

## 4. Layout, Spacing, Radius & Hierarchy Rules
- **Single Focal Point per Tab:** Tab 1 centers on the numbered learning sequence; Tab 2 centers on the DAG + A* expansion trace; Tab 3 centers on the algorithm benchmark chart and table.
- **No Nested Boxes:** Learning steps render as flat horizontal rows separated by 1px borders (`border-radius: 6px`), avoiding card-inside-card wrappers (R-12, R-14).
- **Radius Discipline (R-11):** `6px` for containers and inputs, `4px` for primary action buttons and skill tags; never uniform pill shapes on every component.
- **Accessibility & Touch Targets (R-03, R-32, R-39):** Minimum `44px` height on buttons and tab triggers, high-contrast `:focus-visible` outline (`#164E63` 2px solid), and responsive single-column stacking under mobile viewports.
- **Identity Motif:** Left-aligned tabular step index (`01`, `02`, `03`) paired with direct skill-acquisition tags (`+ Python`, `+ SQL`) that mirror the mathematical state transition $s' = s \cup \text{Add}(m)$.
