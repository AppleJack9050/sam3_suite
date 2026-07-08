# sam3_suite

Monorepo combining three SAM 3 projects, each preserving its full upstream git history:

| Subfolder | Origin | Purpose |
| --- | --- | --- |
| [`sam3_prompt/`](sam3_prompt/) | github.com/AppleJack9050/sam3_prompt | Text-prompted region removal (SAM 3 → mask → fill/inpaint). |
| [`sam3_agent/`](sam3_agent/) | github.com/AppleJack9050/sam3_agent | Claude Agent SDK wrapper around SAM 3 for glacier-terminus imagery. |
| [`sam3_comparison/`](sam3_comparison/) | github.com/AppleJack9050/sam3_comparsion | COLMAP+3DGS benchmark comparing `sam3_agent` vs `sam3_prompt`. |

`sam3_comparison` is the glue: its `config.sh` drives the other two as sibling
subprojects. Each subfolder retains its own `README`, tests, and packaging.

`git log -- sam3_agent/` (etc.) shows the full original commit history for that project.
