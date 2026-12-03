# MAS560 final report and conference presentation

| Material | Korean | English |
|---|---|---|
| Academic report, 21 pages | [Word](reports/MAS560_Report_KO.docx) · [PDF](reports/MAS560_Report_KO.pdf) | [Word](reports/MAS560_Report_EN.docx) · [PDF](reports/MAS560_Report_EN.pdf) |
| Conference presentation, 21 slides | [PowerPoint](slides/MAS560_Conference_KO.pptx) · [PDF](slides/MAS560_Conference_KO.pdf) | [PowerPoint](slides/MAS560_Conference_EN.pptx) · [PDF](slides/MAS560_Conference_EN.pdf) |
| Detailed speaker manuscript, 21 pages | [Word](scripts/MAS560_Speaker_Script_KO.docx) · [PDF](scripts/MAS560_Speaker_Script_KO.pdf) | [Word](scripts/MAS560_Speaker_Script_EN.docx) · [PDF](scripts/MAS560_Speaker_Script_EN.pdf) |
| LaTeX manuscript source | [Korean](reports/MAS560_Report_KO.tex) | [English](reports/MAS560_Report_EN.tex) |
| Text manuscript | [Korean](reports/MAS560_Report_KO.md) | [English](reports/MAS560_Report_EN.md) |

두 보고서는 같은 실험 수치와 해석을 사용합니다. 초록·서론·고찰·결론을 갖춘 간결한 논문형 연구보고서이며, 본문은 이전 프로젝트의 No.3 보고서처럼 **계산 조건 → 비교 지표 → 그림·수치표 → 해석**의 흐름을 따릅니다. 전장 그림 바로 아래에 해당 사례의 비교표를 배치했습니다. 발표자료는 본 발표 14장과 보충 자료 7장입니다. 머리말·꼬리말·쪽 번호를 넣지 않았고 소속·저자명을 임의로 만들지 않았습니다.

Both reports share the same evidence and scientific interpretation. Short-paper framing surrounds the earlier Section 3 report's results-led structure: settings, metrics, figures with numerical tables, and interpretation. The deck contains 14 main slides and 7 supplementary slides. There are no running headers, footers, page numbers, or invented affiliations.

**발표 원고:** 기계공학 비전공자를 대상으로 열유속·응력·변위, FEM, 연산자 학습과 변분 보정의 의미부터 설명합니다. 슬라이드별 화면 지시, 수치 해석, 해석의 한계, 다음 장 연결을 포함했습니다. 본 발표는 설명과 쉼을 포함해 약 25–27분이며 보충 7장은 질문 대응용입니다. 별도 Word/PDF와 PPT 발표자 노트에 같은 원고를 넣었습니다.

**Speaker manuscripts:** Detailed Korean and English explanations for an audience without a mechanical-engineering background. They include pointing cues, interpretation of numbers, limits of the claims, and transitions. Main slides allow approximately 25–27 minutes; the last seven slides support questions. The full manuscripts are embedded in PowerPoint speaker notes as well as supplied separately.

## Additional evidence and argument

The revised manuscript connects each research question to a matched experiment and its inference limits. It includes 23 tables and 9 figures: matched baseline extension, all four base models, A/B/C field metrics and validation trajectories, a thermal-invariance probe, all 24 paired fresh cases, 11 explicit extension inputs, and eight sensitivity runs on two development cases. Failure cases remain visible.

Full case/model summaries are in [all_case_summary.csv](data/all_case_summary.csv); additional source hashes and calculations are in [detail_evidence.json](data/detail_evidence.json). Validation trajectories are in [correction_validation.csv](data/correction_validation.csv). No training was rerun for this revision.

**PowerPoint speaker notes:** Every slide contains its complete KO or EN explanation, including all seven supplementary slides. Open PowerPoint **View → Notes** or Presenter View to read them.

**Slide PDFs:** Both 21-page PDFs are exported directly from the final PowerPoint decks, one slide per landscape page. Speaker notes remain in the PPTX; the separate speaker manuscript PDFs contain the full scripts. `verify_powerpoint.ps1` regenerates the slide PDFs and native previews.

## Editing

- **Word equations:** 15 native OMML equations; click and edit in Word. Tables are native Word tables.
- **PowerPoint equations:** 10 native Office Math equations per deck, converted from the LaTeX expressions in [slide_equations.json](data/slide_equations.json). Edit the equations directly in PowerPoint or change the LaTeX and regenerate.
- **PowerPoint charts:** 9 native charts per deck, each with an embedded Excel workbook. Right-click → Edit Data to change numbers; axes, legends, labels and colors are editable. Chart values are rounded to six decimals for Excel portability; full precision is in `data/evidence.json`.
- **PowerPoint tables:** 9 native tables per deck. Text, scientific geometry, and labels are editable objects.
- **Spatial figures:** [SVG](figures/) contains editable paths and text; PNG files are previews. Office embeds vector versions with outlined labels for consistent rendering. Use the text-preserving SVG to change labels, or regenerate from the CSV/NPZ to change color limits or data. These maps are not native Excel charts.
- **Data:** [evidence.json](data/evidence.json), [comparison CSV](data/comparison_percent.csv), [field CSV](data/field_fresh_OOD15_000.csv), and [loss medians](data/loss_100step_medians.csv).

한글 편집 방법: PPT의 정량 그래프는 우클릭 → **데이터 편집**으로 수정할 수 있습니다. 장 그림은 SVG에서 색상·문구를 수정하거나 원자료와 생성 코드로 다시 그립니다. 모델 비교에서는 같은 성분의 색 범위를 공통으로 유지해야 합니다. Word 수식은 이미지가 아니라 직접 편집 가능한 수식입니다.

## Regenerating the publication

Run from the repository root. Numerical experiments are **not rerun** by these scripts.

```powershell
python scripts/publication/prepare_evidence.py
python scripts/publication/draw_figures.py
python scripts/publication/prepare_detail.py
python scripts/publication/draw_detail.py
python scripts/publication/build_reports.py
python scripts/publication/export_latex.py
python scripts/publication/build_speaker_scripts.py
./scripts/publication/export_word_pdf.ps1
```

Python dependencies are in `scripts/publication/requirements.txt`. The Word builder needs the Office `MML2OMML.XSL` transform; set `MML2OMML_XSL` if Office is installed elsewhere. PDF export uses installed Word in a hidden COM session. The packaged LibreOffice renderer was unavailable on this Windows runtime, so PDF pages were rendered through Word and Poppler.

The `.tex` manuscripts use XeLaTeX and the Windows fonts named in the preamble. Their formulas share the Word source. The delivered PDFs were exported and checked in Word; a separate XeLaTeX compilation was not run on this workstation. LaTeX pagination may differ from Word.

PowerPoint creation uses the Codex bundled `@oai/artifact-tool` runtime. Set `CODEX_ARTIFACT_RUNTIME` and `CODEX_PRESENTATIONS_SKILL` to their installed locations when different from this workstation. Link `scripts/publication/node_modules` to the runtime package directory, then run:

```powershell
$env:PUBLICATION_BUILD_ID = 'new_revision'
& '<runtime>/node/bin/node.exe' scripts/publication/build_slides.mjs
./scripts/publication/verify_powerpoint.ps1
python scripts/publication/validate_publication.py
```

Use a new build ID each time because the finalizer preserves earlier staged files. Private render images and validation receipts remain under `runs/publication`, outside the committed deliverables.

## Presentation and color conventions

The presentation follows the scientific sequence of Elhareef and Wu's [ANS Student Conference 2022 PINN presentation](https://zwu1.org/wp-content/uploads/2025/05/73.-ANSStud2022_PINN_present.pdf): governing equations and geometry, model and computational settings, then plot-led results with quantitative comparison. Its logos, institutional identity, colors, and scientific figures were not copied.

The report and slides share [style.json](../scripts/publication/style.json): slate blue for B, teal for D, and muted tan for the no-neural control. Field maps use a common `viridis` scale within each component; signed differences use a symmetric blue–white–red scale. Legends and table labels identify the methods independently of color. Earlier archived experiment figures retain their original rendering.

## Evidence and scope

Evidence revision: **2ebb0b994ea0d8f168766963ad2e43c10ff87b52**. The figures were redrawn from this project's saved predictions and independent SciPy P1 FEM arrays. They are not copied paper figures. The source arrays, training runs, and checkpoints are unchanged.

Source-result hashes verify the saved bytes. Configuration files listed in `evidence.json` or `detail_evidence.json` under `source_text_lf` are hashed with LF line endings, matching Git's text normalization across Windows and Linux; their contents are otherwise unchanged.

The integrated report covers the baseline, first correction study, Chapter 4 variational correction, all eight components, actual point substitutions, no-neural control, timing, interface jumps, and FEM sensitivity. It distinguishes the earlier and latest fresh test sets. It does not claim that the frozen neural weights improved or that inference became faster.

The original numerical reproduction notebook remains at [Variational_Ritz_PINO.ipynb](../notebooks/Variational_Ritz_PINO.ipynb); full experiment commands are in [REPRODUCING](../docs/REPRODUCING.md).
