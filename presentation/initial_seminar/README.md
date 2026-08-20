# Argus initial seminar presentation

This directory contains the editable generation source for the MUET Computer
Systems Engineering Initial FYP Seminar deck.

## Inputs

- The frozen Argus charter and repository governance documents.
- The official MIMII DUE and MIMII DG records and DCASE Task 2 pages.
- `assets/cse_muet_header.png`, extracted unchanged from the user-supplied MUET
  FYP Proposal Proforma.
- The supplied SBBU seminar deck was used only to confirm section allocation,
  the 15-slide maximum, and the approximate 20-minute duration. Its branding
  and slide design were not reused.

## Regeneration

The source uses the bundled `@oai/artifact-tool` JavaScript package. In a Codex
presentation workspace where that package is available, run:

```powershell
node build_presentation.mjs `
  --output ..\..\outputs\presentations\Argus_Initial_Seminar_MUET.pptx `
  --qa <temporary-qa-directory>
```

Microsoft PowerPoint is then used to export the verified PPTX to PDF and PNGs.
The slide PNGs are combined into the final montage. Generated presentation,
PDF, image, and QA files belong under ignored `outputs/` or a temporary
workspace; they are not research-source artifacts.

## Source layout

- `build_presentation.mjs`: creates, renders, inspects, and exports the deck.
- `slides.mjs`: slide layouts and editable technical diagrams.
- `content.mjs`: audience-facing copy, references, and speaker notes.
- `theme.mjs`: MUET/CSE visual tokens and shared layout helpers.
- `assets/cse_muet_header.png`: authentic departmental masthead.

The deck deliberately contains no experimental performance, latency,
quantisation, or deployment result. All planned experiments use future tense.
