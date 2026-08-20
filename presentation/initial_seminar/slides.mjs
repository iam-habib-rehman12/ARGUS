import {
  addBox,
  addBulletList,
  addChip,
  addHeader,
  addNumberedItem,
  addRightArrow,
  addRule,
  addText,
  C,
  FONT,
  setNotes,
} from "./theme.mjs";
import {
  datasets,
  literature,
  notes,
  objectives,
  outline,
  project,
  references,
} from "./content.mjs";

function node(slide, left, top, width, height, title, subtitle, fill, accent) {
  addBox(slide, { left, top, width, height }, fill, {
    line: { style: "solid", fill: accent, width: 1.5 },
    borderRadius: "rounded-xl",
  });
  addText(
    slide,
    title,
    { left: left + 12, top: top + 16, width: width - 24, height: 30 },
    { fontSize: 20, bold: true, color: C.navy2, alignment: "center" },
  );
  if (subtitle) {
    addText(
      slide,
      subtitle,
      { left: left + 12, top: top + 51, width: width - 24, height: height - 62 },
      { fontSize: 17, color: C.muted, alignment: "center", verticalAlignment: "middle" },
    );
  }
}

function labelCircle(slide, left, top, label, fill = C.teal) {
  const circle = slide.shapes.add({
    geometry: "ellipse",
    position: { left, top, width: 54, height: 54 },
    fill,
    line: { style: "solid", fill, width: 0 },
  });
  circle.text = label;
  circle.text.style = {
    typeface: FONT,
    fontSize: 18,
    bold: true,
    color: C.white,
    alignment: "center",
    verticalAlignment: "middle",
    insets: { left: 0, right: 0, top: 0, bottom: 0 },
  };
}

function addTitleSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  slide.background.fill = C.white;
  slide.shapes.add({
    geometry: "rect",
    position: { left: 0, top: 0, width: 24, height: 720 },
    fill: C.navy,
    line: { style: "solid", fill: C.navy, width: 0 },
  });
  slide.shapes.add({
    geometry: "rect",
    position: { left: 24, top: 0, width: 10, height: 720 },
    fill: C.cyan,
    line: { style: "solid", fill: C.cyan, width: 0 },
  });
  slide.images.add({
    blob: logoBytes,
    contentType: "image/png",
    alt: "MUET Department of Computer Systems Engineering masthead",
    fit: "contain",
    position: { left: 72, top: 36, width: 465, height: 124 },
  });
  addChip(slide, project.seminar.toUpperCase(), 905, 50, 300, C.cyanPale, C.navy);
  addText(
    slide,
    project.title,
    { left: 76, top: 190, width: 1120, height: 185 },
    { fontSize: 44, bold: true, color: C.navy2, lineSpacing: 0.94, verticalAlignment: "middle" },
    "deck-title",
  );
  addRule(slide, 76, 392, 1120, C.cyan, 3);
  addText(
    slide,
    project.group,
    { left: 76, top: 418, width: 160, height: 30 },
    { fontSize: 20, bold: true, color: C.teal },
  );
  addText(
    slide,
    "PROJECT TEAM",
    { left: 76, top: 470, width: 160, height: 22 },
    { fontSize: 14, bold: true, color: C.muted },
  );
  project.students.forEach((student, index) => {
    addText(
      slide,
      student,
      { left: 76, top: 503 + index * 38, width: 520, height: 30 },
      { fontSize: 21, color: C.ink },
    );
  });
  addText(
    slide,
    "SUPERVISOR",
    { left: 746, top: 470, width: 180, height: 22 },
    { fontSize: 14, bold: true, color: C.muted },
  );
  addText(
    slide,
    project.supervisor,
    { left: 746, top: 503, width: 450, height: 36 },
    { fontSize: 24, bold: true, color: C.navy },
  );
  addText(
    slide,
    "Mehran University of Engineering and Technology, Jamshoro",
    { left: 746, top: 550, width: 450, height: 28 },
    { fontSize: 18, color: C.muted },
  );
  addRule(slide, 76, 660, 1120, C.line, 1);
  addText(
    slide,
    "INITIAL SEMINAR | GROUP 04",
    { left: 76, top: 674, width: 420, height: 18 },
    { fontSize: 13, bold: true, color: C.muted },
  );
  addText(
    slide,
    "01",
    { left: 1146, top: 670, width: 50, height: 24 },
    { fontSize: 15, bold: true, color: C.navy, alignment: "right" },
  );
  setNotes(slide, notes[0]);
}

function addOutlineSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "Presentation roadmap", 2, logoBytes);
  addText(
    slide,
    "We move from the practical monitoring problem to the evidence needed to answer it.",
    { left: 56, top: 126, width: 1120, height: 36 },
    { fontSize: 24, color: C.muted },
  );
  const positions = [
    [70, 190],
    [455, 190],
    [840, 190],
    [70, 390],
    [455, 390],
    [840, 390],
  ];
  outline.forEach((item, index) => {
    const [left, top] = positions[index];
    labelCircle(slide, left, top, String(index + 1).padStart(2, "0"), index < 3 ? C.teal : C.navy);
    addText(
      slide,
      item,
      { left: left + 72, top: top - 2, width: 270, height: 60 },
      { fontSize: 23, bold: true, color: C.ink, verticalAlignment: "middle" },
    );
    if (index < 5) addRule(slide, left + 72, top + 73, 270, C.line, 1);
  });
  setNotes(slide, notes[1]);
}

function addWhatIsArgusSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "Argus learns normal sound and scores deviation", 3, logoBytes);
  const labels = [
    ["MACHINE", "operating sound", C.greenPale, C.green],
    ["MICROPHONE", "captured audio", C.cyanPale, C.cyan],
    ["AI MODEL", "normal behaviour", C.tealPale, C.teal],
    ["SCORE", "degree of deviation", C.cyanPale, C.cyan],
    ["RECOMMEND", "inspection if unusual", C.greenPale, C.green],
  ];
  const start = 64;
  const width = 196;
  const gap = 37;
  labels.forEach((entry, index) => {
    if (index < labels.length - 1) {
      addRightArrow(slide, start + width + index * (width + gap) + 6, 265, 26, 22, C.cyan);
    }
  });
  labels.forEach((entry, index) => {
    const [title, subtitle, fill, accent] = entry;
    node(slide, start + index * (width + gap), 205, width, 145, title, subtitle, fill, accent);
  });
  addBox(slide, { left: 118, top: 402, width: 470, height: 142 }, C.tealPale, {
    line: { style: "solid", fill: C.teal, width: 1.5 },
  });
  addText(slide, "OUTPUT", { left: 146, top: 426, width: 120, height: 24 }, {
    fontSize: 16,
    bold: true,
    color: C.teal,
  });
  addText(
    slide,
    "Normal or acoustically unusual behaviour\n+ an anomaly score",
    { left: 146, top: 461, width: 400, height: 64 },
    { fontSize: 23, bold: true, color: C.navy2, verticalAlignment: "middle" },
  );
  addBox(slide, { left: 692, top: 402, width: 470, height: 142 }, C.redPale, {
    line: { style: "solid", fill: C.red, width: 1.5 },
  });
  addText(slide, "NOT THE OUTPUT", { left: 720, top: 426, width: 180, height: 24 }, {
    fontSize: 16,
    bold: true,
    color: C.red,
  });
  addText(
    slide,
    "Exact fault type, remaining life\nor guaranteed failure prediction",
    { left: 720, top: 461, width: 400, height: 64 },
    { fontSize: 23, bold: true, color: C.navy2, verticalAlignment: "middle" },
  );
  addText(
    slide,
    "System message: Machine sound is unusual; inspection is recommended.",
    { left: 152, top: 586, width: 976, height: 36 },
    { fontSize: 24, bold: true, color: C.navy, alignment: "center" },
  );
  setNotes(slide, notes[2]);
}

function addMotivationSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "Acoustic monitoring also captures the environment", 4, logoBytes);
  addText(
    slide,
    "Why listen?",
    { left: 56, top: 130, width: 230, height: 38 },
    { fontSize: 29, bold: true, color: C.navy2 },
  );
  addBulletList(
    slide,
    [
      "Microphones are inexpensive and non-invasive.",
      "Audio can be processed locally on an edge computer.",
      "Monitoring may be more accessible in labs and smaller facilities.",
    ],
    { left: 60, top: 186, width: 480 },
    { fontSize: 21, gap: 66, accent: C.green },
  );
  addBox(slide, { left: 585, top: 145, width: 270, height: 365 }, C.greenPale, {
    line: { style: "solid", fill: C.green, width: 1.5 },
  });
  addText(slide, "CONTROLLED", { left: 610, top: 172, width: 220, height: 30 }, {
    fontSize: 20,
    bold: true,
    color: C.green,
    alignment: "center",
  });
  labelCircle(slide, 693, 225, "M", C.green);
  addText(slide, "Machine sound", { left: 620, top: 292, width: 200, height: 28 }, {
    fontSize: 22,
    bold: true,
    color: C.navy2,
    alignment: "center",
  });
  addChip(slide, "low interference", 633, 356, 175, C.white, C.green);
  addText(
    slide,
    "The acoustic scene is relatively stable.",
    { left: 615, top: 415, width: 210, height: 55 },
    { fontSize: 19, color: C.muted, alignment: "center", verticalAlignment: "middle" },
  );
  addBox(slide, { left: 889, top: 145, width: 335, height: 365 }, C.amberPale, {
    line: { style: "solid", fill: C.amber, width: 1.5 },
  });
  addText(slide, "REAL ENVIRONMENT", { left: 914, top: 172, width: 285, height: 30 }, {
    fontSize: 20,
    bold: true,
    color: C.amber,
    alignment: "center",
  });
  labelCircle(slide, 1029, 225, "M", C.navy);
  const noises = [
    ["people", 923, 296],
    ["fans", 1043, 296],
    ["traffic", 1114, 296],
    ["mic response", 945, 353],
    ["load / speed", 1081, 353],
  ];
  noises.forEach(([label, left, top], index) =>
    addChip(slide, label, left, top, index < 3 ? 95 : 120, C.white, C.amber),
  );
  addText(
    slide,
    "Machine sound is mixed with changing conditions.",
    { left: 925, top: 430, width: 263, height: 55 },
    { fontSize: 19, color: C.muted, alignment: "center", verticalAlignment: "middle" },
  );
  addBox(slide, { left: 56, top: 552, width: 1168, height: 72 }, C.cyanPale, {
    line: { style: "solid", fill: C.cyan, width: 1 },
  });
  addText(
    slide,
    "Low-cost sensing is useful only if normal environmental change does not become a false alarm.",
    { left: 90, top: 571, width: 1100, height: 34 },
    { fontSize: 23, bold: true, color: C.navy2, alignment: "center" },
  );
  setNotes(slide, notes[3]);
}

function addProblemSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "Domain shift can make models learn the environment", 5, logoBytes);
  const x1 = 72;
  const x2 = 455;
  const x3 = 838;
  addRightArrow(slide, 350, 257, 70, 28, C.cyan);
  addRightArrow(slide, 733, 257, 70, 28, C.amber);
  node(slide, x1, 190, 270, 165, "SOURCE DOMAIN", "Training conditions\nknown microphone and noise", C.tealPale, C.teal);
  node(slide, x2, 190, 270, 165, "DOMAIN SHIFT", "noise | speed/load | microphone\nrecording environment", C.amberPale, C.amber);
  node(slide, x3, 190, 330, 165, "UNSEEN TARGET DOMAIN", "Normal machine behaviour may sound different\nwithout being a fault", C.cyanPale, C.cyan);
  addText(
    slide,
    "A model that performs well in training conditions may still fail operationally.",
    { left: 90, top: 390, width: 1090, height: 40 },
    { fontSize: 26, bold: true, color: C.navy2, alignment: "center" },
  );
  const consequences = [
    ["MISSED ANOMALIES", "abnormal audio receives a low score", C.redPale, C.red],
    ["EXCESS FALSE ALARMS", "normal target audio receives a high score", C.amberPale, C.amber],
    ["POOR TARGET PERFORMANCE", "source success does not transfer", C.cyanPale, C.cyan],
  ];
  consequences.forEach((entry, index) => {
    const [title, subtitle, fill, accent] = entry;
    node(slide, 66 + index * 398, 465, 350, 108, title, subtitle, fill, accent);
  });
  addText(
    slide,
    "Research challenge: remain useful under unseen conditions without training on target anomalies.",
    { left: 96, top: 608, width: 1088, height: 30 },
    { fontSize: 22, bold: true, color: C.teal, alignment: "center" },
  );
  setNotes(slide, notes[4]);
}

function addLiteratureSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "Prior work defines the benchmark for Argus", 6, logoBytes);
  const cols = [56, 122, 382, 780, 1224];
  const widths = [66, 260, 398, 444];
  const headerTop = 132;
  const headerHeight = 48;
  const headers = ["REF.", "WORK", "MAIN CONTRIBUTION", "RELEVANCE TO ARGUS"];
  headers.forEach((header, index) => {
    slide.shapes.add({
      geometry: "rect",
      position: { left: cols[index], top: headerTop, width: widths[index], height: headerHeight },
      fill: C.navy,
      line: { style: "solid", fill: C.white, width: 1 },
    });
    addText(
      slide,
      header,
      { left: cols[index] + 9, top: headerTop + 5, width: widths[index] - 18, height: 38 },
      { fontSize: 16, bold: true, color: C.white, verticalAlignment: "middle", alignment: index === 0 ? "center" : "left" },
    );
  });
  literature.forEach((row, rowIndex) => {
    const top = 180 + rowIndex * 132;
    const fill = rowIndex % 2 === 0 ? C.pale : C.white;
    [row.ref, row.work, row.contribution, row.relevance].forEach((value, colIndex) => {
      slide.shapes.add({
        geometry: "rect",
        position: { left: cols[colIndex], top, width: widths[colIndex], height: 132 },
        fill,
        line: { style: "solid", fill: C.line, width: 1 },
      });
      addText(
        slide,
        value,
        { left: cols[colIndex] + 12, top: top + 12, width: widths[colIndex] - 24, height: 108 },
        {
          fontSize: colIndex === 0 ? 19 : colIndex === 1 ? 18 : 17,
          bold: colIndex < 2,
          color: colIndex === 0 ? C.teal : C.ink,
          alignment: colIndex === 0 ? "center" : "left",
          verticalAlignment: "middle",
        },
      );
    });
  });
  addText(
    slide,
    "Verified sources [1]-[3]. Full citations on slide 15; no benchmark result is claimed here.",
    { left: 58, top: 591, width: 980, height: 24 },
    { fontSize: 15, color: C.muted },
  );
  setNotes(slide, notes[5]);
}

function addGapSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "Argus links robustness, generalisation and edge efficiency", 7, logoBytes);
  const steps = [
    ["ACOUSTIC ASD", "learn normal sound", C.greenPale, C.green],
    ["KNOWN CONDITIONS", "works where trained", C.tealPale, C.teal],
    ["DOMAIN / NOISE SHIFT", "performance may degrade", C.amberPale, C.amber],
    ["EDGE CONSTRAINTS", "size and latency matter", C.cyanPale, C.cyan],
    ["ARGUS STUDY", "controlled evidence", C.greenPale, C.green],
  ];
  steps.forEach((entry, index) => {
    if (index < steps.length - 1) addRightArrow(slide, 280 + index * 231, 212, 28, 22, C.cyan);
  });
  steps.forEach((entry, index) => {
    const [title, subtitle, fill, accent] = entry;
    node(slide, 56 + index * 231, 162, 195, 125, title, subtitle, fill, accent);
  });
  addText(slide, "CENTRAL RESEARCH QUESTION", { left: 118, top: 342, width: 360, height: 26 }, {
    fontSize: 17,
    bold: true,
    color: C.teal,
  });
  addBox(slide, { left: 90, top: 380, width: 1100, height: 180 }, C.navy, {
    line: { style: "solid", fill: C.navy, width: 0 },
    borderRadius: "rounded-xl",
  });
  addText(
    slide,
    "Can noise augmentation, normal-only domain-generalised representation learning and model compression produce an acoustic anomaly detector that retains useful source-to-target performance while running reliably on a low-cost edge device?",
    { left: 135, top: 410, width: 1010, height: 120 },
    { fontSize: 30, bold: true, color: C.white, alignment: "center", verticalAlignment: "middle", lineSpacing: 1.02 },
  );
  addText(
    slide,
    "This is a testable question, not a claim of completed success or publication-level novelty.",
    { left: 160, top: 596, width: 960, height: 28 },
    { fontSize: 19, color: C.muted, alignment: "center" },
  );
  setNotes(slide, notes[6]);
}

function addObjectivesSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "Objectives make the study measurable", 8, logoBytes);
  addBox(slide, { left: 56, top: 127, width: 1168, height: 82 }, C.cyanPale, {
    line: { style: "solid", fill: C.cyan, width: 1 },
  });
  addText(slide, "AIM", { left: 82, top: 145, width: 70, height: 22 }, {
    fontSize: 16,
    bold: true,
    color: C.teal,
  });
  addText(
    slide,
    "Design, implement and rigorously evaluate a noise-robust, domain-generalised acoustic anomaly detector for low-cost edge monitoring.",
    { left: 160, top: 140, width: 1018, height: 50 },
    { fontSize: 24, bold: true, color: C.navy2, verticalAlignment: "middle" },
  );
  const leftX = 70;
  const rightX = 655;
  objectives.slice(0, 4).forEach((objective, index) =>
    addNumberedItem(slide, index + 1, objective, leftX, 246 + index * 86, 510, C.teal),
  );
  objectives.slice(4).forEach((objective, index) =>
    addNumberedItem(slide, index + 5, objective, rightX, 246 + index * 86, 520, C.navy),
  );
  setNotes(slide, notes[7]);
}

function addMethodSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "Validity comes before model complexity", 9, logoBytes);
  const stages = [
    ["GOVERN DATA", "manifest\nsplit rules", C.greenPale, C.green],
    ["PREPROCESS", "load | validate\nwindow | log-mel", C.cyanPale, C.cyan],
    ["REPRESENT", "audio features\nlearned embeddings", C.tealPale, C.teal],
    ["COMPARE", "same split\nsame evaluator", C.cyanPale, C.cyan],
    ["STRESS-TEST", "noise + domain\ncontrolled ablations", C.amberPale, C.amber],
    ["EVALUATE", "source | target\nthreshold + edge", C.greenPale, C.green],
  ];
  stages.forEach((entry, index) => {
    if (index < stages.length - 1) addRightArrow(slide, 236 + index * 194, 202, 24, 20, C.cyan);
  });
  stages.forEach((entry, index) => {
    const [title, subtitle, fill, accent] = entry;
    node(slide, 56 + index * 194, 147, 170, 128, title, subtitle, fill, accent);
  });
  addBox(slide, { left: 56, top: 306, width: 755, height: 196 }, C.pale, {
    line: { style: "solid", fill: C.line, width: 1 },
  });
  addText(slide, "Models compared through the same evaluation path", { left: 82, top: 327, width: 700, height: 32 }, {
    fontSize: 22,
    bold: true,
    color: C.navy2,
  });
  const modelLabels = ["Sanity score", "One-Class SVM", "Autoencoder", "Pretrained + distance", "Compact CNN / embedding"];
  modelLabels.forEach((label, index) => {
    addChip(slide, label, 82 + (index % 3) * 222, 380 + Math.floor(index / 3) * 58, index === 4 ? 208 : 198, index === 4 ? C.greenPale : C.white, index === 4 ? C.green : C.navy);
  });
  addBox(slide, { left: 838, top: 306, width: 386, height: 196 }, C.navy, {
    line: { style: "solid", fill: C.navy, width: 0 },
  });
  addText(slide, "EVIDENCE SAVED", { left: 868, top: 329, width: 320, height: 26 }, {
    fontSize: 18,
    bold: true,
    color: C.cyan,
    alignment: "center",
  });
  addText(
    slide,
    "scores + metrics\nconfig + seed + commit\nmanifest + split version\nsource and target reports",
    { left: 876, top: 374, width: 310, height: 105 },
    { fontSize: 21, color: C.white, alignment: "center", verticalAlignment: "middle", lineSpacing: 1.12 },
  );
  addRightArrow(slide, 472, 558, 45, 25, C.cyan);
  addRightArrow(slide, 761, 558, 45, 25, C.cyan);
  addChip(slide, "Frozen candidate", 260, 551, 200, C.tealPale, C.teal);
  addChip(slide, "ONNX / INT8", 532, 551, 210, C.cyanPale, C.navy);
  addChip(slide, "Measured edge prototype", 820, 551, 250, C.greenPale, C.green);
  addText(
    slide,
    "No final-test tuning. No random window-level split. No changing preprocessing to favour one model.",
    { left: 120, top: 615, width: 1040, height: 28 },
    { fontSize: 18, bold: true, color: C.red, alignment: "center" },
  );
  setNotes(slide, notes[8]);
}

function addDatasetsSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "Each dataset has one experimental role", 10, logoBytes);
  const xs = [56, 176, 455, 810];
  const ws = [120, 279, 355, 414];
  const headers = ["TIER", "DATASET", "ROLE", "GOVERNANCE GUARDRAIL"];
  headers.forEach((header, index) => {
    slide.shapes.add({
      geometry: "rect",
      position: { left: xs[index], top: 132, width: ws[index], height: 44 },
      fill: C.navy,
      line: { style: "solid", fill: C.white, width: 1 },
    });
    addText(slide, header, { left: xs[index] + 9, top: 139, width: ws[index] - 18, height: 30 }, {
      fontSize: 15,
      bold: true,
      color: C.white,
      alignment: index === 0 ? "center" : "left",
      verticalAlignment: "middle",
    });
  });
  datasets.forEach((row, rowIndex) => {
    const top = 176 + rowIndex * 94;
    const fill = rowIndex === 0 ? C.greenPale : rowIndex % 2 ? C.white : C.pale;
    const values = [row.tier, row.name, row.role, row.guardrail];
    values.forEach((value, colIndex) => {
      slide.shapes.add({
        geometry: "rect",
        position: { left: xs[colIndex], top, width: ws[colIndex], height: 94 },
        fill,
        line: { style: "solid", fill: C.line, width: 1 },
      });
      addText(slide, value, { left: xs[colIndex] + 11, top: top + 10, width: ws[colIndex] - 22, height: 74 }, {
        fontSize: colIndex === 0 ? 14 : colIndex === 1 ? 19 : 17,
        bold: colIndex < 2,
        color: colIndex === 0 ? C.teal : C.ink,
        alignment: colIndex === 0 ? "center" : "left",
        verticalAlignment: "middle",
      });
    });
  });
  addBox(slide, { left: 56, top: 578, width: 1168, height: 65 }, C.cyanPale, {
    line: { style: "solid", fill: C.cyan, width: 1 },
  });
  addText(
    slide,
    "Primarily normal training data  |  recording-level split  |  final test isolated from model selection and threshold fitting",
    { left: 86, top: 595, width: 1108, height: 32 },
    { fontSize: 21, bold: true, color: C.navy2, alignment: "center" },
  );
  setNotes(slide, notes[9]);
}

function addEvaluationSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "Evaluation covers detection, transfer and cost", 11, logoBytes);
  const blocks = [
    ["DETECTION", "ROC-AUC\npartial AUC\nprecision | recall | F1", C.greenPale, C.green],
    ["OPERATIONAL ROBUSTNESS", "false alarms per hour\ndetection rate at a fixed\ncalibration-derived threshold", C.amberPale, C.amber],
    ["DOMAIN GENERALISATION", "source-domain AUC\ntarget-domain AUC\nsource-to-target performance loss", C.tealPale, C.teal],
    ["EDGE EFFICIENCY", "model size | latency\nRAM | CPU utilisation\nFP32 versus INT8", C.cyanPale, C.cyan],
  ];
  const positions = [
    [56, 145],
    [650, 145],
    [56, 370],
    [650, 370],
  ];
  blocks.forEach((entry, index) => {
    const [title, text, fill, accent] = entry;
    const [left, top] = positions[index];
    addBox(slide, { left, top, width: 574, height: 190 }, fill, {
      line: { style: "solid", fill: accent, width: 1.5 },
    });
    addText(slide, title, { left: left + 26, top: top + 22, width: 520, height: 30 }, {
      fontSize: 19,
      bold: true,
      color: accent,
    });
    addText(slide, text, { left: left + 26, top: top + 66, width: 520, height: 100 }, {
      fontSize: 23,
      bold: true,
      color: C.navy2,
      verticalAlignment: "middle",
      lineSpacing: 1.08,
    });
  });
  addText(
    slide,
    "Accuracy is not the primary anomaly-detection metric. Preprocessing, tuning and threshold selection will not use final-test information.",
    { left: 82, top: 602, width: 1116, height: 42 },
    { fontSize: 19, bold: true, color: C.red, alignment: "center", verticalAlignment: "middle" },
  );
  setNotes(slide, notes[10]);
}

function addArchitectureSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "A frozen model drives the edge-to-dashboard prototype", 12, logoBytes);
  addText(slide, "LOW-COST EDGE DEVICE (RASPBERRY PI CLASS)", { left: 70, top: 132, width: 460, height: 26 }, {
    fontSize: 17,
    bold: true,
    color: C.teal,
  });
  addBox(slide, { left: 56, top: 162, width: 1168, height: 202 }, C.pale, {
    line: { style: "solid", fill: C.line, width: 1 },
  });
  const edgeNodes = [
    ["MACHINE", "sound"],
    ["USB MIC", "capture"],
    ["AUDIO BUFFER", "fixed window"],
    ["PREPROCESS", "same pipeline"],
    ["INT8 MODEL", "anomaly score"],
    ["LOCAL EVENT", "normal / unusual"],
  ];
  edgeNodes.forEach((entry, index) => {
    if (index < edgeNodes.length - 1) addRightArrow(slide, 228 + index * 191, 251, 24, 20, C.cyan);
  });
  edgeNodes.forEach((entry, index) => {
    node(slide, 76 + index * 191, 206, 150, 110, entry[0], entry[1], index === 4 ? C.greenPale : C.white, index === 4 ? C.green : C.teal);
  });
  addText(slide, "BACKEND AND MONITORING", { left: 70, top: 396, width: 330, height: 26 }, {
    fontSize: 17,
    bold: true,
    color: C.navy,
  });
  addBox(slide, { left: 56, top: 426, width: 1168, height: 162 }, C.cyanPale, {
    line: { style: "solid", fill: C.cyan, width: 1 },
  });
  addRightArrow(slide, 404, 491, 45, 22, C.cyan);
  addRightArrow(slide, 743, 491, 45, 22, C.cyan);
  node(slide, 170, 456, 230, 100, "FASTAPI", "versioned event ingestion", C.white, C.teal);
  node(slide, 465, 456, 270, 100, "DATABASE", "score | threshold | model version", C.white, C.navy);
  node(slide, 805, 456, 300, 100, "DASHBOARD", "status | timeline | anomaly events", C.white, C.cyan);
  addBox(slide, { left: 770, top: 608, width: 430, height: 38 }, C.amberPale, {
    line: { style: "dashed", fill: C.amber, width: 1.5 },
  });
  addText(
    slide,
    "Offline: keep events locally, then synchronise safely",
    { left: 790, top: 616, width: 390, height: 24 },
    { fontSize: 17, bold: true, color: C.amber, alignment: "center" },
  );
  addText(
    slide,
    "Prototype components support the research; they are not the research result.",
    { left: 68, top: 616, width: 660, height: 28 },
    { fontSize: 18, bold: true, color: C.muted },
  );
  setNotes(slide, notes[11]);
}

function addScopeSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "Defensible anomaly detection sets the scope", 13, logoBytes);
  const columns = [
    {
      x: 56,
      title: "IN SCOPE",
      accent: C.teal,
      fill: C.tealPale,
      items: ["Pump-focused benchmark", "Source and target evaluation", "Noise and DG experiments", "Compact model + quantisation", "Edge, API, database, dashboard"],
    },
    {
      x: 447,
      title: "EXPLICIT LIMITS",
      accent: C.red,
      fill: C.redPale,
      items: ["No exact fault diagnosis", "No remaining useful life", "No guaranteed failure prevention", "No replacement of engineers", "No safety certification"],
    },
    {
      x: 838,
      title: "EXPECTED DELIVERABLE",
      accent: C.green,
      fill: C.greenPale,
      items: ["Reproducible research pipeline", "Controlled comparison report", "Compressed edge model", "Working monitoring prototype", "Thesis-ready evidence archive"],
    },
  ];
  columns.forEach((column) => {
    addBox(slide, { left: column.x, top: 145, width: 350, height: 400 }, column.fill, {
      line: { style: "solid", fill: column.accent, width: 1.5 },
    });
    addText(slide, column.title, { left: column.x + 25, top: 170, width: 300, height: 30 }, {
      fontSize: 19,
      bold: true,
      color: column.accent,
      alignment: "center",
    });
    addBulletList(slide, column.items, { left: column.x + 30, top: 225, width: 290 }, {
      fontSize: 20,
      gap: 54,
      accent: column.accent,
    });
  });
  addBox(slide, { left: 126, top: 574, width: 1028, height: 52 }, C.navy, {
    line: { style: "solid", fill: C.navy, width: 0 },
  });
  addText(
    slide,
    "Output: Machine sound is unusual; inspection is recommended.",
    { left: 150, top: 586, width: 980, height: 28 },
    { fontSize: 23, bold: true, color: C.white, alignment: "center" },
  );
  addText(
    slide,
    "Academic alignment: SDG 9 | CEP: varying contexts, multidisciplinary integration and constrained resources",
    { left: 116, top: 638, width: 1048, height: 24 },
    { fontSize: 15, color: C.muted, alignment: "center" },
  );
  setNotes(slide, notes[12]);
}

function addTimelineSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "The eight-month plan protects dependencies", 14, logoBytes);
  const labelLeft = 56;
  const gridLeft = 266;
  const gridTop = 166;
  const monthW = 119.5;
  const rowH = 54;
  const months = ["AUG\n2026", "SEP", "OCT", "NOV", "DEC", "JAN\n2027", "FEB", "MAR"];
  const rows = [
    "Data validity",
    "Baselines",
    "Compact model",
    "Noise + DG study",
    "Transfer + errors",
    "Compression + edge",
    "System + local test",
    "Thesis + freeze",
  ];
  addText(slide, "WORKSTREAM", { left: labelLeft, top: 129, width: 190, height: 28 }, {
    fontSize: 15,
    bold: true,
    color: C.muted,
  });
  months.forEach((month, index) => {
    slide.shapes.add({
      geometry: "rect",
      position: { left: gridLeft + index * monthW, top: 126, width: monthW, height: 40 },
      fill: index < 5 ? C.navy : C.teal,
      line: { style: "solid", fill: C.white, width: 1 },
    });
    addText(slide, month, { left: gridLeft + index * monthW, top: 131, width: monthW, height: 30 }, {
      fontSize: 17,
      bold: true,
      color: C.white,
      alignment: "center",
      verticalAlignment: "middle",
    });
  });
  rows.forEach((row, index) => {
    const top = gridTop + index * rowH;
    addText(slide, row, { left: labelLeft, top: top + 12, width: 190, height: 26 }, {
      fontSize: 19,
      bold: index === 0 || index === 7,
      color: C.ink,
    });
    for (let month = 0; month < 8; month += 1) {
      slide.shapes.add({
        geometry: "rect",
        position: { left: gridLeft + month * monthW, top, width: monthW, height: rowH },
        fill: month % 2 === 0 ? C.pale : C.white,
        line: { style: "solid", fill: C.line, width: 0.7 },
      });
    }
  });
  const bars = [
    [0, 0, 2, "audit | split | leakage", C.green],
    [1, 1, 1, "OCSVM | AE", C.teal],
    [2, 2, 1, "compact model", C.navy],
    [3, 2, 3, "noise | domain generalisation | ablations", C.amber],
    [4, 4, 1, "transfer | CI", C.cyan],
    [5, 5, 1, "ONNX | INT8\nPi + mic", C.green],
    [6, 6, 1, "API | DB\nlocal test", C.teal],
    [7, 4, 4, "draft | final reruns | thesis | archive", C.navy],
  ];
  bars.forEach(([row, start, span, label, color]) => {
    const left = gridLeft + start * monthW + 7;
    const top = gridTop + row * rowH + 9;
    const width = span * monthW - 14;
    const bar = slide.shapes.add({
      geometry: "roundRect",
      position: { left, top, width, height: 36 },
      fill: color,
      line: { style: "solid", fill: color, width: 0 },
      borderRadius: "rounded-md",
    });
    bar.text = label;
    bar.text.style = {
      typeface: FONT,
      fontSize: span === 1 ? 16 : 17,
      bold: true,
      color: C.white,
      alignment: "center",
      verticalAlignment: "middle",
      autoFit: "shrinkText",
      insets: { left: 6, right: 6, top: 0, bottom: 0 },
    };
  });
  addText(
    slide,
    "Scope rule: remove optional features before delaying validity, core experiments or thesis freeze.",
    { left: 115, top: 615, width: 1050, height: 28 },
    { fontSize: 18, bold: true, color: C.red, alignment: "center" },
  );
  setNotes(slide, notes[13]);
}

function addReferencesSlide(presentation, logoBytes) {
  const slide = presentation.slides.add();
  addHeader(slide, "Evidence matters more than demo polish", 15, logoBytes);
  addText(slide, "REFERENCES", { left: 56, top: 132, width: 210, height: 28 }, {
    fontSize: 18,
    bold: true,
    color: C.teal,
  });
  const referenceFrames = [
    [174, 90],
    [270, 82],
    [358, 92],
    [456, 82],
    [544, 50],
  ];
  references.forEach((reference, index) => {
    const [top, height] = referenceFrames[index];
    addText(
      slide,
      reference,
      { left: 56, top, width: 805, height },
      { fontSize: 17.5, color: C.ink, verticalAlignment: "middle" },
    );
    if (index < references.length - 1) addRule(slide, 56, top + height + 2, 805, C.line, 1);
  });
  addBox(slide, { left: 915, top: 162, width: 309, height: 360 }, C.navy, {
    line: { style: "solid", fill: C.navy, width: 0 },
  });
  addText(slide, "QUESTIONS?", { left: 947, top: 215, width: 245, height: 52 }, {
    fontSize: 35,
    bold: true,
    color: C.white,
    alignment: "center",
  });
  addRule(slide, 970, 293, 200, C.cyan, 3);
  addText(
    slide,
    "Research design\nDataset roles\nEvaluation validity\nEdge feasibility\nScope boundaries",
    { left: 955, top: 329, width: 230, height: 150 },
    { fontSize: 21, color: C.white, alignment: "center", verticalAlignment: "middle", lineSpacing: 1.18 },
  );
  addText(
    slide,
    "Thank you",
    { left: 925, top: 560, width: 290, height: 42 },
    { fontSize: 30, bold: true, color: C.teal, alignment: "center" },
  );
  addText(
    slide,
    "No experimental performance result is claimed in this initial seminar.",
    { left: 56, top: 620, width: 805, height: 25 },
    { fontSize: 16, color: C.muted },
  );
  setNotes(slide, notes[14]);
}

export function buildSlides(presentation, logoBytes) {
  addTitleSlide(presentation, logoBytes);
  addOutlineSlide(presentation, logoBytes);
  addWhatIsArgusSlide(presentation, logoBytes);
  addMotivationSlide(presentation, logoBytes);
  addProblemSlide(presentation, logoBytes);
  addLiteratureSlide(presentation, logoBytes);
  addGapSlide(presentation, logoBytes);
  addObjectivesSlide(presentation, logoBytes);
  addMethodSlide(presentation, logoBytes);
  addDatasetsSlide(presentation, logoBytes);
  addEvaluationSlide(presentation, logoBytes);
  addArchitectureSlide(presentation, logoBytes);
  addScopeSlide(presentation, logoBytes);
  addTimelineSlide(presentation, logoBytes);
  addReferencesSlide(presentation, logoBytes);
}
