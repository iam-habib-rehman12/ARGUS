export const W = 1280;
export const H = 720;

export const C = {
  navy: "#26346B",
  navy2: "#16244F",
  cyan: "#54B9D4",
  teal: "#168F9D",
  green: "#86B83E",
  amber: "#D89A37",
  red: "#B95858",
  ink: "#162033",
  muted: "#5E6B7D",
  pale: "#F4F8FA",
  cyanPale: "#EAF7FA",
  tealPale: "#E8F5F4",
  greenPale: "#F0F7E8",
  amberPale: "#FFF5E4",
  redPale: "#FAECEC",
  line: "#CFDAE1",
  white: "#FFFFFF",
};

export const FONT = "Arial";

export function addText(slide, text, position, style = {}, name = undefined) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    name,
    position,
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  shape.text = text;
  shape.text.style = {
    typeface: FONT,
    fontSize: 24,
    color: C.ink,
    verticalAlignment: "top",
    autoFit: "shrinkText",
    insets: { left: 0, right: 0, top: 0, bottom: 0 },
    ...style,
  };
  return shape;
}

export function addBox(slide, position, fill = C.white, options = {}) {
  return slide.shapes.add({
    geometry: options.geometry || "roundRect",
    name: options.name,
    position,
    fill,
    line: options.line || { style: "solid", fill: C.line, width: 1 },
    borderRadius: options.borderRadius || "rounded-xl",
    shadow: options.shadow || "shadow-none",
  });
}

export function addRule(slide, left, top, width, color = C.line, weight = 1) {
  return slide.shapes.add({
    geometry: "line",
    position: { left, top, width, height: 0 },
    fill: "none",
    line: { style: "solid", fill: color, width: weight },
  });
}

export function addRightArrow(slide, left, top, width = 34, height = 20, color = C.cyan) {
  return slide.shapes.add({
    geometry: "rightArrow",
    position: { left, top, width, height },
    fill: color,
    line: { style: "solid", fill: color, width: 0 },
  });
}

export function addHeader(slide, title, slideNumber, logoBytes, section = "INITIAL FYP SEMINAR") {
  slide.background.fill = C.white;
  addText(
    slide,
    section,
    { left: 56, top: 22, width: 420, height: 20 },
    { fontSize: 14, bold: true, color: C.teal },
    `section-${slideNumber}`,
  );
  addText(
    slide,
    title,
    { left: 56, top: 43, width: 870, height: 55 },
    { fontSize: 38, bold: true, color: C.navy2, verticalAlignment: "middle" },
    `title-${slideNumber}`,
  );
  slide.images.add({
    blob: logoBytes,
    contentType: "image/png",
    alt: "MUET Department of Computer Systems Engineering masthead",
    fit: "contain",
    position: { left: 970, top: 18, width: 255, height: 68 },
  });
  addRule(slide, 56, 104, 1168, C.cyan, 2);
  addRule(slide, 56, 672, 1168, C.line, 1);
  addText(
    slide,
    "Argus | Group 04 | Department of Computer Systems Engineering",
    { left: 56, top: 682, width: 780, height: 18 },
    { fontSize: 13, color: C.muted },
  );
  addText(
    slide,
    String(slideNumber).padStart(2, "0"),
    { left: 1170, top: 680, width: 54, height: 22 },
    { fontSize: 15, bold: true, color: C.navy, alignment: "right" },
  );
}

export function addNumberedItem(slide, number, text, left, top, width, accent = C.teal) {
  const circle = slide.shapes.add({
    geometry: "ellipse",
    position: { left, top, width: 34, height: 34 },
    fill: accent,
    line: { style: "solid", fill: accent, width: 0 },
  });
  circle.text = String(number);
  circle.text.style = {
    typeface: FONT,
    fontSize: 17,
    bold: true,
    color: C.white,
    alignment: "center",
    verticalAlignment: "middle",
    insets: { left: 0, right: 0, top: 0, bottom: 0 },
  };
  addText(
    slide,
    text,
    { left: left + 47, top: top - 2, width: width - 47, height: 40 },
    { fontSize: 21, color: C.ink, verticalAlignment: "middle" },
  );
}

export function addChip(slide, text, left, top, width, fill = C.cyanPale, color = C.navy) {
  const chip = addBox(
    slide,
    { left, top, width, height: 32 },
    fill,
    {
      geometry: "roundRect",
      borderRadius: "rounded-full",
      line: { style: "solid", fill, width: 0 },
    },
  );
  chip.text = text;
  chip.text.style = {
    typeface: FONT,
    fontSize: 16,
    bold: true,
    color,
    alignment: "center",
    verticalAlignment: "middle",
    insets: { left: 8, right: 8, top: 0, bottom: 0 },
  };
  return chip;
}

export function setNotes(slide, notes) {
  slide.speakerNotes.textFrame.setText(notes);
  slide.speakerNotes.setVisible(true);
}

export function addBulletList(slide, items, position, options = {}) {
  const gap = options.gap || 38;
  items.forEach((item, index) => {
    const y = position.top + index * gap;
    slide.shapes.add({
      geometry: "ellipse",
      position: { left: position.left, top: y + 9, width: 8, height: 8 },
      fill: options.accent || C.teal,
      line: { style: "solid", fill: options.accent || C.teal, width: 0 },
    });
    addText(
      slide,
      item,
      { left: position.left + 20, top: y, width: position.width - 20, height: gap - 2 },
      {
        fontSize: options.fontSize || 21,
        color: options.color || C.ink,
        verticalAlignment: "middle",
      },
    );
  });
}
