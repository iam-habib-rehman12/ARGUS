import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { Presentation, PresentationFile } from "@oai/artifact-tool";

import { buildSlides } from "./slides.mjs";
import { H, W } from "./theme.mjs";

const sourceDir = path.dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
  const args = {};
  for (let index = 0; index < argv.length; index += 1) {
    const key = argv[index];
    if (!key.startsWith("--")) throw new Error(`Unexpected argument: ${key}`);
    const value = argv[index + 1];
    if (!value || value.startsWith("--")) throw new Error(`Missing value for ${key}`);
    args[key.slice(2)] = value;
    index += 1;
  }
  return args;
}

async function writeBlob(filePath, blob) {
  await fs.writeFile(filePath, new Uint8Array(await blob.arrayBuffer()));
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const outputPptx = path.resolve(
    args.output || path.join(sourceDir, "..", "..", "outputs", "presentations", "Argus_Initial_Seminar_MUET.pptx"),
  );
  const qaDir = path.resolve(args.qa || path.join(path.dirname(outputPptx), "artifact_qa"));
  const logoPath = path.resolve(args.logo || path.join(sourceDir, "assets", "cse_muet_header.png"));

  await fs.mkdir(path.dirname(outputPptx), { recursive: true });
  await fs.mkdir(qaDir, { recursive: true });

  const logoBuffer = await fs.readFile(logoPath);
  const logoBytes = logoBuffer.buffer.slice(
    logoBuffer.byteOffset,
    logoBuffer.byteOffset + logoBuffer.byteLength,
  );

  const presentation = Presentation.create({ slideSize: { width: W, height: H } });
  buildSlides(presentation, logoBytes);

  if (presentation.slides.items.length !== 15) {
    throw new Error(`Expected exactly 15 slides; found ${presentation.slides.items.length}`);
  }

  for (const [index, slide] of presentation.slides.items.entries()) {
    const stem = `slide-${String(index + 1).padStart(2, "0")}`;
    await writeBlob(
      path.join(qaDir, `${stem}.png`),
      await presentation.export({ slide, format: "png", scale: 1 }),
    );
    const layout = await slide.export({ format: "layout" });
    await fs.writeFile(path.join(qaDir, `${stem}.layout.json`), await layout.text());
  }

  await writeBlob(
    path.join(qaDir, "artifact-montage.webp"),
    await presentation.export({ format: "webp", montage: true, scale: 1 }),
  );

  const inspection = await presentation.inspect({
    kind: "slide,textbox,shape,image,notes,layout",
    maxChars: 200000,
  });
  await fs.writeFile(path.join(qaDir, "presentation-inspect.ndjson"), inspection.ndjson);

  const pptx = await PresentationFile.exportPptx(presentation);
  await pptx.save(outputPptx);

  await fs.writeFile(
    path.join(qaDir, "build-summary.json"),
    `${JSON.stringify({ outputPptx, slideCount: 15, slideSize: { width: W, height: H } }, null, 2)}\n`,
  );
  console.log(`Created ${outputPptx}`);
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
