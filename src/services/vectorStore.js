const fs = require("fs/promises");
const path = require("path");

const DATA_DIRECTORY = path.join(__dirname, "../../data");
const DATA_FILE = path.join(DATA_DIRECTORY, "knowledge-base.json");

async function ensureStore() {
  await fs.mkdir(DATA_DIRECTORY, { recursive: true });

  try {
    await fs.access(DATA_FILE);
  } catch (error) {
    await fs.writeFile(
      DATA_FILE,
      JSON.stringify({ documents: [], chunks: [] }, null, 2),
      "utf8"
    );
  }
}

async function readStore() {
  await ensureStore();
  const raw = await fs.readFile(DATA_FILE, "utf8");

  if (!raw.trim()) {
    return { documents: [], chunks: [] };
  }

  const parsed = JSON.parse(raw);

  return {
    documents: Array.isArray(parsed.documents) ? parsed.documents : [],
    chunks: Array.isArray(parsed.chunks) ? parsed.chunks : [],
  };
}

async function writeStore(store) {
  await ensureStore();
  await fs.writeFile(DATA_FILE, JSON.stringify(store, null, 2), "utf8");
}

async function addKnowledge({ document, chunks }) {
  const store = await readStore();

  store.documents.push(document);
  store.chunks.push(...chunks);

  await writeStore(store);

  return document;
}

async function getKnowledgeSummary() {
  const store = await readStore();

  const documents = store.documents
    .map((document) => ({
      ...document,
      chunkCount: store.chunks.filter(
        (chunk) => chunk.documentId === document.id
      ).length,
    }))
    .sort((left, right) => right.createdAt.localeCompare(left.createdAt));

  return {
    documentCount: documents.length,
    chunkCount: store.chunks.length,
    documents,
  };
}

async function getChunks() {
  const store = await readStore();
  return store.chunks;
}

module.exports = {
  addKnowledge,
  getChunks,
  getKnowledgeSummary,
};
