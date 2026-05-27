const crypto = require("crypto");
const OpenAI = require("openai");

const {
  addKnowledge,
  getChunks,
  getKnowledgeSummary,
} = require("./vectorStore");

const LOCAL_EMBEDDING_SIZE = 256;
const DEFAULT_TOP_K = 4;

let openaiClient = null;

function getOpenAIClient() {
  if (!process.env.OPENAI_API_KEY) {
    return null;
  }

  if (!openaiClient) {
    openaiClient = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
  }

  return openaiClient;
}

function chunkText(text, maxWords = 110, overlapWords = 25) {
  const words = text.trim().split(/\s+/).filter(Boolean);

  if (words.length === 0) {
    return [];
  }

  const chunks = [];
  let start = 0;

  while (start < words.length) {
    const slice = words.slice(start, start + maxWords);
    chunks.push(slice.join(" "));

    if (start + maxWords >= words.length) {
      break;
    }

    start += maxWords - overlapWords;
  }

  return chunks;
}

function normalizeVector(vector) {
  const magnitude = Math.sqrt(
    vector.reduce((sum, value) => sum + value * value, 0)
  );

  if (!magnitude) {
    return vector;
  }

  return vector.map((value) => value / magnitude);
}

function buildLocalEmbedding(text) {
  const vector = Array.from({ length: LOCAL_EMBEDDING_SIZE }, () => 0);
  const tokens = text.toLowerCase().match(/[a-z0-9]+/g) || [];

  for (const token of tokens) {
    const hash = crypto.createHash("sha256").update(token).digest();
    const index = hash.readUInt16BE(0) % LOCAL_EMBEDDING_SIZE;
    const sign = hash[2] % 2 === 0 ? 1 : -1;

    vector[index] += sign;
  }

  return normalizeVector(vector);
}

async function createOpenAIEmbedding(text, model) {
  const client = getOpenAIClient();

  if (!client) {
    throw new Error("OpenAI API key is not configured.");
  }

  const response = await client.embeddings.create({
    model,
    input: text,
  });

  return {
    vector: response.data[0].embedding,
    provider: "openai",
    model,
  };
}

async function createEmbedding(text, options = {}) {
  const preferredProvider = options.provider;
  const preferredModel = options.model;

  if (preferredProvider === "local-hash") {
    return {
      vector: buildLocalEmbedding(text),
      provider: "local-hash",
      model: "local-hash-embedding",
    };
  }

  if (preferredProvider === "openai") {
    return createOpenAIEmbedding(
      text,
      preferredModel || process.env.OPENAI_EMBEDDING_MODEL || "text-embedding-3-small"
    );
  }

  const client = getOpenAIClient();

  if (!client) {
    return {
      vector: buildLocalEmbedding(text),
      provider: "local-hash",
      model: "local-hash-embedding",
    };
  }

  return createOpenAIEmbedding(
    text,
    process.env.OPENAI_EMBEDDING_MODEL || "text-embedding-3-small"
  );
}

function cosineSimilarity(left = [], right = []) {
  if (left.length === 0 || right.length === 0 || left.length !== right.length) {
    return 0;
  }

  let similarity = 0;

  for (let index = 0; index < left.length; index += 1) {
    similarity += left[index] * right[index];
  }

  return similarity;
}

async function ingestKnowledgeBase({ title, content }) {
  const trimmedTitle = (title || "Untitled knowledge").trim();
  const trimmedContent = (content || "").trim();

  if (!trimmedContent) {
    throw new Error("Knowledge content is required.");
  }

  const chunks = chunkText(trimmedContent);

  if (chunks.length === 0) {
    throw new Error("Unable to split the provided content into chunks.");
  }

  const documentId = crypto.randomUUID();
  const createdAt = new Date().toISOString();

  const embeddedChunks = await Promise.all(
    chunks.map(async (chunk, index) => {
      const embedding = await createEmbedding(chunk);

      return {
        id: crypto.randomUUID(),
        documentId,
        title: trimmedTitle,
        content: chunk,
        vector: embedding.vector,
        vectorProvider: embedding.provider,
        vectorModel: embedding.model,
        order: index,
        createdAt,
      };
    })
  );

  await addKnowledge({
    document: {
      id: documentId,
      title: trimmedTitle,
      contentPreview: trimmedContent.slice(0, 160),
      sourceLength: trimmedContent.length,
      createdAt,
    },
    chunks: embeddedChunks,
  });

  return {
    id: documentId,
    title: trimmedTitle,
    chunkCount: embeddedChunks.length,
    createdAt,
  };
}

async function answerQuestion({ question, topK = DEFAULT_TOP_K }) {
  const trimmedQuestion = (question || "").trim();

  if (!trimmedQuestion) {
    throw new Error("Question is required.");
  }

  const knowledgeChunks = await getChunks();

  if (knowledgeChunks.length === 0) {
    return {
      answer:
        "No knowledge has been added yet. Add some content first, then ask a question.",
      sources: [],
      retrievalMode: "empty",
    };
  }

  const queryEmbeddings = new Map();
  const rankedChunks = knowledgeChunks
    .map((chunk) => {
      const provider = chunk.vectorProvider || "local-hash";
      const model = chunk.vectorModel || "local-hash-embedding";
      const embeddingKey = `${provider}:${model}`;

      if (!queryEmbeddings.has(embeddingKey)) {
        queryEmbeddings.set(
          embeddingKey,
          createEmbedding(trimmedQuestion, { provider, model })
        );
      }

      return queryEmbeddings.get(embeddingKey).then((queryEmbedding) => ({
        ...chunk,
        score: cosineSimilarity(queryEmbedding.vector, chunk.vector),
      }));
    });

  const resolvedRankedChunks = (await Promise.all(rankedChunks))
    .sort((left, right) => right.score - left.score)
    .slice(0, topK);

  const answer = await generateAnswer(trimmedQuestion, resolvedRankedChunks);
  const retrievalModes = [
    ...new Set(
      resolvedRankedChunks.map(
        (chunk) => chunk.vectorProvider || "local-hash"
      )
    ),
  ];

  return {
    answer,
    retrievalMode: retrievalModes.join(", "),
    sources: resolvedRankedChunks.map((chunk) => ({
      id: chunk.id,
      title: chunk.title,
      content: chunk.content,
      score: Number(chunk.score.toFixed(4)),
    })),
  };
}

async function generateAnswer(question, rankedChunks) {
  const client = getOpenAIClient();
  const context = rankedChunks
    .map(
      (chunk, index) =>
        `Source ${index + 1} (${chunk.title}, score ${chunk.score.toFixed(
          4
        )}):\n${chunk.content}`
    )
    .join("\n\n");

  if (!client) {
    const highlightedSources = rankedChunks
      .slice(0, 2)
      .map((chunk, index) => `${index + 1}. ${chunk.content}`)
      .join("\n");

    return [
      "OpenAI API key is not configured yet, so this response is based on direct retrieval only.",
      `Question: ${question}`,
      "Most relevant knowledge snippets:",
      highlightedSources,
    ].join("\n\n");
  }

  const response = await client.responses.create({
    model: process.env.OPENAI_CHAT_MODEL || "gpt-4.1-mini",
    input: [
      {
        role: "system",
        content: [
          {
            type: "input_text",
            text:
              "Answer the user using only the supplied context. If the answer is not present in the context, say so clearly.",
          },
        ],
      },
      {
        role: "user",
        content: [
          {
            type: "input_text",
            text: `Question:\n${question}\n\nContext:\n${context}`,
          },
        ],
      },
    ],
  });

  return response.output_text || "No answer was returned by the language model.";
}

module.exports = {
  answerQuestion,
  getKnowledgeSummary,
  ingestKnowledgeBase,
};
