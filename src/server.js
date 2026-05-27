require("dotenv").config();

const express = require("express");
const cors = require("cors");

const {
  answerQuestion,
  getKnowledgeSummary,
  ingestKnowledgeBase,
} = require("./services/ragService");

const app = express();
const PORT = Number(process.env.PORT || 3001);

app.use(cors());
app.use(express.json({ limit: "2mb" }));

app.get("/api/health", (_request, response) => {
  response.json({
    status: "ok",
    openAIConfigured: Boolean(process.env.OPENAI_API_KEY),
  });
});

app.get("/api/knowledge", async (_request, response, next) => {
  try {
    const summary = await getKnowledgeSummary();
    response.json(summary);
  } catch (error) {
    next(error);
  }
});

app.post("/api/knowledge", async (request, response, next) => {
  try {
    const { title, content } = request.body || {};
    const savedDocument = await ingestKnowledgeBase({ title, content });

    response.status(201).json({
      message: "Knowledge stored successfully.",
      document: savedDocument,
    });
  } catch (error) {
    next(error);
  }
});

app.post("/api/query", async (request, response, next) => {
  try {
    const { question, topK } = request.body || {};
    const result = await answerQuestion({ question, topK });

    response.json(result);
  } catch (error) {
    next(error);
  }
});

app.use((error, _request, response, _next) => {
  const message = error?.message || "Unexpected server error.";
  const statusCode = /required|unable/i.test(message) ? 400 : 500;

  response.status(statusCode).json({
    message,
  });
});

app.listen(PORT, () => {
  console.log(`RAG backend listening on http://localhost:${PORT}`);
});
