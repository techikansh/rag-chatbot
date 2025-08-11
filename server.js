import express from "express";
import { execFile } from "child_process";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.use(express.json());

// Serve the UI
app.get("/", (req, res) => {
  res.sendFile(path.join(__dirname, "index.html"));
});

// Simple health check
app.get("/health", (req, res) => {
  res.json({ ok: true });
});

// Chat endpoint that executes rag.js as a child process
app.post("/api/ask", (req, res) => {
  const question = (req.body?.question || "").toString().trim();
  if (!question) {
    return res.status(400).json({ error: "Missing 'question' in body" });
  }

  // Use the same Node executable, run rag.js with the question
  execFile(
    process.execPath,
    [path.join(__dirname, "rag.js"), question],
    { cwd: __dirname, maxBuffer: 10 * 1024 * 1024 },
    (error, stdout, stderr) => {
      if (error) {
        return res.status(500).json({ error: "RAG process failed", details: stderr || error.message });
      }

      // Extract a terminal-style "Top passages" section and the final "Answer" block
      const answerMatch = stdout.match(/\nAnswer:\n([\s\S]*)$/);
      const answer = answerMatch ? answerMatch[1].trim() : stdout.trim();

      let hits = [];
      const topSectionMatch = stdout.match(/Top passages:\n\n([\s\S]*?)\nAnswer:\n/);
      if (topSectionMatch && topSectionMatch[1]) {
        const block = topSectionMatch[1];
        // Parse entries like: [1] score=0.638\n<snippet>\n\n
        const entryRegex = /\[(\d+)\]\s*score=([0-9.]+)\n([\s\S]*?)(?:\n\n|$)/g;
        let m;
        while ((m = entryRegex.exec(block)) !== null) {
          hits.push({ index: Number(m[1]), score: Number(m[2]), text: m[3].trim() });
        }
      }

      return res.json({ answer, hits });
    }
  );
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  console.log(`rag-chatbot server listening on http://localhost:${PORT}`);
});

