// Minimal RAG with OpenRouter (embeddings + GPT-5 Nano)
// Usage: node rag.js "Your question"

import fs from "fs";
import path from "path";
import * as math from "mathjs";
import dotenv from "dotenv";
import OpenAI from "openai";

dotenv.config();

// ---- config ----
const BOOK_PATH = "data/harrypotter_1.txt";
const INDEX_PATH = "index.json";
const CHUNK_SIZE = 900;
const OVERLAP = 150;
const TOP_K = 5;

// Add a separate OpenAI client for embeddings
const openai = new OpenAI({
    apiKey: process.env.OPENAI_API_KEY, // You'll need this in your .env
});

// Keep OpenRouter for chat
const openrouter = new OpenAI({
    apiKey: process.env.OPENROUTER_API_KEY,
    baseURL: "https://openrouter.ai/api/v1",
    defaultHeaders: {
        "HTTP-Referer": process.env.OPENROUTER_SITE_URL || "",
        "X-Title": process.env.OPENROUTER_SITE_NAME || "",
    },
});

// models
// const EMBEDDING_MODEL = "text-embedding-3-small";
const EMBEDDING_MODEL = "text-embedding-ada-002";
const CHAT_MODEL = "openai/gpt-5-nano";

// ---------- helpers ----------
function chunkText(str, size = CHUNK_SIZE, overlap = OVERLAP) {
    const chunks = [];
    for (let i = 0; i < str.length; i += Math.max(1, size - overlap)) {
        const piece = str
            .slice(i, i + size)
            .replace(/\s+/g, " ")
            .trim();
        if (piece) chunks.push(piece);
    }
    return chunks;
}

function cosine(a, b) {
    const dot = math.dot(a, b);
    const mag = math.norm(a) * math.norm(b);
    return mag === 0 ? 0 : dot / mag;
}

async function embedTexts(texts) {
    const batchSize = 64;
    const vectors = [];
    for (let i = 0; i < texts.length; i += batchSize) {
        const slice = texts.slice(i, i + batchSize);
        const resp = await openai.embeddings.create({ // Use OpenAI client
            model: "text-embedding-3-small",
            input: slice,
        });
        vectors.push(...resp.data.map((d) => d.embedding));
    }
    return vectors;
}

async function buildOrLoadIndex() {
    if (fs.existsSync(INDEX_PATH)) {
        return JSON.parse(fs.readFileSync(INDEX_PATH, "utf8"));
    }
    if (!fs.existsSync(BOOK_PATH)) {
        throw new Error("Put your text file at data/book.txt");
    }
    const text = fs.readFileSync(BOOK_PATH, "utf8");
    const chunks = chunkText(text);
    console.log(`Chunked: ${chunks.length} pieces. Embedding…`);
    const embs = await embedTexts(chunks);
    const index = { chunks, embs };
    fs.writeFileSync(INDEX_PATH, JSON.stringify(index));
    console.log("Index saved to index.json");
    return index;
}

function retrieve(queryVec, index, k = TOP_K) {
    const scores = index.embs.map((e) => cosine(e, queryVec));
    return scores
        .map((s, i) => ({ score: s, text: index.chunks[i] }))
        .sort((a, b) => b.score - a.score)
        .slice(0, k);
}

async function answerWithNano(question, passages) {
    const context = passages.map((p, i) => `[${i + 1}] ${p.text}`).join("\n\n");

    const msg =
        `Answer the question **using only** the context. ` +
        `If insufficient, say you can't find it. Cite chunks like [1], [2].\n\n` +
        `Question: ${question}\n\nContext:\n${context}`;

    const completion = await openrouter.chat.completions.create({
        model: CHAT_MODEL,
        temperature: 0.1,
        messages: [
            { role: "system", content: "You are a precise literary assistant." },
            { role: "user", content: msg },
        ],
    });
    return completion.choices[0].message.content.trim();
}

// ---------- main ----------
(async () => {
    const question = process.argv.slice(2).join(" ");
    if (!question) {
        console.log('Usage: node rag.js "Who is Dumbledore?"');
        process.exit(0);
    }

    const index = await buildOrLoadIndex();
    const [qVec] = await embedTexts([question]); // embed the query
    const hits = retrieve(qVec, index);

    console.log("\nTop passages:\n");
    hits.forEach((h, i) => {
        const short = h.text.length > 300 ? h.text.slice(0, 300) + "…" : h.text;
        console.log(`[${i + 1}] score=${h.score.toFixed(3)}\n${short}\n`);
    });

    const finalAnswer = await answerWithNano(question, hits);
    console.log("\nAnswer:\n" + finalAnswer + "\n");
})();
