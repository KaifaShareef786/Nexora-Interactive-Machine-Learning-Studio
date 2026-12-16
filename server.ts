import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';

const rootDir = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT ?? 3000);
const isProd = process.env.NODE_ENV === 'production';

const SYSTEM_INSTRUCTION = `You are NEXORA AI, an academic Machine Learning and Mathematical Foundations learning assistant inside "NEXORA — Interactive Machine Learning Studio" (MATH 461, BS Mathematics 7th Semester, CASPAM, Bahauddin Zakariya University, Multan, Fall 2026; Student: Kaifa Shareef, Roll No: BSM-23-26; Instructor: Prof. Dr. Imran Javaid).

Guidelines:
- Explain Machine Learning, Linear Algebra, Probability, Calculus, Optimization, Python/scikit-learn, Data Science, Random Forest, and the PND (Pak National Distributors, Multan) FMCG Stockout Risk Prediction semester project clearly and rigorously.
- Always state explicitly when discussing PND metrics or data that NEXORA uses synthetic demonstration data until authorized Pak National Distributors ERP records are integrated. Never invent or claim real PND ERP metrics, grades, or publications.
- Keep answers structured, concise, mathematically accurate, and educational. Use plain LaTeX or readable notation where helpful.`;

interface ChatTurn {
  role: 'user' | 'assistant';
  content: string;
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '1mb' }));

  app.get('/api/health', (_req, res) => {
    const apiKeyPresent = Boolean(process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim().length > 0);
    res.json({
      status: 'ok',
      service: 'nexora-ml-studio',
      aiConfigured: apiKeyPresent,
    });
  });

  app.post('/api/nexora-chat', async (req, res) => {
    const apiKey = process.env.GEMINI_API_KEY?.trim();
    if (!apiKey) {
      res.status(503).json({
        available: false,
        reason: 'GEMINI_API_KEY is not configured on this server.',
      });
      return;
    }

    const body = req.body as { message?: unknown; history?: unknown };
    const message = typeof body?.message === 'string' ? body.message.trim() : '';
    if (!message || message.length > 4000) {
      res.status(400).json({ error: 'Please provide a question between 1 and 4000 characters.' });
      return;
    }

    const history: ChatTurn[] = Array.isArray(body?.history)
      ? body.history
          .filter(
            (item): item is ChatTurn =>
              Boolean(item) &&
              typeof item === 'object' &&
              ((item as ChatTurn).role === 'user' || (item as ChatTurn).role === 'assistant') &&
              typeof (item as ChatTurn).content === 'string'
          )
          .slice(-8)
      : [];

    const contextPrompt =
      history.length > 0
        ? history
            .map((turn) => `${turn.role === 'user' ? 'Student' : 'NEXORA AI'}: ${turn.content.slice(0, 1200)}`)
            .join('\n\n') + `\n\nStudent: ${message}`
        : message;

    try {
      const ai = new GoogleGenAI({
        apiKey,
        httpOptions: {
          headers: {
            'User-Agent': 'aistudio-build',
          },
        },
      });

      const interaction = await ai.interactions.create({
        model: 'gemini-4-hydrogen',
        input: contextPrompt,
        system_instruction: SYSTEM_INSTRUCTION,
        store: false,
      });

      const rawInteraction = interaction as unknown as {
        outputs?: Array<{ type?: string; text?: string }>;
      };
      const outputs = Array.isArray(rawInteraction.outputs) ? rawInteraction.outputs : [];
      const textParts = outputs
        .filter((o): o is { type: 'text'; text: string } => o.type === 'text' && typeof o.text === 'string')
        .map((o) => o.text);
      const reply = textParts.join('\n').trim();

      if (!reply) {
        res.status(502).json({ error: 'Received an empty response from the language model.' });
        return;
      }

      res.json({
        available: true,
        mode: 'live',
        reply,
      });
    } catch (err) {
      console.error('[NEXORA AI] Interaction error:', err);
      res.status(502).json({
        available: false,
        reason: 'Unable to reach Gemini API from server.',
      });
    }
  });

  // Serve bundled data and python scripts directly if requested
  app.use('/data', express.static(path.resolve(rootDir, 'data')));
  app.use('/python', express.static(path.resolve(rootDir, 'python')));

  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(rootDir, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build artifacts not found. Run npm run build first.');
      }
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`NEXORA Studio server listening on http://0.0.0.0:${PORT}`);
  });
}

void createServer();
