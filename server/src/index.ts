import { existsSync } from 'node:fs';
import { createServer } from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import cors from 'cors';
import express from 'express';
import {
  assertProductionAuthConfig,
  createAuthRouter,
  InMemoryAccountStore,
} from './auth.js';
import { createGroupRouter, InMemoryGroupStore } from './groupStore.js';
import { attachGroupSocketServer } from './socket.js';

if (process.argv.includes('--prod') && !process.env.NODE_ENV) {
  process.env.NODE_ENV = 'production';
}

const NODE_ENV = process.env.NODE_ENV || 'development';
const IS_PRODUCTION = NODE_ENV === 'production';
const PORT = Number(process.env.PORT) || 3001;

// Fail fast on startup if NODE_ENV === 'production' and JWT_SECRET is missing
assertProductionAuthConfig();

function parseCorsOrigin(raw: string | undefined): boolean | string[] {
  if (!raw || raw.trim().length === 0 || raw.trim() === '*') {
    return true;
  }
  return raw
    .split(',')
    .map((o) => o.trim())
    .filter((o) => o.length > 0);
}

const corsOrigin = parseCorsOrigin(process.env.CORS_ORIGIN);

const app = express();
app.disable('x-powered-by');
app.set('trust proxy', 1);

// Lightweight zero-dependency security response headers
app.use((_req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('X-Frame-Options', 'DENY');
  res.setHeader('Referrer-Policy', 'no-referrer');
  next();
});

app.use(
  cors({
    origin: corsOrigin,
    credentials: true,
  })
);
app.use(express.json({ limit: '32kb' }));

const accountStore = new InMemoryAccountStore();
const groupStore = new InMemoryGroupStore();

const httpServer = createServer(app);
const socketHub = attachGroupSocketServer(httpServer, groupStore, corsOrigin);

app.get('/api/health', (_req, res) => {
  res.json({
    status: 'ok',
    phase: 6,
    env: NODE_ENV,
  });
});

app.use('/api/auth', createAuthRouter(accountStore));
app.use(
  '/api/groups',
  createGroupRouter(groupStore, (state) => {
    socketHub.broadcastGroupState(state);
  })
);

// Single-Origin Static SPA Serving in Production (`../dist`)
const currentDir = path.dirname(fileURLToPath(import.meta.url));
const clientDistDir = path.resolve(currentDir, '../../dist');

if (IS_PRODUCTION && existsSync(clientDistDir)) {
  app.use(express.static(clientDistDir));
  app.get('*', (req, res, next) => {
    if (req.path.startsWith('/api') || req.path.startsWith('/socket.io')) {
      next();
      return;
    }
    res.sendFile(path.join(clientDistDir, 'index.html'));
  });
}

httpServer.listen(PORT, '0.0.0.0', () => {
  console.log(
    `[HandTracking Server] (${NODE_ENV}) HTTP + Socket.IO listening on http://0.0.0.0:${PORT}`
  );
  if (IS_PRODUCTION) {
    console.log(
      `[HandTracking Server] Serving single-origin SPA from ${clientDistDir}`
    );
  }
});
