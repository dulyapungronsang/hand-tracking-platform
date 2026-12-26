# Stage 1: Build Frontend SPA & Compile Backend TypeScript
FROM node:22-alpine AS builder
WORKDIR /app

COPY package*.json ./
COPY server/package*.json ./server/

RUN npm ci && npm --prefix server ci

COPY . .
RUN npm run build && npm --prefix server run build

# Stage 2: Minimal Single-Origin Production Runtime
FROM node:22-alpine AS runner
WORKDIR /app

ENV NODE_ENV=production
ENV PORT=3001

COPY --from=builder /app/dist ./dist
COPY --from=builder /app/server/package*.json ./server/
RUN npm --prefix server ci --omit=dev
COPY --from=builder /app/server/dist ./server/dist

EXPOSE 3001

CMD ["node", "server/dist/index.js"]
