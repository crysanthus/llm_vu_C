# Stage 1: Build static React Three Fiber bundle
FROM node:22-alpine AS builder

WORKDIR /app

RUN npm install -g pnpm@12.10.1

COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile

COPY index.html tsconfig.json vite.config.ts ./
COPY src ./src

RUN pnpm build

# Stage 2: Serve static assets + reverse-proxy /api to backend
FROM nginx:1.27-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 80

HEALTHCHECK --interval=15s --timeout=4s --start-period=5s --retries=3 \
  CMD wget -qO- http://127.0.0.1:80/api/health >/dev/null 2>&1 || exit 1

CMD ["nginx", "-g", "daemon off;"]
