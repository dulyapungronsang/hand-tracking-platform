# Hand & Pose 3D Tracking Platform

Real-time WebAssembly/WebGL 2D/3D Hand & Full-Body Pose Tracking, Three.js + `cannon-es` Pinch-to-Grab Physics, Multi-Camera 3D Calibration & Confidence-Weighted Fusion, and Binary Socket.IO Multi-Device Streaming.

## Live Access Across All Devices

- **GitHub Pages (24/7 HTTPS — Desktop, iPad, iPhone, Android):**
  - Full Web App: `https://dulyapungronsang.github.io/hand-tracking-platform/`
  - Direct Solo 3D Mode (No Server Needed): `https://dulyapungronsang.github.io/hand-tracking-platform/?solo=1`

- **1-Click Multi-Device Backend + Single-Origin Deploy on Render (Free Tier):**
  - [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/dulyapungronsang/hand-tracking-platform)

## Local Development & Production Commands

```bash
# Install dependencies
npm install
npm --prefix server install

# Build frontend (dist/) & backend (server/dist/)
npm run build:all

# Start single-origin production server on port 3001
JWT_SECRET="replace-with-random-32-char-secret" npm run start:prod
```
