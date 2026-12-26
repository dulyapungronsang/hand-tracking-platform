import { execSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdtempSync, rmSync, writeFileSync, cpSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const rootDir = process.cwd();
const distDir = path.join(rootDir, 'dist');

if (!existsSync(distDir)) {
  throw new Error('Missing dist/ directory. Run "npm run build" first.');
}

const remoteUrl = execSync('git remote get-url origin', {
  cwd: rootDir,
  encoding: 'utf8',
}).trim();

const gitName =
  execSync('git config user.name || echo dulyapungronsang', {
    cwd: rootDir,
    encoding: 'utf8',
  }).trim() || 'dulyapungronsang';

const gitEmail =
  execSync(
    'git config user.email || echo dulyapungronsang@users.noreply.github.com',
    {
      cwd: rootDir,
      encoding: 'utf8',
    }
  ).trim() || 'dulyapungronsang@users.noreply.github.com';

const tmpDir = mkdtempSync(path.join(os.tmpdir(), 'gh-pages-deploy-'));

try {
  cpSync(distDir, tmpDir, { recursive: true });
  // Prevent Jekyll processing and enable SPA fallback on GitHub Pages
  writeFileSync(path.join(tmpDir, '.nojekyll'), '');
  copyFileSync(
    path.join(tmpDir, 'index.html'),
    path.join(tmpDir, '404.html')
  );

  const run = (cmd) =>
    execSync(cmd, { cwd: tmpDir, stdio: 'inherit' });

  run('git init');
  run(`git config user.name "${gitName}"`);
  run(`git config user.email "${gitEmail}"`);
  run('git checkout -b gh-pages');
  run('git add -A');
  run('git commit -m "Deploy static build to GitHub Pages"');
  run(`git remote add origin "${remoteUrl}"`);
  run('git push -f origin gh-pages');
  console.log('[gh-pages] Successfully published dist/ to origin/gh-pages.');
} finally {
  rmSync(tmpDir, { recursive: true, force: true });
}
