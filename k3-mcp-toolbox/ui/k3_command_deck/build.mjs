import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const templatePath = path.join(__dirname, 'template.html');
const cssPath = path.join(__dirname, 'styles.css');
const entryPath = path.join(__dirname, 'app.ts');
const outPath = path.resolve(__dirname, '..', '..', 'assets', 'k3_command_deck.html');

const template = fs.readFileSync(templatePath, 'utf8');
const css = fs.readFileSync(cssPath, 'utf8');

const result = await esbuild.build({
  entryPoints: [entryPath],
  bundle: true,
  format: 'iife',
  platform: 'browser',
  target: ['es2022'],
  minify: true,
  write: false,
});

const js = result.outputFiles[0].text;
const html = template
  .replace('/* __INLINE_CSS__ */', () => css)
  .replace('/* __INLINE_JS__ */', () => js);

fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(outPath, html, 'utf8');
console.log(`Built ${outPath} (${Buffer.byteLength(html, 'utf8')} bytes)`);
