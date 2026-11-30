// node build.js [realTensorsUrl]  -> dist/index.html (+ vendor/katex)
const fs = require('fs'), path = require('path');
const src = p => fs.readFileSync(path.join(__dirname, 'src', p), 'utf8');
const url = process.argv[2] || process.env.REALTENSORS_URL || '#';
const js = ['engine.js', 'scene.js', 'content.js', 'figures.js', 'figures2.js', 'app.js'].map(f => `/* ${f} */\n` + src(f)).join('\n;\n').replace(/<\/(script)/gi, '<\\/$1');
let html = src('index.html');
html = html.replace('/*CSS*/', () => src('styles.css')).replace('/*JS*/', () => js).replace('__REALTENSORS_URL__', url);
const dist = path.join(__dirname, 'dist');
fs.rmSync(dist, { recursive: true, force: true });
fs.mkdirSync(path.join(dist, 'vendor/katex/fonts'), { recursive: true });
fs.writeFileSync(path.join(dist, 'index.html'), html);
const kd = path.join(__dirname, 'node_modules/katex/dist');
fs.copyFileSync(path.join(kd, 'katex.min.js'), path.join(dist, 'vendor/katex/katex.min.js'));
fs.copyFileSync(path.join(kd, 'katex.min.css'), path.join(dist, 'vendor/katex/katex.min.css'));
for (const f of fs.readdirSync(path.join(kd, 'fonts'))) if (f.endsWith('.woff2')) fs.copyFileSync(path.join(kd, 'fonts', f), path.join(dist, 'vendor/katex/fonts', f));
const kb = fs.statSync(path.join(dist, 'index.html')).size;
console.log('built dist/index.html', (kb / 1024).toFixed(0) + ' KiB', 'real tensors link:', url);
