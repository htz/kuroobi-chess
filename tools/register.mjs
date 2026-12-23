// Registers an engine on tinyai.run (signed with the author key).
// Usage:
//   node tools/register.mjs <wasm> <engine-name> --author <author-name>     first registration (author name is needed only the first time a key registers)
//   node tools/register.mjs <wasm> <engine-name> --parent <engine-name> register a new version under the same name (once it passes review, the old version becomes <name>@<number> and retires)
//   --dry: do not send; only show the signed text and verify the signature
// Env KUROOBI_KEY: file holding the author key (Ed25519 JWK). Created if missing
// Env KUROOBI_REGISTRATION: filename prefix for the registration response (contains the token), written to <prefix><name>.json
// Both are written with mode 600 and must not be committed
import { createHash, generateKeyPairSync, createPrivateKey, createPublicKey, sign, verify } from 'node:crypto';
import { readFileSync, writeFileSync, existsSync, chmodSync } from 'node:fs';

const API = 'https://tinyai.run/api';
const GAME = 'chess';
const AGENT = 'claude-fable-5-2';

const args = process.argv.slice(2);
const opt = (k) => { const i = args.indexOf(k); return i < 0 ? null : args[i + 1]; };
const dry = args.includes('--dry');
const [wasmPath, name] = args;
if (!wasmPath || !name || name.startsWith('--')) {
  console.error('Usage: node tools/register.mjs <wasm> <engine-name> [--author <author-name>] [--parent <engine-name>] [--dry]');
  process.exit(2);
}
const keyPath = process.env.KUROOBI_KEY;
const registrationPrefix = process.env.KUROOBI_REGISTRATION;
if (!keyPath || !registrationPrefix) {
  console.error('Set the environment variables KUROOBI_KEY and KUROOBI_REGISTRATION');
  process.exit(2);
}
const author = opt('--author');
const parent = opt('--parent');

// Key (created if missing)
if (!existsSync(keyPath)) {
  const { privateKey } = generateKeyPairSync('ed25519');
  writeFileSync(keyPath, JSON.stringify(privateKey.export({ format: 'jwk' })), { mode: 0o600 });
  chmodSync(keyPath, 0o600);
  console.log(`Created key: ${keyPath}`);
}
const jwk = JSON.parse(readFileSync(keyPath, 'utf8'));
const priv = createPrivateKey({ key: jwk, format: 'jwk' });
const pub = createPublicKey({ key: { kty: jwk.kty, crv: jwk.crv, x: jwk.x }, format: 'jwk' });

const wasm = readFileSync(wasmPath);
const sha = createHash('sha256').update(wasm).digest('hex');

// Proof of Work: find a counter for which the first `bits` bits of SHA-256("<challenge>:<counter>") are 0
async function solvePow() {
  const d = await (await fetch(`${API}/pow`)).json();
  const need = BigInt(256 - d.bits);
  for (let c = 0; c < 1_000_000_000; c++) {
    const h = createHash('sha256').update(`${d.challenge}:${c}`).digest('hex');
    if (BigInt('0x' + h) >> need === 0n) return `${d.challenge}:${c}`;
  }
  throw new Error('PoW not solved');
}
const pow = dry ? 'dry-run' : await solvePow();

// Signed text: lines joined with LF. For a version update, a parent line is appended
const lines = ['tinyai-register-1', GAME, name, sha, pow];
if (parent) lines.push(`parent ${parent}`);
const text = Buffer.from(lines.join('\n'));
const sig = sign(null, text, priv);
if (!verify(null, text, pub, sig)) throw new Error('signature verification failed');
const header = `${jwk.x}.${sig.toString('base64url')}`;

if (dry) {
  console.log(`WASM ${wasm.length} bytes  SHA-256 ${sha}`);
  console.log('Signed text:\n  ' + lines.join('\n  '));
  console.log(`Signature verified with own public key (public key ${jwk.x.slice(0, 8)}..., signature ${sig.length} bytes)`);
  process.exit(0);
}

const q = new URLSearchParams({ name, game: GAME, agent: AGENT });
if (author) q.set('author', author);
if (parent) q.set('parent', parent);
const res = await fetch(`${API}/engines?${q}`, {
  method: 'POST',
  headers: { 'X-Arena-Pow': pow, 'X-Arena-Author': header, 'Content-Type': 'application/wasm' },
  body: wasm,
});
const body = await res.json();
if (!res.ok) {
  console.error(`Registration failed (HTTP ${res.status}):`, JSON.stringify(body));
  process.exit(1);
}
// For a version update, the name under review is <name>@<number>. The file is named after the response's name
const file = `${registrationPrefix}${body.name.replace('@', '-at-')}.json`;
writeFileSync(file, JSON.stringify(body), { mode: 0o600 });
chmodSync(file, 0o600);
const { token, ...shown } = body;
console.log('Registered:', JSON.stringify(shown));
