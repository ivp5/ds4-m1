const D = globalThis.Deno, args = D ? D.args : process.argv.slice(2), fs = D ? null : await import('node:fs');
const [file, spans, out, real, way] = args;
const text = D ? D.readTextFileSync(file) : fs.readFileSync(file, 'utf8');
const lines = text.split('\n'), n = lines.length;
const deep = new Int32Array(n + 1), odd = new Uint8Array(n + 1), last = new Array(n).fill('');
{
  let d = 0, mode = '', l = 0, before = '';
  const stack = [];
  for (let i = 0; i < text.length; i++) {
    const c = text[i], e = text[i + 1];
    if (c === '\n') { if (mode === '/') mode = ''; l++; deep[l] = d; odd[l] = mode ? 1 : 0; continue; }
    if (mode === '/') continue;
    if (mode === '*') { if (c === '*' && e === '/') mode = '', i++; continue; }
    if (mode) {
      if (c === '\\') { i++; if (text[i] === '\n') i--; continue; }
      if (mode === '`' && c === '$' && e === '{') { stack.push(d); d++; mode = ''; i++; before = '{'; continue; }
      if (mode === 'r' && c === '[') { while (i + 1 < text.length && text[i + 1] !== ']' && text[i + 1] !== '\n') i += text[i + 1] === '\\' ? 2 : 1; continue; }
      if (c === mode || (mode === 'r' && c === '/')) mode = '', before = 'x', last[l] = c;
      continue;
    }
    if (c === ' ' || c === '\t' || c === '\r') continue;
    if (c === '/' && e === '/') { mode = '/'; continue; }
    if (c === '/' && e === '*') { mode = '*'; i++; continue; }
    if (c === '"' || c === "'" || c === '`') { mode = c; last[l] = c; continue; }
    if (c === '/' && /^$|[(,=:[!&|?{};+\-*%~^<>]/.test(before)) { mode = 'r'; last[l] = c; continue; }
    if (c === '}' && stack.length && stack[stack.length - 1] === d - 1) { stack.pop(); d--; mode = '`'; continue; }
    if (c === '(' || c === '[' || c === '{') d++;
    if (c === ')' || c === ']' || c === '}') d--;
    before = /[\w$]/.test(c) && /\breturn$/.test(text.slice(Math.max(0, i - 6), i + 1)) ? '' : c;
    last[l] = c;
  }
}
const names = (s, taken) => {
  const r = []; let d = 0, one = '';
  for (const c of s + ',') { if (c === ',' && !d) { if (!taken && /^\s*\{/.test(one)) { let e = one.indexOf('{') + 1, k = 1; const from = e; while (e < one.length && k) k += '([{'.includes(one[e]) ? 1 : ')]}'.includes(one[e]) ? -1 : 0, e++; r.push(...names(one.slice(from, e - 1), true)); one = ''; continue; } const m = one.match(/^\s*(?:\.\.\.)?\s*(?:(?:public|private|protected|readonly)\s+)*([A-Za-z_$][\w$]*)(?:\s*:\s*([A-Za-z_$][\w$]*)\s*(?:=|$))?/); if (m && taken && m[2]) m[1] = m[2]; if (m && m[1] !== 'this') r.push(m[1]); one = ''; continue; } d += '([{<'.includes(c) ? 1 : ')]}>'.includes(c) ? -1 : 0; one += c; }
  return r;
};
const ID = "typeof __held_id === 'undefined' ? 0 : __held_id", said = ks => ks.map(k => ', ' + JSON.stringify(k) + ', () => ' + k).join('');
const note = (l, ks) => ks.length ? ` globalThis.__held_?.(${ID}, ${l + 1}${said(ks)});` : '', begins = (l, ks) => ` const __held_id = globalThis.__held_?.(-1, ${l + 1}${said(ks)});`;
const behind = new Map(), add = (l, s) => behind.set(l, (behind.get(l) ?? '') + s), anew = new Map();
const CALL = /((?:this|[A-Za-z_$][\w$]*)(?:\.#?[\w$]+|\[[^\][]*\]|\((?:[^()'"\x60]|'[^']*'|"[^"]*")*\))*)\.(exec|test|match)\(\s*((?:this|[A-Za-z_$][\w$]*)(?:\.#?[\w$]+|\[[^\][]*\])*)\s*\)/g;
const patterns = (l, s) => s.replace(CALL, (all, a, kind, b) => { const [re, t] = kind === 'match' ? [b, a] : [a, b]; return 'globalThis.__held_.re(' + ID + ', ' + (l + 1) + ', ' + JSON.stringify(re) + ', ' + re + ', ' + t + ", '" + kind + "')"; });
const split = s => {
  const r = []; let d = 0, from = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (c === "'" || c === '"' || c === '\x60') { let j = i + 1; while (j < s.length && s[j] !== c) j += s[j] === '\\' ? 2 : 1; if (j >= s.length) return null; i = j; continue; }
    if (c === '/' && /(?:^|[(,=:!&|?{\[])\s*$/.test(s.slice(0, i))) { let j = i + 1, k = false; while (j < s.length && (k || s[j] !== '/')) { if (s[j] === '\\') j++; else if (s[j] === '[') k = true; else if (s[j] === ']') k = false; j++; } i = j; continue; }
    if ('([{'.includes(c)) d++; else if (')]}'.includes(c)) { if (--d < 0) return null; }
    else if (!d && (s.startsWith('&&', i) || s.startsWith('||', i))) { r.push([s.slice(from, i), s.slice(i, i + 2)]); from = ++i + 1; }
    else if (!d && ((c === '?' && s[i + 1] !== '.' && s[i + 1] !== '?' && s[i - 1] !== '?') || c === ',')) return null;
  }
  if (d) return null; r.push([s.slice(from), '']); return r;
};
const parts = (l, s) => { const r = split(s); return !r ? patterns(l, s) : r.map(([p, op]) => {
  const [, not, x, end] = p.match(/^(\s*!*\s*)([\s\S]*?)(\s*)$/); if (!x || (r.length === 1 && /^[\w$]+$/.test(x))) return p + op;
  if (x[0] === '(' && x[x.length - 1] === ')' && (split(x.slice(1, -1)) ?? []).length > 1) return not + '(' + parts(l, x.slice(1, -1)) + ')' + end + op;
  return not + 'globalThis.__held_.is(' + ID + ', ' + (l + 1) + ', ' + JSON.stringify(x.length > 90 ? x.slice(0, 86) + ' ...' : x) + ', ' + patterns(l, x) + ')' + end + op; }).join(''); };
const conditions = (l, s) => {
  const m = s.match(/^(\s*(?:\}\s*)?(?:else\s+)?(?:if|while)\s*\()/); if (!m) return patterns(l, s); let i = m[0].length, d = 1, q = '';
  for (; i < s.length && d; i++) { const c = s[i]; if (q) { if (c === '\\') i++; else if (c === q) q = ''; } else if (c === "'" || c === '"' || c === '\x60') q = c; else if (c === '(') d++; else if (c === ')') d--; }
  return d ? patterns(l, s) : m[0] + parts(l, s.slice(m[0].length, i - 1)) + ')' + patterns(l, s.slice(i)); };
let done = 0;
for (const [a, b] of spans.split(',').map(x => x.split('-').map(Number)).sort((x, y) => x[0] - y[0] || y[1] - x[1])) {
  if (b <= done) continue; done = b; const base = deep[a - 1];
  for (let l = a - 1; l < b && l < n; l++) {
    const s = lines[l]; if (odd[l]) continue; if (deep[l] > base && !/^\s*(?:\/\/|\*|\/\*)/.test(s)) anew.set(l, conditions(l, s));
    let end = l; while (end < b && end < n - 1 && deep[end + 1] > deep[l]) end++;
    let m;
    const head = !/^\s*(?:if|for|while|switch|catch|else|return|do|try|with)\b/.test(s) && (m = s.match(/^\s*(?:(?:export|default|async|static|public|private|protected|override|get|set)\s+)*(?:function\s*\*?\s*)?[\w$#]*\s*(?:<[^>]*>)?\(/) ?? s.match(/=\s*(?:async\s+)?(?:function\s*[\w$]*\s*)?\(/) ?? s.match(/[,(]\s*(?:async\s+)?\(/));
    if (head) {
      let i = m.index + m[0].length, d = 1, inner = '', k = l, t = s;
      for (; d && k < l + 12 && k < n; ) { if (i >= t.length) { k++; i = 0; t = lines[k] ?? ''; inner += ' '; continue; } const c = t[i++]; d += '([{'.includes(c) ? 1 : ')]}'.includes(c) ? -1 : 0; if (d) inner += c; }
      if (!d && last[k] === '{' && /\{\s*(?:\/\/.*)?$/.test(lines[k]) && /^\s*(?::[^=]*|=>|:.*=>)?\s*\{?\s*(?:\/\/.*)?$/.test(t.slice(i))) add(k, begins(l, names(inner)));
    }
    if (deep[l] <= base && l > a - 1) continue;
    if ((m = s.match(/^\s*for\s*(?:await\s*)?\(\s*(?:const|let|var)\s+(?:([\w$]+)|[[{]([^\]}]*)[\]}])\s*(?:=|of\b|in\b)/)) && last[l] === '{') { add(l, note(l, m[1] ? [m[1]] : names(m[2], true))); continue; }
    if (deep[l] <= base) continue;
    let up = l - 1; while (up >= 0 && !lines[up].trim()) up--;
    const bare = up >= 0 && /(?:\)|\belse|=>)\s*$/.test(lines[up].replace(/\/\/.*$/, ''));
    const closed = last[end] === ';' && /;\s*(?:\/\/.*)?$/.test(lines[end]);
    if ((m = s.match(/^(\s*)return\s+(?=\S)/)) && closed && deep[end + 1] === deep[l]) {
      const tail = lines[end].search(/;\s*(?:\/\/.*)?$/), open_ = m[0] + `globalThis.__held_(${ID}, ${l + 1}, 'returns', (`; if (end === l) anew.set(l, open_ + patterns(l, s.slice(m[0].length, tail)) + '));' + s.slice(tail + 1)); else { anew.set(l, open_ + patterns(l, s.slice(m[0].length))); anew.set(end, lines[end].slice(0, tail) + '));' + lines[end].slice(tail + 1)); }
      l = end; continue;
    }
    if (bare || !closed || deep[end + 1] !== deep[l]) continue;
    if ((m = s.match(/^\s*(?:const|let|var)\s+(?:([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=|[[{]([^\]}]*)[\]}]\s*(?::[^=]+)?=)/))) add(end, note(l, m[1] ? [m[1]] : names(m[2], true)));
    else if ((m = s.match(/^\s*((?:this|[A-Za-z_$][\w$]*)(?:\.#?[A-Za-z_$][\w$]*)*)\s*(?:[-+*\/%&|^]|\*\*|\?\?|\|\||&&|<<|>>>?)?=(?![=>])/))) add(end, note(l, [m[1]]));
  }
}
for (const [l, s] of anew) lines[l] = s;
for (const [l, s] of behind) lines[l] += s;
function took(re, s, from) {
  const flags = re.flags.replace(/[gyd]/g, ''), src = re.source, literal = /^(?:[^\\[\](){}*+?.^$|]|\\[^A-Za-z0-9])$/;
  const read = (t, i, g) => {
    const alts = [[]];
    while (i < t.length && t[i] !== ')') {
      if (t[i] === '|') { alts.push([]); i++; continue; }
      const at = i, g0 = g; let inner = null, open = '';
      if (t[i] === '\\') i += /^\\(?:u\{[^}]*\}|u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|[pP]\{[^}]*\}|k<[^>]*>|c[A-Za-z]|\d+|[^])/.exec(t.slice(i))[0].length;
      else if (t[i] === '[') { i++; while (i < t.length && t[i] !== ']') i += t[i] === '\\' ? 2 : 1; i++; }
      else if (t[i] === '(') { open = /^\((?:\?(?::|=|!|<=|<!|<[^>]+>|[a-z-]+:))?/.exec(t.slice(i))[0]; if (open === '(' || /^\(\?<[^=!]/.test(open)) g++; const r = read(t, i + open.length, g); inner = r[0]; i = r[1] + 1; g = r[2]; }
      else i++;
      const q = /^(?:[*+?]|\{\d+(?:,\d*)?\})\??/.exec(t.slice(i)); if (q) i += q[0].length;
      alts[alts.length - 1].push({ t: t.slice(at, i), q: q ? q[0] : '', open, inner, g0, n: g - g0 });
    }
    return [alts, i, g];
  };
  const run = (items, where, still) => {
    let k = 0; const at = items.map(x => { const y = k + 1; k += 1 + x.n; return y; });
    const p = items.map(x => '(' + x.t.replace(/\\(\\|[1-9]\d*)/g, (m, d) => { if (d === '\\') return m; const j = items.findIndex(y => +d > y.g0 && +d <= y.g0 + y.n); return j < 0 ? '(?:)' : '\\' + (at[j] + +d - items[j].g0); }) + ')').join('');
    try { const r = new RegExp(p, flags + (still ? 'y' : 'g')); r.lastIndex = where; const m = r.exec(s); return m && { m, at }; } catch { return null; }
  };
  const cut = t => t.length > 90 ? t.slice(0, 50) + ' ... ' + t.slice(-30) : t, says = t => cut(JSON.stringify(t)), name = t => '\x60' + (t.length > 70 ? t.slice(0, 66) + '...' : t) + '\x60';
  const r0 = new RegExp(src, flags + 'g'); r0.lastIndex = from; const m0 = r0.exec(s); let [alts] = read(src, 0, 0);
  const show = (items, r) => { const out = []; items.forEach((x, i) => { const t = r.m[r.at[i]] ?? '', l = out[out.length - 1]; if (l && literal.test(x.t) && l.lit) { l.t += x.t; l.x += t; } else out.push({ t: x.t, x: t, lit: literal.test(x.t) }); }); return out.filter(p => p.x || p.t === '$').slice(0, 12).map(p => name(p.t) + (p.t === '$' ? ' is the end' : ' took ' + says(p.x))).join(', '); };
  if (!m0) {
    let best = null; for (const items of alts.slice(0, 40)) for (let i = items.length - 1; i > 0; i--) { const r = run(items.slice(0, i), from, false); if (r && r.m[0]) { const end = r.m.index + r.m[0].length; if (!best || r.m[0].length > best.n) best = { n: r.m[0].length, t: show(items.slice(0, i), r) + ', then ' + name(items[i].t) + ' meets ' + says(s.slice(end, end + 24)) }; break; } }
    return best ? 'no match: ' + best.t : '';
  }
  const where = m0.index, pick = (alts, a, b) => alts.map(x => [...a, ...x, ...b]).find(x => run(x, where, true)?.m[0] === m0[0]);
  let items = pick(alts, [], []); if (!items) return '';
  for (let round = 0; round < 8; round++) {
    const i = items.findIndex(x => x.inner && !x.q && !x.shut && !/^\(\?(?:=|!|<=|<!)/.test(x.open)); if (i < 0) break;
    const next = pick(items[i].inner, items.slice(0, i), items.slice(i + 1)); if (next && next.length < 40) items = next; else items = items.map((x, j) => j === i ? { ...x, shut: true } : x);
  }
  return show(items, run(items, where, true));
}
function seen(v, D, u) {
  let t; try { t = D ? D.inspect(v, { depth: 2, strAbbreviateSize: 140, iterableLimit: 8, breakLength: Infinity }) : u ? u.inspect(v, { depth: 2, maxStringLength: 140, maxArrayLength: 8, breakLength: Infinity }) : JSON.stringify(v) ?? String(v); } catch { t = '?'; }
  t = t.replace(/\s+/g, ' ').replace(/[\p{M}\p{Cf}\p{Zl}\p{Zp}]|(?! )\p{Zs}/gu, c => '\\u{' + c.codePointAt(0).toString(16) + '}'); if (t.length > 190) t = t.slice(0, 180) + ' ...';
  if (typeof v === 'string' && v && [...v].length < 3 && /[^ -~\s]/.test(v)) t += ' (' + [...v].map(c => /\p{M}/u.test(c) ? 'a combining mark, \\p{M}' : /\p{Cf}/u.test(c) ? 'an invisible format character, \\p{Cf}' : /\p{L}/u.test(c) ? 'a letter, \\p{L}' : /\p{N}/u.test(c) ? 'a number, \\p{N}' : /\p{P}/u.test(c) ? 'punctuation, \\p{P}' : /\p{S}/u.test(c) ? 'a symbol, \\p{S}' : /\s/.test(c) ? 'a space' : 'of no such kind').join('; ') + ')';
  return t;
}
function recorder(real, out, took, seen) {
  const calls = new Map(), heads = new Map(), often = new Map(), D = globalThis.Deno, P = globalThis.process, u = D ? null : P?.getBuiltinModule?.('node:util'), say = v => seen(v, D, u); let spent = 0, next = 0;
  const fresh = () => ({ m: new Map(), parts: new Map(), how: new Map() }), of = id => { let c = calls.get(id ?? 0); if (!c) calls.set(id ?? 0, c = fresh()); return c; };
  const whole = (c, l) => { const t = c.m.get(l), k = c.parts.get(l), h = c.how.get(l); return [t, k && [...k].map(([n, x]) => n + ' is ' + x).join(', '), h && [...h].map(([n, x]) => n + ': ' + x).join('; ')].filter(Boolean).join('; '); };
  const write = () => {
    const all = new Map(), put = c => { for (const l of new Set([...c.m.keys(), ...c.parts.keys(), ...c.how.keys()])) all.set(l, whole(c, l)); }; if (calls.has(0)) put(calls.get(0));
    for (const [l, q] of heads) {
      const size = c => c.m.size + c.parts.size, cs = q.map(id => calls.get(id)).filter(Boolean), most = Math.max(0, ...cs.map(size)), far = cs.filter(c => size(c) >= most - 1); if (!far.length) continue; put(far[far.length - 1]); const short = t => t.length > 120 ? t.slice(0, 116) + ' ...' : t;
      if (far.length > 1) all.set(l, (all.get(l) ?? '') + '. ' + far.length + ' calls went as far as this one' + (far.length > 8 ? ', the last eight' : '') + ': ' + far.slice(-8).map((c, i) => (i + 1) + ') ' + short(c.m.get(l) || 'nothing') + ' gave ' + short(c.gave ?? 'nothing')).join('; '));
    }
    let s = ''; for (const [l, t] of all) s += real + '\t' + l + '\t' + (often.get(l) ?? 1) + '\t' + t.replace(/[\t\n\r]/g, ' ') + '\n';
    try { D ? D.writeTextFileSync(out, s, { append: true }) : P.getBuiltinModule('node:fs').appendFileSync(out, s); } catch {}
  };
  D ? globalThis.addEventListener('unload', write) : P?.on?.('exit', write);
  const timed = f => { if (spent > 3000) return; const t0 = performance.now(); try { f(); } catch {} spent += performance.now() - t0; };
  const held = (id, l, ...kv) => {
    let c; if (id === -1) { id = ++next; calls.set(id, c = fresh()); const q = heads.get(l) ?? []; heads.set(l, q); q.push(id); if (q.length > 400) { const drop = calls.get(q[0])?.m.size > calls.get(q[1])?.m.size ? 1 : 0; calls.delete(q[drop]); q.splice(drop, 1); } } else c = of(id);
    often.set(l, (often.get(l) ?? 0) + 1); const p = []; timed(() => { for (let i = 0; i < kv.length; i += 2) { if (kv[i] === 'returns') { p.push('returns ' + (c.gave = say(kv[i + 1]))); continue; } try { const v = kv[i + 1](); if (typeof v !== 'function') p.push(kv[i] + ' = ' + say(v)); } catch {} } }); if (p.length || !c.m.has(l)) c.m.set(l, p.join(', '));
    return kv[0] === 'returns' ? kv[1] : id;
  };
  held.is = (id, l, name, v) => { timed(() => { if (typeof v === 'function') return; const c = of(id), k = c.parts.get(l) ?? new Map(); c.parts.set(l, k); const t = say(v); k.set(name, t.length > 100 ? t.slice(0, 90) + ' ...' : t); }); return v; };
  held.re = (id, l, name, re, s, kind) => { const from = re instanceof RegExp && (re.global || re.sticky) ? re.lastIndex : 0; if (re instanceof RegExp && typeof s === 'string') timed(() => { const h = took(re, s, from); if (h) { const c = of(id), k = c.how.get(l) ?? new Map(); c.how.set(l, k); k.set(name, h); } }); return kind === 'match' ? s.match(re) : re[kind](s); };
  return held;
}
function births(real, out) {
  const g = globalThis.__births ??= { text: new Map(), thing: new WeakMap(), up: new WeakMap(), n: 0, spent: 0, at: null }, D = globalThis.Deno, P = globalThis.process, own = new Map(); let next = 0;
  const note = (v, l, name, id) => {
    if (typeof v === 'string') { if (v && v.length < 20000 && !g.text.has(v)) g.text.set(v, [real, l, name, ++g.n, own.get(id)]); return; }
    if (!v || typeof v !== 'object') return; if (!g.thing.has(v)) g.thing.set(v, [real, l, name]);
    if (Array.isArray(v)) { const w = v[v.length - 1]; if (typeof v.index === 'number' && typeof v[0] === 'string') note(v[0], l, name + '[0]', id); if (typeof w === 'string') note(w, l, name, id); } else { let n = 0; for (const k in v) { if (++n > 14) break; if (typeof v[k] === 'string') note(v[k], l, name + '.' + k, id); else if (v[k] && typeof v[k] === 'object' && !g.up.has(v[k])) g.up.set(v[k], v); } }
  };
  const timed = f => { if (g.spent > 3000) return; const t0 = performance.now(); try { f(); } catch {} g.spent += performance.now() - t0; };
  const sides = t => {
    t = t.replace(/\x1b\[[0-9;]*m/g, ''); let m, a = '', b = '';
    if ((m = t.match(/\[Diff\] Actual \/ Expected\s*\n([\s\S]*?)(?:\n\s*\n\s*(?:throw|at|error:|\w+Error)|\n {2,4}at |$)/))) { const x = [], y = []; for (const l of m[1].split('\n')) { const s = l.replace(/^\s{0,4}/, l.startsWith('    ') ? '    ' : ''), c = l.replace(/^ {0,2}/, '')[0], v = l.replace(/^\s{0,2}[-+]\s{3}|^\s{4,6}/, '').replace(/\\n$/, '\n').replace(/\\r/g, '\r'); if (!l.trim()) continue; if (c === '-') x.push(v); else if (c === '+') y.push(v); else x.push(v), y.push(v); } a = x.join(''), b = y.join(''); }
    else if ((m = t.match(/\+ actual - expected\s*\n([\s\S]*?)(?:\n\s*at |\n\s*\n\s*\n|$)/)) || (m = t.match(/- Expected[^\n]*\n\s*\+ Received[^\n]*\n([\s\S]*?)(?:\n\s*at |\n\s*❯|$)/))) { const x = [], y = []; for (const l of m[1].split('\n')) { if (!l.trim()) continue; const c = l.trim()[0], v = l.replace(/^\s*[-+] ?/, ''); if (c === '+') x.push(v); else if (c === '-') y.push(v); else x.push(l), y.push(l); } a = x.join('\n'), b = y.join('\n'); }
    else if ((m = t.match(/^\s*(['"\x60])([\s\S]*?)\1 !== (['"\x60])([\s\S]*?)\3\s*$/m))) a = m[2], b = m[4];
    else if ((m = t.match(/Expected:? "([\s\S]*?)"\s*\n\s*Received:? "([\s\S]*?)"/))) a = m[2], b = m[1];
    else if ((m = t.match(/expected '([\s\S]*?)' to (?:be|equal|deeply equal|strictly equal|match) '([\s\S]*?)'/))) a = m[1], b = m[2];
    const clean = s => { s = s.trim(); if (/^(['"\x60])[\s\S]*\1,?$/.test(s)) s = s.replace(/,$/, '').slice(1, -1); return /\\[nrt"'\\]/.test(s) && !s.includes('\n') ? s.replace(/\\(.)/g, (_, c) => ({ n: '\n', r: '\r', t: '\t' })[c] ?? c) : s; };
    return a || b ? [clean(a), clean(b)] : null;
  };
  const tell = () => {
    if (g.told) return; g.told = true; let said = ''; const f = D ? D.env.get('HANDS_SAID') : P?.env?.HANDS_SAID, read = p => D ? D.readTextFileSync(p) : P.getBuiltinModule('node:fs').readFileSync(p, 'utf8'); try { said = read(f); } catch { return; } const two = sides(said); if (!two) return;
    const flat = s => s.replace(/\s+/g, ' '), [a, b] = two.map(flat); let p = 0;
    const texts = [...g.text].map(([v, w]) => [flat(v), w]); while (p < a.length && p < b.length && a[p] === b[p]) p++; let s = 0; while (s < a.length - p && s < b.length - p && a[a.length - 1 - s] === b[b.length - 1 - s]) s++;
    const over = (lo, hi) => { const r = [], seen = new Set(); for (const [v, w] of texts) { if (v.length < hi - lo) continue; for (let i = a.indexOf(v); i >= 0; i = a.indexOf(v, i + 1)) if (i <= lo && i + v.length >= hi) { r.push([v, w]); break; } } r.sort((x, y) => x[0].length - y[0].length || x[1][3] - y[1][3]); return r.filter(([, w]) => { const k = w[0] + w[1]; return seen.has(k) ? false : seen.add(k); }); };
    const q = t => { t = JSON.stringify(t); return t.length > 110 ? t.slice(0, 60) + ' ... ' + t.slice(-40) : t; }, line = w => { try { return read(w[0]).split('\n')[w[1] - 1].trim().slice(0, 140); } catch { return ''; } }, place = w => (w[0].startsWith(g.root) ? w[0].slice(g.root.length) : w[0]) + ':' + w[1] + ': \x60' + line(w) + '\x60', places = [], says = [];
    let hi = a.length - s, lo = p; if (hi - lo < 2) lo = Math.max(0, p - 1), hi = Math.min(a.length, Math.max(hi, p + 1)); let f1 = over(lo, hi); { const there = v => { for (let i = a.indexOf(v); i >= 0 && i <= p; i = a.indexOf(v, i + 1)) if (i + v.length > p) return true; return false; }, at = texts.filter(([v]) => v.trim().length > 3 && !b.includes(v.trim()) && there(v)).sort((x, y) => x[0].length - y[0].length || x[1][3] - y[1][3])[0]; if (at) f1 = [at, ...over(Math.max(0, p - 1), Math.min(a.length, p + 1)).filter(x => x[0].length > at[0].length)]; }   /* what also stands in the wanted text is innocent */
    if (!f1.length || f1[0][0].length > (hi - lo) * 4 + 80) { const near = over(Math.max(0, p - 1), Math.min(a.length, p + 1)); if (near.length) f1 = near; }
    says.push('The result parts from what the test wants behind ' + q(a.slice(Math.max(0, p - 40), p)) + ': it has ' + q(a.slice(p, a.length - s + 12).slice(0, 90)) + ' for ' + q(b.slice(p, b.length - s + 12).slice(0, 90)) + '.');
    if (f1.length) { const [v, w] = f1[0]; let of = w[4]; if (Array.isArray(of) && g.up.has(of)) of = g.up.get(of); const by = of && g.thing.get(of); let t = 'There ' + q(v) + ' was made at ' + place(w); if (by && by[1] !== w[1]) places.push(by), t += ' out of ' + (of.type ? 'a ' + JSON.stringify(of.type) : 'an object') + ', itself made at ' + place(by); places.push(w); if (f1[1] && f1[1][0].length < 300) places.push(f1[1][1]), t += ', and built into ' + q(f1[1][0]) + ' at ' + place(f1[1][1]); says.push(t + '.'); }
    let o = ''; for (const w of places) o += 'PLACE\t' + (w[0].startsWith(g.root) ? w[0].slice(g.root.length) : w[0]) + '\t' + w[1] + '\n'; o += says.join(' ').replace(/\n/g, ' ') + '\nTIME\t' + (g.spent / 1000).toFixed(2) + '\t' + g.text.size + '\n';
    try { D ? D.writeTextFileSync(out, o, { append: true }) : P.getBuiltinModule('node:fs').appendFileSync(out, o); } catch {}
  };
  if (!g.at) { g.at = tell; g.root = (D ? D.env.get('HANDS_AT') : P?.env?.HANDS_AT) ?? ''; if (g.root && !g.root.endsWith('/')) g.root += '/'; D ? globalThis.addEventListener('unload', tell) : P?.on?.('exit', tell); }
  const held = (id, l, ...kv) => { if (id === -1) id = ++next; if (kv[0] === 'returns') { timed(() => note(kv[1], l, 'returns', id)); return kv[1]; } timed(() => { for (let i = 0; i < kv.length; i += 2) { let v; try { v = kv[i + 1](); } catch { continue; } if (v && typeof v === 'object' && !own.has(id)) own.set(id, v); if (own.size > 5000) own.clear(); note(v, l, kv[i], id); } }); return id; };
  held.is = (id, l, name, v) => v; held.re = (id, l, name, re, s, kind) => kind === 'match' ? s.match(re) : re[kind](s); return held;
}
const mine = '__held_' + [...real].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7).toString(36);
const front = way === 'origin' ? 'globalThis.__held_ ??= (' + births + ')(' + JSON.stringify(real) + ', ' + JSON.stringify(out) + ');' : 'globalThis.__held_ ??= (' + recorder + ')(' + JSON.stringify(real) + ', ' + JSON.stringify(out) + ', ' + took + ', ' + seen + ');';
const shebang = lines[0]?.startsWith('#!') ? lines.shift() + '\n' : '';
const whole = (shebang + '// @ts-nocheck\n' + front + '\n' + lines.join('\n')).replaceAll('globalThis.__held_', 'globalThis.' + mine);
D ? D.writeTextFileSync(file, whole) : fs.writeFileSync(file, whole);
