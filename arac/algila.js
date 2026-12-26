/* İki hazır insan algılayıcısı, tarayıcıda çalışır; fotoğraf hiçbir yere gönderilmez.
   YOLOX-nano (2021, Apache-2.0) ve SSDLite MobileNetV3 (torchvision, BSD-3). İkisi de COCO ile eğitilmiş, bizim için değiştirilmedi. */
const ALGILA = (() => {
  let Y, S, hazir;
  const kur = (ilerle = () => {}) => hazir ||= (async () => {
    ort.env.wasm.wasmPaths = new URL('../ort/', location.href).href; ort.env.wasm.numThreads = 1;
    ilerle('İndiriliyor (1/3)'); const y = await al('../model/yolox_nano.onnx');
    ilerle('İndiriliyor (2/3)'); const s = await al('../model/ssdlite.onnx');
    ilerle('İndiriliyor (3/3)'); ort.env.wasm.wasmBinary = await ac('../ort/ort-wasm-simd-threaded.wasm.gz'); ilerle('Hazırlanıyor'); Y = await ort.InferenceSession.create(y); S = await ort.InferenceSession.create(s); ilerle('Hazır');
  })().catch(e => { hazir = null; throw e; });
  const al = async u => { const r = await fetch(u); if (!r.ok) throw new Error('indirilemedi: ' + u); return new Uint8Array(await r.arrayBuffer()); };
  /* sıkıştırılmış dosyayı açar; tarayıcı açamıyorsa aynı dosyanın açık hâlini npm dağıtımından alır */
  const ac = async u => { const b = await al(u); if (b[0] !== 0x1f || b[1] !== 0x8b) return b; if (!('DecompressionStream' in window)) return al('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.wasm'); return new Uint8Array(await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()); };
  const tuval = (w, h) => { const c = document.createElement('canvas'); c.width = w; c.height = h; return [c, c.getContext('2d', { willReadFrequently: true })]; };
  /* d = 0, 90 (saat yönü) ya da 270 derece döndürülmüş kareyi n x n girişe çizer */
  function giris(src, W, H, d, n, oran) {
    const w = d ? H : W, h = d ? W : H, [c, x] = tuval(n, n); let kx = n / w, ky = n / h;
    if (oran) { kx = ky = Math.min(kx, ky); x.fillStyle = 'rgb(114,114,114)'; x.fillRect(0, 0, n, n); }
    x.imageSmoothingQuality = 'high'; x.scale(kx, ky);
    if (d === 90) { x.translate(H, 0); x.rotate(Math.PI / 2); } else if (d === 270) { x.translate(0, W); x.rotate(-Math.PI / 2); }
    x.drawImage(src, 0, 0, W, H); const px = x.getImageData(0, 0, n, n).data; c.width = c.height = 0; return [px, kx, ky];
  }
  /* döndürülmüş karedeki merkez ve boyutu asıl kareye (0-1) çevirir */
  const geri = (cx, cy, w, h, W, H, d) => d === 90 ? [cy / W, (H - cx) / H, h / W, w / H] : d === 270 ? [(W - cy) / W, cx / H, h / W, w / H] : [cx / W, cy / H, w / W, h / H];
  const enIyi = (L, n = 6) => { L.sort((a, b) => b[0] - a[0]); const K = []; for (const a of L) { if (K.length >= n) break; if (!K.some(b => Math.abs(a[1] - b[1]) < .3 * Math.max(a[3], b[3]) && Math.abs(a[2] - b[2]) < .3 * Math.max(a[4], b[4]))) K.push(a.map(v => Math.round(v * 1000) / 1000)); } return K; };
  async function yolox(src, W, H, d) {
    const n = 416, [p, k] = giris(src, W, H, d, n, true), t = new Float32Array(3 * n * n), a = n * n;
    for (let i = 0; i < a; i++) { t[i] = p[4 * i + 2]; t[a + i] = p[4 * i + 1]; t[2 * a + i] = p[4 * i]; }                 // BGR, 0-255
    const o = (await Y.run({ images: new ort.Tensor('float32', t, [1, 3, n, n]) })).output.data, L = []; let i = 0;
    for (const s of [8, 16, 32]) for (let y = 0; y < n / s; y++) for (let x = 0; x < n / s; x++, i++) {
      const j = i * 85, g = o[j + 4] * o[j + 5]; if (g > .08) L.push([g, ...geri((o[j] + x) * s / k, (o[j + 1] + y) * s / k, Math.exp(o[j + 2]) * s / k, Math.exp(o[j + 3]) * s / k, W, H, d)]);
    } return enIyi(L);
  }
  async function ssd(src, W, H, d) {
    const n = 320, [p] = giris(src, W, H, d, n, false), t = new Float32Array(3 * n * n), a = n * n;
    for (let i = 0; i < a; i++) { t[i] = p[4 * i] / 255; t[a + i] = p[4 * i + 1] / 255; t[2 * a + i] = p[4 * i + 2] / 255; }
    const r = await S.run({ x: new ort.Tensor('float32', t, [1, 3, n, n]) }), P = r.p.data, B = r.kutu.data, w = d ? H : W, h = d ? W : H, L = [];
    for (let i = 0; i < P.length; i++) if (P[i] > .08) { const [x0, y0, x1, y1] = B.subarray(4 * i, 4 * i + 4); L.push([P[i], ...geri((x0 + x1) / 2 * w, (y0 + y1) / 2 * h, (x1 - x0) * w, (y1 - y0) * h, W, H, d)]); }
    return enIyi(L);
  }
  /* Bir kare: iki algılayıcı x üç yön. Dönen: {y:[[..],[..],[..]], s:[...]}; her aday [güven, merkez x, merkez y, en, boy] (0-1) */
  async function kare(src) { const W = src.width || src.videoWidth, H = src.height || src.videoHeight, o = { y: [], s: [] }; for (const d of [0, 90, 270]) { o.y.push(await yolox(src, W, H, d)); o.s.push(await ssd(src, W, H, d)); } return o; }
  return { kur, kare };
})();
