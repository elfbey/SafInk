// Tauri köprüsü. Tauri dışında (yalnızca `npm run dev` + tarayıcı) sahte arka uç kullanılır; üretim derlemesinde mock yoktur.
import { invoke as tInvoke } from '@tauri-apps/api/core';

export const inTauri = typeof window !== 'undefined' && '__TAURI_INTERNALS__' in window;
const useMock = import.meta.env.DEV && !inTauri;
const mock = useMock ? import('./mock') : null;

export async function invoke<T>(cmd: string, args?: any, opts?: any): Promise<T> {
  if (mock) return (await mock).invoke(cmd, args, opts) as T;
  return tInvoke<T>(cmd, args, opts);
}

export async function listen<T>(ch: string, cb: (ev: { payload: T }) => void): Promise<() => void> {
  if (mock) return (await mock).listen(cb as any);
  const { listen } = await import('@tauri-apps/api/event');
  return listen<T>(ch, cb);
}

export async function onDragDrop(cb: (p: { type: string; paths: string[] }) => void): Promise<() => void> {
  if (!inTauri) return () => {};
  const { getCurrentWebview } = await import('@tauri-apps/api/webview');
  return getCurrentWebview().onDragDropEvent((ev) => cb(ev.payload as any));
}

export async function pick(o: { directory?: boolean; multiple?: boolean; title?: string; filters?: { name: string; extensions: string[] }[] }): Promise<string | string[] | null> {
  if (mock) return (await mock).pick(o);
  const { open } = await import('@tauri-apps/plugin-dialog');
  return open(o) as any;
}

const isWin = typeof navigator !== 'undefined' && /Windows/i.test(navigator.userAgent);
const isAndroid = typeof navigator !== 'undefined' && /Android/i.test(navigator.userAgent);
// Tauri maps custom URI schemes to http://<scheme>.localhost on Windows and Android.
// macOS, iOS and Linux use <scheme>://localhost instead.
const base = (isWin || isAndroid) ? 'http://safink.localhost' : 'safink://localhost';

/** Bir sayfa katmanının 1024 karosunu getirir; yoksa null. */
export async function tile(page: number, layer: string, tx: number, ty: number, v: number | string): Promise<ImageBitmap | null> {
  if (mock) return (await mock).tile(page, layer, tx, ty);
  try {
    const r = await fetch(`${base}/tile/${page}/${layer}/${tx}/${ty}?v=${v}`);
    if (!r.ok) return null;
    return await createImageBitmap(await r.blob(), { colorSpaceConversion: 'none' });
  } catch { return null; }
}

let mockThumbs: ((p: number) => string) | null = null;
/** mock yüklenene kadar bekle (main.ts). */
export const ready: Promise<void> = mock ? mock.then((m) => { mockThumbs = m.thumb; }) : Promise.resolve();
export const thumbUrl = (page: number, v: number | string) => (mockThumbs ? mockThumbs(page) : `${base}/thumb/${page}?v=${v}`);


/** Android SAF dosya seçimlerini küçük gruplar hâlinde uygulama içi byte dizilerine dönüştürür. */
export const isMobilePlatform = typeof navigator !== 'undefined' && /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);

export async function readMobileImageBatches(paths: string[], batchSize = 4): Promise<number[][][]> {
  const { readFile } = await import('@tauri-apps/plugin-fs');
  const batches: number[][][] = [];
  for (let start = 0; start < paths.length; start += batchSize) {
    const batch: number[][] = [];
    for (const path of paths.slice(start, start + batchSize)) {
      const bytes = await readFile(path);
      if (bytes.byteLength) batch.push(Array.from(bytes));
    }
    if (batch.length) batches.push(batch);
  }
  return batches;
}

/** Zip arşivini Android'in yerel Kaydet iletişim kutusuna aktarır. */
export async function saveMobileArchive(sourcePath: string, defaultName = 'SafInk-temizlenenler.zip'): Promise<boolean> {
  const [{ save }, { readFile, writeFile, remove }] = await Promise.all([
    import('@tauri-apps/plugin-dialog'),
    import('@tauri-apps/plugin-fs')
  ]);
  const target = await save({ defaultPath: defaultName, filters: [{ name: 'ZIP arşivi', extensions: ['zip'] }] });
  if (!target) return false;
  const bytes = await readFile(sourcePath);
  await writeFile(target, bytes);
  await remove(sourcePath);
  return true;
}
