import { pick as open, isMobilePlatform, readMobileImageBatches } from './host';
import { api } from './api';
import { app } from './store.svelte';
import { t } from './i18n/index.svelte';

const lastSeg = (p: string, up = 0) => {
  const parts = p.replace(/[\\/]+$/, '').split(/[\\/]/);
  return parts[parts.length - 1 - up] || 'Manga';
};

/** Klasör seç ve (verilen ya da klasörün üst klasör adından türetilen) mangaya içe aktar; ilk bölümü aç. */
export async function importChapterFolder(mangaId?: number, mangaName?: string) {
  if (isMobilePlatform) {
    const selected = await open({ multiple: true, title: t('act.images'), filters: [{ name: t('act.images'), extensions: ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif'] }] });
    if (!selected) return;
    try {
      const paths = Array.isArray(selected) ? selected : [selected];
      const batches = await readMobileImageBatches(paths);
      if (!batches.length) throw new Error('Seçilen dosyalardan görsel okunamadı.');
      const name = mangaName ?? (app.project && !app.project.quick ? app.project.manga : 'Yeni Manga');
      const mid = mangaId ?? await api.createManga(name);
      const chapterName = 'Android içe aktarma';
      const chapterId = await api.mobileCreateChapter(mid, chapterName, batches[0]);
      for (const batch of batches.slice(1)) await api.mobileAddImages(chapterId, batch);
      await app.openChapter(chapterId, chapterName, name);
      app.toast(t('act.imported', { n: paths.length }), 'ok');
    } catch (e) { app.toast(String(e), 'err'); }
    return;
  }
  const dir = await open({ directory: true, title: t('act.pick_chapter') });
  if (!dir) return;
  try {
    let mid = mangaId;
    let mname = mangaName ?? '';
    if (!mid) {
      mname = app.project && !app.project.quick ? app.project.manga : lastSeg(dir as string, 1);
      mid = await api.createManga(mname);
    }
    const ids = await api.importFolder(mid, dir as string);
    const chs = await api.listChapters(mid);
    const ch = chs.find((c) => c.id === ids[0]);
    await app.openChapter(ids[0], ch?.name ?? lastSeg(dir as string), mname || 'Manga');
    app.toast(t('act.imported', { n: ids.length }), 'ok');
  } catch (e) { app.toast(String(e), 'err'); }
}

export async function importPages() {
  if (!app.project) return;
  const f = await open({ multiple: true, filters: [{ name: t('act.images'), extensions: ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif'] }] });
  if (!f) return;
  try {
    if (isMobilePlatform) {
      const batches = await readMobileImageBatches(Array.isArray(f) ? f : [f]);
      for (const batch of batches) await api.mobileAddImages(app.project.chapterId, batch);
    } else {
      await api.addToChapter(app.project.chapterId, Array.isArray(f) ? f : [f]);
    }
    await app.reloadPages();
  } catch (e) { app.toast(String(e), 'err'); }
}

export async function quickFromPicker(kind: 'folder' | 'files') {
  if (isMobilePlatform) {
    const f = await open({ multiple: true, filters: [{ name: t('act.images'), extensions: ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif'] }] });
    if (!f) return;
    try {
      const batches = await readMobileImageBatches(Array.isArray(f) ? f : [f]);
      await app.quickMobile(batches);
    } catch (e) { app.toast(String(e), 'err'); }
    return;
  }
  const f = kind === 'folder'
    ? await open({ directory: true })
    : await open({ multiple: true, filters: [{ name: t('act.images'), extensions: ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif'] }] });
  if (f) await app.quick(Array.isArray(f) ? f : [f as string]);
}

export async function resetPageEdits() {
  if (!app.page || !(await app.ask(t('act.ask_reset')))) return;
  await app.cv?.flush();
  await api.resetEdits(app.page.id);
  app.cv?.reloadAll();
}
