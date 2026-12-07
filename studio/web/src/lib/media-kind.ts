/**
 * media-kind.ts — 素材类型的判定口径（源 studio/web/js/core/media-href.js 移植）。
 * 后端 media 项、产物链接、面板里的图都落在这几类地址上。判定只这一份：一处认成图片、
 * 另一处认成视频，落进 <img> 就是破图。
 */

const MEDIA_EXT = /\.(png|jpe?g|gif|webp|avif|bmp|svg|mp4|webm|mov|m4v|mkv|avi|mp3|wav|ogg|m4a|aac|flac)(?=&|#|$)/i;
const VIDEO_EXT = /\.(mp4|webm|mov|m4v|mkv|avi)(?=&|#|$)/i;
const AUDIO_EXT = /\.(mp3|wav|ogg|m4a|aac|flac)(?=&|#|$)/i;
const IMAGE_EXT = /\.(png|jpe?g|gif|webp|avif|bmp|svg|tiff?)(?=&|#|$)/i;

export type MediaKind = "image" | "video" | "audio";

/** 这一条素材是哪一类：strict 只认扩展名，认不出给 null。
 *  画布收本地文件那一发要的正是判得出「不收」——把 .zip 当成图片落一张节点，卡上就是一张永远读不出来的占位图。
 *  默认不 strict 是既有调用方的口径（产物链接里认不出扩展名的照样当图片处理）。 */
export function mediaKindOf(href: string, strict = false): MediaKind | null {
  if (VIDEO_EXT.test(href)) return "video";
  if (AUDIO_EXT.test(href)) return "audio";
  if (IMAGE_EXT.test(href)) return "image";
  return strict ? null : "image";
}

/** 这一条地址算不算媒体（灯箱与外链分流用）。 */
export function isMediaHref(href: string): boolean {
  return MEDIA_EXT.test(href);
}

/** 取用方收哪一类：图片编辑的原图与参考位只吃图，视频落进 <img> 就是破图；
 *  出片参考区与抽帧页吃的正是视频；声音克隆页要的是音频。 */
export function acceptsKind(kind: MediaKind | null, accept?: "image" | "video" | "audio" | null): boolean {
  if (!accept) return kind !== null;
  return kind === accept;
}

/** 一批产物里只留媒体：引擎交回的 `artifacts` 是 `[png, sidecar.json]` 这样一对
 *  （`neo-engine-lab/src/neolab/engine/api.py:103` 图链与 `:117` 片链都这么交回），
 *  出片目录里那个 `video.json` 就是它。认不出类型的不是成片：计数、结果板、上画布都不吃它。
 *
 * 必须吃 strict 那一档：`mediaKindOf` 默认口径是「认不出扩展名照样当图片处理」（产物直链要这么活），
 *  拿默认口径过一遍，`.json` 会被认成图片 —— 结果板上就多一张永远打不开的碎卡，计数也跟着多一张。 */
export function mediaArtifacts(names: unknown): string[] {
  return (Array.isArray(names) ? names : []).map(String).filter((name) => mediaKindOf(name, true) !== null);
}
