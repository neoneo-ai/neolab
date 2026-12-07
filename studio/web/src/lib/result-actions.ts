/**
 * result-actions.ts — 结果卡上的两枚小动作（M16）：打开所在目录 / 删掉这张成片。
 *
 * 出图、出片、改图三页的结果板共用这一条，不在三页里写三份。
 * 落点口径：成片固定落产物根（out_root），「打开」开的是这一级目录（参考端 `open_gen_output`：
 * 不传路径 —— 传路径就要认是哪张卡，而三页里名字形状不同）。
 * 删除走素材库那一条真删（`app/neostudio/media.py:304`）：文件出根、索引与画布引用一起摘；
 * 被画布引用挡下时错误码原样回执，不改口说「已删除」。
 */
import { artifactMediaId, openDir, studio } from "../engine";
import { errText } from "../composer";
import { tf } from "./i18n";
import { toast } from "../ui";

/** 「打开」：把产物所在那一级目录开在资源管理器里（桌面/网页同源：`/studio/open_dir`）。 */
export async function openOutputDir(): Promise<void> {
  try {
    toast(tf("已在资源管理器打开：{0}", await openDir("output")));
  } catch (exc) {
    toast(errText(exc));
  }
}

/** 素材坐标 = `根 / 根内相对名`：引擎交回的产物名是绝对路径，归一住在 `engine.ts:artifactMediaId`
 *  （整条塞进去后端一句 `path_forbidden`「文件名不允许是绝对路径」，真机实测踩到）。 */
export async function deleteOutputFile(name: string): Promise<boolean> {
  try {
    await studio.mediaDelete(artifactMediaId(name));
    toast(tf("已删除 {0}", name));
    return true;
  } catch (exc) {
    toast(errText(exc));
    return false;
  }
}