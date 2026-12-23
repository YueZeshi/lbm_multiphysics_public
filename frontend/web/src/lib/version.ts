/** 应用版本 —— 唯一真值是 package.json 的 version。
 *
 *  由 vite.config.ts 的 define 在构建期注入（`__APP_VERSION__`），
 *  界面里不要再硬编码版本串：状态栏曾长期停在 `LBM Console v0.1`，
 *  而 package.json 已经是 0.8.0-beta.1 —— 两处各写一遍必然漂移。
 */
export const APP_VERSION = __APP_VERSION__;
