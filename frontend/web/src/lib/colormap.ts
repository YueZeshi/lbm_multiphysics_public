/** 色标 LUT：把服务端给的 hex 停靠色插值成 256 级查表。
 *
 *  Role: 切片渲染的取色算术（纯函数，无 DOM 依赖）。
 *  Callers: viewer/SliceViewport.tsx（putImageData 逐像素取色 + 色标条）。
 *
 *  为什么从 SliceViewport 里搬出来：它是纯算术且历史上零测试，而"色标插值
 *  错了"在画面上表现为"颜色略有偏差"，肉眼几乎不可复现。搬出来才能钉住。
 */
export function hexToRgb(hex: string): [number, number, number] {
  const h = hex.replace("#", "");
  return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
}

/** 256×3 的 RGB 查表。停靠色少于 2 个时回落到内置蓝→红渐变（画面仍然可用）。 */
export function buildLut(stops: string[]): Uint8Array {
  const lut = new Uint8Array(256 * 3);
  if (stops.length < 2) {
    for (let i = 0; i < 256; i++) {
      lut[i * 3] = i;
      lut[i * 3 + 1] = i;
      lut[i * 3 + 2] = 255 - i;
    }
    return lut;
  }
  const rgb = stops.map(hexToRgb);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (rgb.length - 1);
    const k = Math.min(rgb.length - 2, Math.floor(t));
    const f = t - k;
    for (let c = 0; c < 3; c++) {
      lut[i * 3 + c] = Math.round(rgb[k][c] * (1 - f) + rgb[k + 1][c] * f);
    }
  }
  return lut;
}
