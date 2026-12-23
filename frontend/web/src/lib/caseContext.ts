import { createContext, useContext, type RefObject } from "react";
import type { CaseSummary } from "./types";

export interface CaseCtx {
  cases: CaseSummary[];
  activeCase: CaseSummary | null;
  setActiveCase: (c: CaseSummary | null) => void;
  /** 进入"新建算例"模式：清空选择并抑制自动补选，直到用户显式选择算例 */
  startNewCase: () => void;
  /** App/caseContext 共享的只读标记：true 表示用户正在新建、勿自动选回 */
  newModeRef: RefObject<boolean>;
  refresh: () => void;
}

export const CaseContext = createContext<CaseCtx>({
  cases: [],
  activeCase: null,
  setActiveCase: () => {},
  startNewCase: () => {},
  newModeRef: { current: false },
  refresh: () => {},
});

export const useCases = () => useContext(CaseContext);
