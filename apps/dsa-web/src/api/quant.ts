import apiClient from './index';
import { toCamelCase } from './utils';

export interface QuantCategoryScore {
  label: string;
  score: number;
  meanZ: number;
}

export interface QuantFeatureValue {
  name: string;
  label: string;
  category: string;
  value: number | null;
  z: number;
}

export interface QuantFold {
  testYear: number;
  days: number;
  pearsonIc: number;
  spearmanIc: number;
  topQuintileExecRetPct: number;
  bottomQuintileExecRetPct: number;
  longTopQuintileNetPct: number;
  longShortNetPct: number;
  trainRows: number;
  testRows: number;
}

export interface QuantItem {
  code: string;
  available: boolean;
  reason?: string | null;
  hint?: string | null;
  bars: number;
  asOf?: string | null;
  dataSource?: string | null;
  modelScorePct?: number | null;
  modelPercentile?: number | null;
  compositeZ?: number | null;
  universePercentile?: number | null;
  signal?: string | null;
  categoryScores: Record<string, QuantCategoryScore>;
  displayFeatures: QuantFeatureValue[];
  topFeatures: QuantFeatureValue[];
}

export interface QuantAlphaVerdict {
  level?: 'usable' | 'weak' | 'no_alpha' | string;
  note?: string;
  avgOosIc?: number;
  positiveIcYears?: number;
  totalYears?: number;
  avgNetLongPctPerDay?: number;
}

export interface QuantCompositeIc {
  year: number;
  ic?: number | null;
  grossSpreadPct?: number | null;
  netLongPct?: number | null;
}

export interface QuantPanelResponse {
  available: boolean;
  reason?: string | null;
  hint?: string | null;
  model?: string | null;
  modelTrainedAt?: string | null;
  labelConvention?: string | null;
  walkForward: QuantFold[];
  avgPearsonIc?: number | null;
  avgSpearmanIc?: number | null;
  avgLongNetPctPerDay?: number | null;
  alphaVerdict?: QuantAlphaVerdict | null;
  compositeIcByYear?: QuantCompositeIc[];
  compositeNote?: string | null;
  universeSize?: number | null;
  snapshotAsOf?: string | null;
  caveats: string[];
  items: QuantItem[];
}

export const quantApi = {
  getFactors: async (params: {
    code?: string;
    codes?: string[];
    days?: number;
  }): Promise<QuantPanelResponse> => {
    const queryParams: Record<string, string | number> = {};
    if (params.code) queryParams.code = params.code;
    if (params.codes?.length) queryParams.codes = params.codes.join(',');
    if (params.days) queryParams.days = params.days;

    const response = await apiClient.get<Record<string, unknown>>('/api/v1/quant/factors', {
      params: queryParams,
    });
    return toCamelCase<QuantPanelResponse>(response.data);
  },
};
