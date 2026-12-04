import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Alert,
  Button,
  Form,
  Input,
  InputNumber,
  Popconfirm,
  Progress,
  Select,
  Spin,
  Switch,
  Table,
  Tag,
  Tooltip,
  message,
} from 'antd';
import {
  ClearOutlined,
  DeleteOutlined,
  PlayCircleOutlined,
  ThunderboltOutlined,
} from '@ant-design/icons';
import { aShareColor, api, fmtNum, fmtPct } from '../services/api';
import { useAlphaWebSocket } from '../services/ws';
import { EChartsBox } from '../components/charts/EChartsBox';

interface RunningJobState {
  jobId: string;
  name: string;
  stage: string;
  pct: number;
  elapsedSec: number;
}

const PRESETS: Array<{ label: string; values: Record<string, any> }> = [
  {
    label: '🏆 V5-P11 (M2) TopTail 2.5× + 软刹车死区 (推荐 · 10年+224%)',
    values: {
      name: 'Champion V5-P11 (M2) 冠军版 (H2040 TopTail 2.5x + 4批错峰 + 软刹车0.15死区)',
      start_date: '',
      end_date: '',
      model_mode: 'v5_hetero',
      holding_mode: 'tranche',
      regime_profile: 'v5_floor30',
      weight_method: 'score_inv_vol',
      n_tranches: 4,
      tranche_step_days: 5,
      target_holdings: 15,
      buffer_rank: 35,
      score_alpha: 0.5,
      inv_vol_beta: 1.0,
      max_vol_pct: 0.75,
      min_mcap_yi: 0,
      equity_budget_scale: 1.0,
      enable_rescue_l3: true,
      enable_soft_dd_brake: true,
      soft_dd_warn_pct: 0.065,
      soft_dd_hard_pct: 0.125,
      soft_dd_floor_mult: 0.15,
      soft_dd_peak_window: 90,
      soft_dd_rec_ma: 10,
      soft_dd_rec_floor: 0.80,
      soft_dd_deadband: 0.15,
      slippage_bps: 10,
      cash_yield_rate: 0,
      etf_parking_mode: 'off',
      enable_regime_timing: true,
      enable_technical_filter: true,
      include_heatmap: false,
    },
  },
  {
    label: '🛡️ V5-P11 (M2) + 纯境内国债黄金泊车 (10年+240%)',
    values: {
      name: 'V5-P11 (M2) 软刹车 + 纯境内国债黄金低换手泊车',
      start_date: '',
      end_date: '',
      model_mode: 'v5_hetero',
      holding_mode: 'tranche',
      regime_profile: 'v5_floor30',
      weight_method: 'score_inv_vol',
      n_tranches: 4,
      tranche_step_days: 5,
      target_holdings: 15,
      buffer_rank: 35,
      score_alpha: 0.5,
      inv_vol_beta: 1.0,
      max_vol_pct: 0.75,
      min_mcap_yi: 0,
      equity_budget_scale: 1.0,
      enable_rescue_l3: true,
      enable_soft_dd_brake: true,
      soft_dd_warn_pct: 0.065,
      soft_dd_hard_pct: 0.125,
      soft_dd_floor_mult: 0.15,
      soft_dd_peak_window: 90,
      soft_dd_rec_ma: 10,
      soft_dd_rec_floor: 0.80,
      soft_dd_deadband: 0.15,
      slippage_bps: 10,
      cash_yield_rate: 0,
      etf_parking_mode: 'domestic_bond_gold',
      enable_regime_timing: true,
      enable_technical_filter: true,
      include_heatmap: false,
    },
  },
  {
    label: '🌐 V5-P11 (M2) + 全球避险ETF泊车 (10年+277% / Calmar 0.89)',
    values: {
      name: 'V5-P11 (M2) 软刹车 + 全球避险ETF低换手泊车',
      start_date: '',
      end_date: '',
      model_mode: 'v5_hetero',
      holding_mode: 'tranche',
      regime_profile: 'v5_floor30',
      weight_method: 'score_inv_vol',
      n_tranches: 4,
      tranche_step_days: 5,
      target_holdings: 15,
      buffer_rank: 35,
      score_alpha: 0.5,
      inv_vol_beta: 1.0,
      max_vol_pct: 0.75,
      min_mcap_yi: 0,
      equity_budget_scale: 1.0,
      enable_rescue_l3: true,
      enable_soft_dd_brake: true,
      soft_dd_warn_pct: 0.065,
      soft_dd_hard_pct: 0.125,
      soft_dd_floor_mult: 0.15,
      soft_dd_peak_window: 90,
      soft_dd_rec_ma: 10,
      soft_dd_rec_floor: 0.80,
      soft_dd_deadband: 0.15,
      slippage_bps: 10,
      cash_yield_rate: 0,
      etf_parking_mode: 'global_safe_haven',
      enable_regime_timing: true,
      enable_technical_filter: true,
      include_heatmap: false,
    },
  },
  {
    label: 'V5-P10+ 铁血历史峰 (零滚动超参 · 全偏移<14.4%)',
    values: {
      name: 'Champion V5-P10+ 铁血历史峰版 (历史最高峰软刹车+逆波β=1.5)',
      start_date: '',
      end_date: '',
      model_mode: 'v5_hetero',
      holding_mode: 'tranche',
      regime_profile: 'v5_floor30',
      weight_method: 'score_inv_vol',
      n_tranches: 4,
      tranche_step_days: 5,
      target_holdings: 15,
      buffer_rank: 35,
      score_alpha: 0.5,
      inv_vol_beta: 1.5,
      max_vol_pct: 0.75,
      min_mcap_yi: 0,
      equity_budget_scale: 1.0,
      enable_rescue_l3: true,
      enable_soft_dd_brake: true,
      soft_dd_warn_pct: 0.065,
      soft_dd_hard_pct: 0.125,
      soft_dd_floor_mult: 0.15,
      soft_dd_peak_window: 0,
      soft_dd_rec_ma: 10,
      soft_dd_rec_floor: 0.70,
      slippage_bps: 10,
      cash_yield_rate: 0,
      etf_parking_mode: 'off',
      enable_regime_timing: true,
      enable_technical_filter: true,
      include_heatmap: false,
    },
  },
  {
    label: 'V5-P10+ 软刹车 + 2%闲置货基 (实盘口径)',
    values: {
      name: 'Champion V5-P10+ 软回撤刹车 + 2%闲置货基收益',
      start_date: '',
      end_date: '',
      model_mode: 'v5_hetero',
      holding_mode: 'tranche',
      regime_profile: 'v5_floor30',
      weight_method: 'score_inv_vol',
      n_tranches: 4,
      tranche_step_days: 5,
      target_holdings: 15,
      buffer_rank: 35,
      score_alpha: 0.5,
      inv_vol_beta: 1.0,
      max_vol_pct: 0.75,
      min_mcap_yi: 0,
      equity_budget_scale: 1.0,
      enable_rescue_l3: true,
      enable_soft_dd_brake: true,
      soft_dd_warn_pct: 0.065,
      soft_dd_hard_pct: 0.125,
      soft_dd_floor_mult: 0.15,
      soft_dd_peak_window: 90,
      soft_dd_rec_ma: 10,
      soft_dd_rec_floor: 0.80,
      soft_dd_deadband: 0.15,
      slippage_bps: 10,
      cash_yield_rate: 0.02,
      etf_parking_mode: 'off',
      enable_regime_timing: true,
      enable_technical_filter: true,
      include_heatmap: false,
    },
  },
  {
    label: '压力: V5-P10+ 20bps双倍滑点 (<15%回撤)',
    values: {
      name: '压力测试-V5-P10+软回撤刹车(20bps双倍滑点)',
      start_date: '',
      end_date: '',
      model_mode: 'v5_hetero',
      holding_mode: 'tranche',
      regime_profile: 'v5_floor30',
      weight_method: 'score_inv_vol',
      n_tranches: 4,
      tranche_step_days: 5,
      target_holdings: 15,
      buffer_rank: 35,
      score_alpha: 0.5,
      inv_vol_beta: 1.0,
      max_vol_pct: 0.75,
      min_mcap_yi: 0,
      equity_budget_scale: 1.0,
      enable_rescue_l3: true,
      enable_soft_dd_brake: true,
      soft_dd_warn_pct: 0.065,
      soft_dd_hard_pct: 0.125,
      soft_dd_floor_mult: 0.15,
      soft_dd_peak_window: 90,
      soft_dd_rec_ma: 10,
      soft_dd_rec_floor: 0.80,
      slippage_bps: 20,
      cash_yield_rate: 0,
      etf_parking_mode: 'off',
      enable_regime_timing: true,
      enable_technical_filter: true,
      include_heatmap: false,
    },
  },
  {
    label: '对照: 原版 V5-P10 (关闭软回撤刹车)',
    values: {
      name: '对照实验-原版V5-P10(无软回撤刹车)',
      start_date: '',
      end_date: '',
      model_mode: 'v5_hetero',
      holding_mode: 'tranche',
      regime_profile: 'v5_floor30',
      weight_method: 'score_inv_vol',
      n_tranches: 4,
      tranche_step_days: 5,
      target_holdings: 15,
      buffer_rank: 35,
      score_alpha: 0.5,
      inv_vol_beta: 1.0,
      max_vol_pct: 0.75,
      min_mcap_yi: 0,
      equity_budget_scale: 1.0,
      enable_rescue_l3: true,
      enable_soft_dd_brake: false,
      slippage_bps: 10,
      cash_yield_rate: 0,
      etf_parking_mode: 'off',
      enable_regime_timing: true,
      enable_technical_filter: true,
      include_heatmap: false,
    },
  },
  {
    label: '对照: 旧版 Champion V3 (20因子动态)',
    values: {
      name: '对照实验-旧版Champion V3(20因子Huber10d动态持有)',
      start_date: '',
      end_date: '',
      model_mode: 'regression',
      ensemble_seeds_count: 6,
      holding_mode: 'dynamic',
      regime_profile: 'v3_legacy',
      weight_method: 'equal_weight',
      min_hold_days: 10,
      buffer_rank: 45,
      deep_exit_rank: 150,
      exit_confirm_days: 3,
      swap_score_gap: 0.7,
      profit_ride_pct: 0.1,
      profit_protect_pct: 0.15,
      stop_cooldown_days: 5,
      target_holdings: 15,
      hard_stop_pct: 0.08,
      atr_stop_mult: 2.5,
      slippage_bps: 10,
      bull_mom_h120_weight: 0.25,
      bull_mom_ret20_weight: 0,
      non_bull_dl250_weight: 0.1,
      non_bull_bp250_weight: 0.1,
      cash_yield_rate: 0,
      etf_parking_mode: 'off',
      enable_regime_timing: true,
      enable_technical_filter: true,
      include_heatmap: false,
    },
  },
];

export const BacktestCenterPage: React.FC = () => {
  const [runs, setRuns] = useState<any[]>([]);
  const [activeRun, setActiveRun] = useState<any>(null);
  const [cacheStatus, setCacheStatus] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [job, setJob] = useState<RunningJobState | null>(null);
  const [form] = Form.useForm();
  const holdingMode = Form.useWatch('holding_mode', form) || 'tranche';
  const modelMode = Form.useWatch('model_mode', form) || 'v5_hetero';
  const enableSoftDdBrake = Form.useWatch('enable_soft_dd_brake', form) ?? true;
  const etfParkingMode = Form.useWatch('etf_parking_mode', form) || 'off';
  const jobRef = useRef<RunningJobState | null>(null);
  const doneJobIdsRef = useRef<Set<string>>(new Set());
  jobRef.current = job;

  const refreshCache = async () => {
    try {
      const cs = await api.getBacktestCacheStatus();
      setCacheStatus(cs);
    } catch {
      // ignore
    }
  };

  const selectSeqRef = useRef(0);

  const selectRun = async (id: string) => {
    if (!id) return;
    const seq = ++selectSeqRef.current;
    try {
      const detail = await api.getBacktestRun(id);
      if (seq === selectSeqRef.current && detail) setActiveRun(detail);
    } catch (e: any) {
      if (seq === selectSeqRef.current) {
        message.error(e?.response?.data?.detail || '加载回测详情失败');
      }
    }
  };

  const loadRuns = async (pickId?: string) => {
    try {
      const list = await api.listBacktestRuns();
      setRuns(list);
      const doneList = list.filter((r: any) => r.status === 'DONE');
      const id = pickId || doneList[0]?.id || list[0]?.id;
      if (id) {
        const detail = await api.getBacktestRun(id);
        if (detail.status === 'DONE' || !activeRun) {
          setActiveRun(detail);
        }
      } else {
        setActiveRun(null);
      }
    } catch {
      // ignore initial empty
    } finally {
      setLoading(false);
    }
  };

  const finishJob = async (runId: string, elapsed?: number, cacheInfo?: any) => {
    setJob(null);
    if (!runId || doneJobIdsRef.current.has(runId)) return;
    doneJobIdsRef.current.add(runId);
    await Promise.all([loadRuns(runId), refreshCache()]);
    const hitMsg = cacheInfo?.disk_cache_hit
      ? '（命中磁盘二级缓存 · 重启秒级完成）'
      : cacheInfo?.ml_cache_hit
        ? '（命中内存二级缓存 · 秒级完成）'
        : cacheInfo?.factor_cache_hit
          ? '（命中全市场因子缓存）'
          : '';
    const secMsg = elapsed ? `，耗时 ${elapsed}s` : '';
    message.success(`全市场 Walk-Forward 精确回测完成${secMsg}${hitMsg}`);
  };

  const failJob = (runId: string, errText?: string) => {
    setJob(null);
    if (runId && doneJobIdsRef.current.has(runId)) return;
    if (runId) doneJobIdsRef.current.add(runId);
    message.error(`回测执行失败: ${errText || '未知错误'}`);
    loadRuns();
  };

  // Real-time WebSocket progress updates
  useAlphaWebSocket((evt) => {
    if (evt.channel !== 'task_progress' || evt.payload?.mode !== 'backtest') return;
    const p = evt.payload;
    const rid = p.run_id || p.task_id;
    if (p.stage === 'done') {
      void finishJob(rid, p.elapsed_sec, p.cache_info);
    } else if (p.stage === 'error') {
      failJob(rid, p.error);
    } else if (!rid || !doneJobIdsRef.current.has(rid)) {
      setJob({
        jobId: rid,
        name: p.name || jobRef.current?.name || '全市场回测',
        stage: p.stage || '运行中...',
        pct: Math.round((p.pct || 0) * 100),
        elapsedSec: Number(p.elapsed_sec || 0),
      });
    }
  });

  // Initial load + recover any in-progress background backtest job
  useEffect(() => {
    loadRuns();
    refreshCache();
    api
      .listBacktestJobs()
      .then((jobs: any[]) => {
        const active = (jobs || []).find((j) => j.status === 'RUNNING');
        if (active && !doneJobIdsRef.current.has(active.job_id)) {
          setJob({
            jobId: active.job_id,
            name: active.name || '全市场回测',
            stage: active.stage || '后台计算中...',
            pct: Math.round((active.pct || 0) * 100),
            elapsedSec: Number(active.elapsed_sec || 0),
          });
        }
      })
      .catch(() => {});
  }, []);

  // Reliable 2.5s polling fallback while a job is active (guarantees zero missed completions & zero stale overwrites)
  useEffect(() => {
    if (!job?.jobId) return;
    const jid = job.jobId;
    const jName = job.name;
    let cancelled = false;
    const timer = window.setInterval(async () => {
      if (cancelled) return;
      try {
        const st = await api.getBacktestJob(jid);
        if (cancelled) return;
        const rid = st.run_id || jid;
        if (st.status === 'DONE') {
          window.clearInterval(timer);
          void finishJob(rid, st.elapsed_sec, st.cache_info);
        } else if (st.status === 'FAILED') {
          window.clearInterval(timer);
          failJob(rid, st.error);
        } else if (!doneJobIdsRef.current.has(rid) && !doneJobIdsRef.current.has(jid)) {
          setJob({
            jobId: st.job_id,
            name: st.name || jName,
            stage: st.stage || '后台计算中...',
            pct: Math.round((st.pct || 0) * 100),
            elapsedSec: Number(st.elapsed_sec || 0),
          });
        }
      } catch (err: any) {
        if (cancelled) return;
        if (err?.response?.status === 404) {
          window.clearInterval(timer);
          setJob(null);
        }
      }
    }, 2500);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [job?.jobId]);

  const handleRun = async () => {
    try {
      const vals = await form.validateFields();
      const payload = {
        ...vals,
        start_date: vals.start_date || null,
        end_date: vals.end_date || null,
        use_cache: true,
      };
      const res = await api.runBacktestAsync(payload);
      setJob({
        jobId: res.job_id,
        name: vals.name || '全市场回测',
        stage: res.stage || '正在启动全市场回测任务...',
        pct: Math.round((res.pct || 0.02) * 100),
        elapsedSec: 0,
      });
      message.info('已启动后台异步回测任务（零超时，进度实时推送）');
    } catch (e: any) {
      message.error(e?.response?.data?.detail || '启动回测失败');
    }
  };

  const handleClearCache = async () => {
    try {
      await api.clearBacktestCache();
      await refreshCache();
      message.success('已清空研究缓存，下次运行将重新计算全市场因子与模型');
    } catch {
      message.error('清空缓存失败');
    }
  };

  const handleDeleteRun = async (id: string) => {
    try {
      await api.deleteBacktestRun(id);
      message.success('已删除该回测记录');
      await loadRuns(activeRun?.id === id ? undefined : activeRun?.id);
    } catch {
      message.error('删除记录失败');
    }
  };

  const equityOption = useMemo(() => {
    const eq = activeRun?.equity_curve || [];
    const compEq = activeRun?.metrics?.comparison?.equity_curve || [];
    const compLabel =
      activeRun?.metrics?.comparison?.method === 'equal_weight' ? '对照: 等权组合' : '对照: 风险平价';
    return {
      tooltip: { trigger: 'axis' as const },
      legend: {
        top: 0,
        textStyle: { color: '#CBD5E1', fontSize: 11 },
        data: ['当前策略净值', compLabel, '中证1000', '沪深300'],
      },
      grid: { left: 48, right: 20, top: 34, bottom: 26 },
      xAxis: { type: 'category' as const, data: eq.map((x: any) => x.date), axisLine: { lineStyle: { color: '#334155' } } },
      yAxis: { type: 'value' as const, scale: true, splitLine: { lineStyle: { color: '#1E293B' } } },
      series: [
        {
          name: '当前策略净值',
          type: 'line' as const,
          showSymbol: false,
          lineStyle: { color: '#F43F5E', width: 2.5 },
          data: eq.map((x: any) => x.nav),
        },
        ...(compEq.length
          ? [
              {
                name: compLabel,
                type: 'line' as const,
                showSymbol: false,
                lineStyle: { color: '#F59E0B', width: 1.8, type: 'dashed' as const },
                data: compEq.map((x: any) => x.nav),
              },
            ]
          : []),
        {
          name: '中证1000',
          type: 'line' as const,
          showSymbol: false,
          lineStyle: { color: '#38BDF8', width: 1.8 },
          data: eq.map((x: any) => x.csi1000_nav),
        },
        {
          name: '沪深300',
          type: 'line' as const,
          showSymbol: false,
          lineStyle: { color: '#94A3B8', width: 1.4, type: 'dotted' as const },
          data: eq.map((x: any) => x.csi300_nav),
        },
      ],
    };
  }, [activeRun]);

  const drawdownOption = useMemo(() => {
    const dd = activeRun?.drawdown_curve || [];
    const eq = activeRun?.equity_curve || [];
    return {
      tooltip: { trigger: 'axis' as const },
      legend: { top: 0, textStyle: { color: '#CBD5E1', fontSize: 11 }, data: ['策略动态回撤(%)', '相对中证1000超额(%)'] },
      grid: { left: 48, right: 48, top: 30, bottom: 24 },
      xAxis: { type: 'category' as const, data: dd.map((x: any) => x.date), axisLine: { lineStyle: { color: '#334155' } } },
      yAxis: [
        { type: 'value' as const, splitLine: { lineStyle: { color: '#1E293B' } }, axisLabel: { formatter: '{value}%' } },
        { type: 'value' as const, splitLine: { show: false }, axisLabel: { formatter: '{value}%' } },
      ],
      series: [
        {
          name: '策略动态回撤(%)',
          type: 'line' as const,
          showSymbol: false,
          lineStyle: { color: '#10B981', width: 1.5 },
          areaStyle: { color: 'rgba(16,185,129,0.22)' },
          data: dd.map((x: any) => Number((x.drawdown * 100).toFixed(2))),
        },
        {
          name: '相对中证1000超额(%)',
          type: 'line' as const,
          yAxisIndex: 1,
          showSymbol: false,
          lineStyle: { color: '#38BDF8', width: 1.8 },
          data: eq.map((x: any) => Number(((x.excess_1000 || 0) * 100).toFixed(2))),
        },
      ],
    };
  }, [activeRun]);

  const heatmapOption = useMemo(() => {
    const hm = activeRun?.wf_heatmap;
    if (!hm?.cells?.length) return null;
    const xs = hm.x_values.map((v: any) => `${hm.x_param}=${v}`);
    const ys = hm.y_values.map((v: any) => `${hm.y_param}=${v}`);
    const vals = hm.cells.map((c: any) => Number(c.value ?? 0));
    const minVal = vals.length ? Math.min(...vals) : 0;
    const maxVal = vals.length ? Math.max(...vals) : 1;
    const safeMax = maxVal === minVal ? minVal + 0.01 : maxVal;
    return {
      tooltip: {
        formatter: (p: any) => {
          const cell = hm.cells.find((c: any) => c.x_index === p.value[0] && c.y_index === p.value[1]);
          return `${xs[p.value[0]]} / ${ys[p.value[1]]}<br/>夏普: <b>${cell?.sharpe_ratio}</b><br/>年化: ${fmtPct(cell?.annualized_return)}<br/>最大回撤: ${fmtPct(cell?.max_drawdown)}`;
        },
      },
      grid: { left: 120, right: 30, top: 20, bottom: 45 },
      xAxis: { type: 'category' as const, data: xs },
      yAxis: { type: 'category' as const, data: ys },
      visualMap: {
        min: minVal,
        max: safeMax,
        orient: 'horizontal' as const,
        left: 'center',
        bottom: 0,
        inRange: { color: ['#0F766E', '#1E293B', '#E11D48'] },
        textStyle: { color: '#94A3B8', fontSize: 10 },
      },
      series: [
        {
          type: 'heatmap' as const,
          data: hm.cells.map((c: any) => [c.x_index, c.y_index, c.value]),
          label: { show: true, color: '#F8FAFC', fontSize: 12 },
        },
      ],
    };
  }, [activeRun]);

  const fiOption = useMemo(() => {
    const fi = activeRun?.metrics?.feature_importance || {};
    const entries = Object.entries(fi)
      .map(([k, v]: [string, any]) => ({
        key: k,
        label: v?.label || k,
        shap: Number(((v?.shap || 0) * 100).toFixed(2)),
        gain: Number(((v?.gain || 0) * 100).toFixed(2)),
      }))
      .sort((a, b) => a.shap - b.shap)
      .slice(-10);
    return {
      tooltip: {
        trigger: 'axis' as const,
        formatter: (params: any) => {
          if (!Array.isArray(params) || !params.length) return '';
          const idx = params[0].dataIndex;
          const row = entries[idx];
          const header = row ? `<b>${row.label}</b> <span style="color:#94A3B8">(${row.key})</span>` : params[0].name;
          const lines = params.map((p: any) => `${p.marker}${p.seriesName}: <b>${p.value}%</b>`);
          return [header, ...lines].join('<br/>');
        },
      },
      legend: { top: 0, textStyle: { color: '#CBD5E1', fontSize: 11 }, data: ['SHAP贡献(%)', 'Gain(%)'] },
      grid: { left: 12, right: 20, top: 28, bottom: 20, containLabel: true },
      xAxis: { type: 'value' as const, splitLine: { lineStyle: { color: '#1E293B' } } },
      yAxis: { type: 'category' as const, data: entries.map((e) => e.label), axisLabel: { fontSize: 11 } },
      series: [
        { name: 'SHAP贡献(%)', type: 'bar' as const, itemStyle: { color: '#F43F5E' }, data: entries.map((e) => e.shap) },
        { name: 'Gain(%)', type: 'bar' as const, itemStyle: { color: '#38BDF8' }, data: entries.map((e) => e.gain) },
      ],
    };
  }, [activeRun]);

  const m = activeRun?.metrics || {};
  const doneRuns = runs.filter((r) => r.status === 'DONE');

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-100 m-0">回测与样本外优化中心</h1>
          <div className="text-xs text-slate-400 mt-0.5">
            后台异步零超时 · 两级全市场研究缓存（首次滚动训练后，调参/消融实验秒级出结果）· A股 T+1 / 涨跌停 / 百股 / 真实费用滑点
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {cacheStatus && (
            <div className="flex items-center gap-1.5 text-xs bg-[#0F1624] border border-slate-800 px-2.5 py-1 rounded">
              <ThunderboltOutlined className={cacheStatus.cached_ml_modes?.length ? 'text-amber-400' : 'text-slate-500'} />
              <span className="text-slate-300">
                全库 <b className="num text-sky-400">{cacheStatus.stocks_count}</b> 股
              </span>
              {cacheStatus.ram_cached ? (
                <Tag color="cyan" className="m-0">内存已缓存</Tag>
              ) : cacheStatus.disk_factor_cached ? (
                <Tag color="green" className="m-0">磁盘缓存就绪</Tag>
              ) : (
                <Tag color="default" className="m-0">未预热</Tag>
              )}
              {cacheStatus.cached_ml_modes?.map((mode: string) => (
                <Tag key={mode} color="gold" className="m-0">
                  {mode} 秒级就绪
                </Tag>
              ))}
              {cacheStatus.fold_cache_entries > 0 && (
                <Tag color="purple" className="m-0">
                  {cacheStatus.fold_cache_entries} Fold 增量复用
                </Tag>
              )}
              {(cacheStatus.factor_panel_cached || cacheStatus.cached_ml_modes?.length > 0 || cacheStatus.fold_cache_entries > 0) && (
                <Tooltip title="清空内存与本地磁盘研究缓存（DuckDB 更新行情后会自动失效并按 Fold 增量复用）">
                  <Button type="text" size="small" icon={<ClearOutlined />} onClick={handleClearCache} />
                </Tooltip>
              )}
            </div>
          )}
          {doneRuns.length > 0 && (
            <Select
              style={{ width: 290 }}
              value={activeRun?.id}
              onChange={(id) => selectRun(id)}
              options={doneRuns.map((r) => ({
                value: r.id,
                label: `${r.name} (${r.model_mode}/${r.weight_method}) · 夏普 ${r.sharpe_ratio ?? '-'}`,
              }))}
            />
          )}
        </div>
      </div>

      {/* Live Async Backtest Progress Banner */}
      {job && (
        <div className="quant-card p-3 border border-sky-500/40 bg-sky-950/20">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs mb-1.5">
            <span className="text-sky-300 font-medium">
              正在后台执行「{job.name}」：{job.stage}
            </span>
            <span className="num text-slate-300">
              {job.pct}% · 已耗时 {job.elapsedSec.toFixed(1)}s
            </span>
          </div>
          <Progress percent={job.pct} size="small" status="active" showInfo={false} strokeColor="#38BDF8" />
        </div>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Parameter Form */}
        <div className="quant-card p-4 xl:col-span-3 space-y-3">
          <div className="text-sm font-semibold text-slate-200">策略与风控参数配置</div>

          {/* 1-Click Experiment Presets */}
          <div>
            <div className="text-[11px] text-slate-400 mb-1.5">一键实验预设（点击自动填参）：</div>
            <div className="flex flex-wrap gap-1.5">
              {PRESETS.map((p) => (
                <Tag
                  key={p.label}
                  color="geekblue"
                  className="cursor-pointer m-0 hover:opacity-80 !whitespace-normal !max-w-full leading-snug py-0.5"
                  onClick={() => form.setFieldsValue(p.values)}
                >
                  {p.label}
                </Tag>
              ))}
            </div>
          </div>

          <Form
            form={form}
            layout="vertical"
            size="small"
            initialValues={{
              name: 'Champion V5-P11 (M2) 冠军版 (H2040 TopTail 2.5x + 4批错峰 + 软刹车0.15死区)',
              start_date: '',
              end_date: '',
              model_mode: 'v5_hetero',
              ensemble_seeds_count: 6,
              weight_method: 'score_inv_vol',
              holding_mode: 'tranche',
              regime_profile: 'v5_floor30',
              n_tranches: 4,
              tranche_step_days: 5,
              score_alpha: 0.5,
              inv_vol_beta: 1.0,
              max_vol_pct: 0.75,
              min_mcap_yi: 0,
              equity_budget_scale: 1.0,
              enable_rescue_l3: true,
              enable_soft_dd_brake: true,
              soft_dd_warn_pct: 0.065,
              soft_dd_hard_pct: 0.125,
              soft_dd_floor_mult: 0.15,
              soft_dd_peak_window: 90,
              soft_dd_rec_ma: 10,
              soft_dd_rec_floor: 0.80,
              soft_dd_deadband: 0.15,
              rebalance_days: 10,
              min_hold_days: 10,
              deep_exit_rank: 150,
              exit_confirm_days: 3,
              swap_score_gap: 0.7,
              profit_ride_pct: 0.1,
              profit_protect_pct: 0.15,
              stop_cooldown_days: 5,
              target_holdings: 15,
              buffer_rank: 35,
              hard_stop_pct: 0.08,
              atr_stop_mult: 2.5,
              slippage_bps: 10,
              bull_mom_h120_weight: 0.25,
              bull_mom_ret20_weight: 0,
              non_bull_dl250_weight: 0.1,
              non_bull_bp250_weight: 0.1,
              cash_yield_rate: 0,
              etf_parking_mode: 'off',
              enable_regime_timing: true,
              enable_technical_filter: true,
              include_ew_compare: false,
              include_heatmap: false,
            }}
          >
            <Form.Item name="name" label="实验名称（便于多轮对比）" rules={[{ required: true, message: '请输入实验名称' }]}>
              <Input placeholder="例如：Champion V5-P10 进取满攻" />
            </Form.Item>
            <div className="mb-2">
              <div className="text-[11px] text-slate-400 mb-1">快捷回测区间：</div>
              <div className="flex flex-wrap gap-1">
                {[
                  { label: '完整牛熊(全库)', s: '', e: '' },
                  { label: '24年1月盲考至今', s: '2024-01-01', e: '' },
                  { label: '25年1月至今', s: '2025-01-01', e: '' },
                  { label: '21~24年熊市大考', s: '2021-03-18', e: '2024-08-15' },
                ].map((rg) => (
                  <Tag
                    key={rg.label}
                    color="cyan"
                    className="cursor-pointer m-0 hover:opacity-80"
                    onClick={() => form.setFieldsValue({ start_date: rg.s, end_date: rg.e })}
                  >
                    {rg.label}
                  </Tag>
                ))}
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2">
              <Form.Item name="start_date" label="回测开始日期">
                <Input type="date" />
              </Form.Item>
              <Form.Item name="end_date" label="结束日期(空=最新)">
                <Input type="date" />
              </Form.Item>
            </div>
            <Form.Item name="holding_mode" label="持有与调仓架构">
              <Select
                options={[
                  { value: 'tranche', label: 'V5 4批错峰净额轮动 (零日历抽奖 · 推荐)' },
                  { value: 'dynamic', label: 'V3 动态持有 (事件驱动对照)' },
                  { value: 'fixed', label: '固定周期调仓 (对照模式)' },
                ]}
              />
            </Form.Item>
            <div className="grid grid-cols-3 gap-2">
              <Form.Item name="model_mode" label="选股引擎" className={modelMode === 'v5_hetero' ? 'col-span-3' : 'col-span-2'}>
                <Select
                  options={[
                    { value: 'v5_hetero', label: 'V5-P11 (M2) 42因子周期对齐 (H2040 TopTail 2.5× + Ridge · 推荐)' },
                    { value: 'regression', label: 'V3 Huber 回归 (20因子10日对照)' },
                    { value: 'lambdarank', label: 'LambdaRank 排序 (对照)' },
                  ]}
                />
              </Form.Item>
              {modelMode !== 'v5_hetero' && (
                <Form.Item name="ensemble_seeds_count" label="集成种子">
                  <Select
                    options={[
                      { value: 6, label: '6-Seed' },
                      { value: 3, label: '3-Seed' },
                      { value: 12, label: '12-Seed' },
                      { value: 1, label: '1-Seed' },
                    ]}
                  />
                </Form.Item>
              )}
            </div>
            <div className="grid grid-cols-2 gap-2">
              <Form.Item name="weight_method" label="组合权重算法">
                <Select
                  options={[
                    { value: 'score_inv_vol', label: 'Score×逆波动率 (V5推荐)' },
                    { value: 'equal_weight', label: '等权组合 (EW)' },
                    { value: 'risk_parity', label: '纯逆波/风险平价' },
                  ]}
                />
              </Form.Item>
              <Form.Item name="regime_profile" label="大盘择时方案">
                <Select
                  options={[
                    { value: 'v5_floor30', label: 'V5 G5熊市30%+L3救生艇' },
                    { value: 'v3_legacy', label: 'V3 传统择时(对照)' },
                  ]}
                />
              </Form.Item>
            </div>
            {holdingMode === 'tranche' ? (
              <>
                <div className="grid grid-cols-3 gap-2">
                  <Form.Item name="n_tranches" label="错峰批数">
                    <InputNumber min={1} max={10} className="w-full" />
                  </Form.Item>
                  <Form.Item name="tranche_step_days" label="步长(日)">
                    <InputNumber min={1} max={20} className="w-full" />
                  </Form.Item>
                  <Form.Item name="target_holdings" label="单批股数">
                    <InputNumber min={5} max={25} className="w-full" />
                  </Form.Item>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <Form.Item name="buffer_rank" label="批内缓冲带排名">
                    <InputNumber min={10} max={80} className="w-full" />
                  </Form.Item>
                  <Form.Item
                    name="max_vol_pct"
                    label={<Tooltip title="剔除全市场20日波动率最高的尾部赌场股（默认 0.75 即剔除最高 25% 高波标的）">高波赌场过滤上限</Tooltip>}
                  >
                    <InputNumber min={0.3} max={1.0} step={0.05} className="w-full" />
                  </Form.Item>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <Form.Item
                    name="score_alpha"
                    label={<Tooltip title="Score 确信度倾斜系数 exp(alpha * z)，默认 0.5">Score倾斜(α)</Tooltip>}
                  >
                    <InputNumber min={0} max={2.0} step={0.1} className="w-full" />
                  </Form.Item>
                  <Form.Item
                    name="inv_vol_beta"
                    label={<Tooltip title="逆波动率惩罚指数 1 / vol^beta，默认 1.0">逆波指数(β)</Tooltip>}
                  >
                    <InputNumber min={0} max={2.0} step={0.25} className="w-full" />
                  </Form.Item>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <Form.Item
                    name="equity_budget_scale"
                    label={<Tooltip title="1.0=进取满攻；0.85=稳健均衡（15%永久短债/货基缓冲，回撤<20%）">权益预算比例</Tooltip>}
                  >
                    <InputNumber min={0.2} max={1.0} step={0.05} className="w-full" />
                  </Form.Item>
                  <Form.Item
                    name="min_mcap_yi"
                    label={<Tooltip title="硬性总市值下限（亿元）；0=默认全市场流动性过滤，可设 30 或 50 禁用小微盘">最低总市值(亿)</Tooltip>}
                  >
                    <InputNumber min={0} max={500} step={10} className="w-full" />
                  </Form.Item>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <Form.Item name="slippage_bps" label="滑点 (bps)">
                    <InputNumber min={0} max={50} className="w-full" />
                  </Form.Item>
                  <Form.Item
                    name="cash_yield_rate"
                    label={
                      <Tooltip title="开启避险 ETF 泊车后将自动停用固定货基底薪，避免同一笔闲置现金重复计息">
                        闲置现金底薪
                      </Tooltip>
                    }
                  >
                    <Select
                      disabled={etfParkingMode !== 'off'}
                      options={[
                        { value: 0, label: '0% (纯股票)' },
                        { value: 0.015, label: '1.5% 货基' },
                        { value: 0.02, label: '2.0% 货基/逆回购' },
                      ]}
                    />
                  </Form.Item>
                </div>
                {enableSoftDdBrake && (
                  <div className="grid grid-cols-3 gap-2">
                    <Form.Item
                      name="soft_dd_warn_pct"
                      label={<Tooltip title="组合相对控制峰回撤超此阈值起启动线性降档（默认 0.065 = 6.5%）">刹车起点</Tooltip>}
                    >
                      <InputNumber min={0.03} max={0.15} step={0.005} className="w-full" />
                    </Form.Item>
                    <Form.Item
                      name="soft_dd_hard_pct"
                      label={<Tooltip title="回撤达到此阈值降至 15% 防御底仓（默认 0.125 = 12.5%）">刹车满档</Tooltip>}
                    >
                      <InputNumber min={0.06} max={0.25} step={0.005} className="w-full" />
                    </Form.Item>
                    <Form.Item
                      name="soft_dd_peak_window"
                      label={<Tooltip title="控制峰回看交易日数：90=近4.5月滚动峰(收益更高)，0=历史最高峰(纪律最铁血)">峰窗(日)</Tooltip>}
                    >
                      <InputNumber min={0} max={500} step={30} className="w-full" />
                    </Form.Item>
                  </div>
                )}
              </>
            ) : holdingMode === 'dynamic' ? (
              <>
                <div className="grid grid-cols-2 gap-2">
                  <Form.Item name="min_hold_days" label="最小持有期(日)">
                    <InputNumber min={1} max={30} className="w-full" />
                  </Form.Item>
                  <Form.Item name="target_holdings" label="目标持股数">
                    <InputNumber min={5} max={25} className="w-full" />
                  </Form.Item>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <Form.Item name="buffer_rank" label="常规缓冲带排名">
                    <InputNumber min={10} max={80} className="w-full" />
                  </Form.Item>
                  <Form.Item name="deep_exit_rank" label="深度淘汰排名">
                    <InputNumber min={40} max={500} step={10} className="w-full" />
                  </Form.Item>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <Form.Item name="exit_confirm_days" label="走弱确认(日)">
                    <InputNumber min={1} max={10} className="w-full" />
                  </Form.Item>
                  <Form.Item name="stop_cooldown_days" label="止损冷静期(日)">
                    <InputNumber min={0} max={15} className="w-full" />
                  </Form.Item>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <Form.Item name="swap_score_gap" label="换仓分差(σ)">
                    <InputNumber min={0} max={2} step={0.1} className="w-full" />
                  </Form.Item>
                  <Form.Item name="profit_ride_pct" label="浮盈奔跑阈值">
                    <InputNumber min={0.03} max={0.5} step={0.02} className="w-full" />
                  </Form.Item>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <Form.Item name="profit_protect_pct" label="保本止盈阈值">
                    <InputNumber min={0.05} max={0.5} step={0.02} className="w-full" />
                  </Form.Item>
                  <Form.Item name="slippage_bps" label="滑点 (bps)">
                    <InputNumber min={0} max={50} className="w-full" />
                  </Form.Item>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <Form.Item name="hard_stop_pct" label="硬止损比例">
                    <InputNumber min={0.03} max={0.2} step={0.01} className="w-full" />
                  </Form.Item>
                  <Form.Item name="atr_stop_mult" label="ATR止损倍数">
                    <InputNumber min={1.0} max={5.0} step={0.5} className="w-full" />
                  </Form.Item>
                </div>
                <Form.Item name="cash_yield_rate" label="闲置现金货币底薪">
                  <Select
                    options={[
                      { value: 0, label: '0% · 纯股票 Alpha 口径 (默认)' },
                      { value: 0.015, label: '1.5% · 货币 ETF 保守底薪' },
                      { value: 0.02, label: '2.0% · 国债逆回购参考底薪' },
                    ]}
                  />
                </Form.Item>
              </>
            ) : (
              <>
                <div className="grid grid-cols-2 gap-2">
                  <Form.Item name="rebalance_days" label="固定调仓周期(日)">
                    <InputNumber min={1} max={20} className="w-full" />
                  </Form.Item>
                  <Form.Item name="target_holdings" label="目标持股数">
                    <InputNumber min={5} max={25} className="w-full" />
                  </Form.Item>
                </div>
                <div className="grid grid-cols-2 gap-2">
                  <Form.Item name="buffer_rank" label="换手缓冲带排名">
                    <InputNumber min={10} max={80} className="w-full" />
                  </Form.Item>
                  <Form.Item name="slippage_bps" label="滑点 (bps)">
                    <InputNumber min={0} max={50} className="w-full" />
                  </Form.Item>
                </div>
                <Form.Item name="cash_yield_rate" label="闲置现金货币底薪">
                  <Select
                    options={[
                      { value: 0, label: '0% · 纯股票 Alpha 口径 (默认)' },
                      { value: 0.015, label: '1.5% · 货币 ETF 保守底薪' },
                      { value: 0.02, label: '2.0% · 国债逆回购参考底薪' },
                    ]}
                  />
                </Form.Item>
              </>
            )}
            <Form.Item
              name="etf_parking_mode"
              label={
                <Tooltip title="当大盘择时或软回撤刹车触发、闲置现金 ≥ 20% 时，自动将多余现金低换手泊入隔离 ETF 库中的 T+0 避险资产（留 5% 现金垫、≥10% 死区、20日轮动、严格 T-1 因果）">
                  闲置现金避险 ETF 泊车
                </Tooltip>
              }
            >
              <Select
                options={[
                  { value: 'off', label: '关闭 · 纯股票 Alpha 口径 (默认)' },
                  { value: 'money_only', label: '仅货币 ETF 泊车 (511880 银华日利)' },
                  { value: 'domestic_bond_gold', label: '纯境内避险泊车 (国债5/10/30年 + 黄金ETF)' },
                  { value: 'global_safe_haven', label: '全球避险动量泊车 (国债 + 黄金 + 纳指/标普)' },
                ]}
              />
            </Form.Item>
            <div className="grid grid-cols-2 gap-y-1 gap-x-2 mb-3">
              <Form.Item name="enable_regime_timing" label="大盘择时" valuePropName="checked" className="mb-0">
                <Switch size="small" />
              </Form.Item>
              <Form.Item
                name="enable_rescue_l3"
                label={<Tooltip title="二八分化救生艇：当沪深300跑赢中证1000>8%且站上MA20时，自动切入前25%大盘价值质量核心标的">L3大盘救生艇</Tooltip>}
                valuePropName="checked"
                className="mb-0"
              >
                <Switch size="small" />
              </Form.Item>
              <Form.Item
                name="enable_soft_dd_brake"
                label={<Tooltip title="Champion V5-P11 (M2) 连续净值软刹车：相对控制峰回撤 6.5%→12.5% 线性降仓至 15%，叠加 0.15 迟滞死区消除微抖换手，站上自身 MA10 快速恢复 80%">净值软刹车</Tooltip>}
                valuePropName="checked"
                className="mb-0"
              >
                <Switch size="small" />
              </Form.Item>
              <Form.Item
                name="enable_technical_filter"
                label={<Tooltip title="剔除近3日涨幅>20%过热与MACD顶背离，不误杀低位短期回调反转股">防追高过滤</Tooltip>}
                valuePropName="checked"
                className="mb-0"
              >
                <Switch size="small" />
              </Form.Item>
              <Form.Item
                name="include_ew_compare"
                label={<Tooltip title="附带运行等权 / 风险平价对照回测曲线，直观对比当前加权方式（风险平价需逐日算协方差矩阵，平时调参建议关闭）">权重对照</Tooltip>}
                valuePropName="checked"
                className="mb-0"
              >
                <Switch size="small" />
              </Form.Item>
              <Form.Item
                name="include_heatmap"
                label={<Tooltip title="额外串联扫描 3×3 共 9 组参数敏感性热力图（耗时约 9 倍，定稿检验时再开启）">3×3热力图</Tooltip>}
                valuePropName="checked"
                className="mb-0"
              >
                <Switch size="small" />
              </Form.Item>
            </div>
            <Button type="primary" block icon={<PlayCircleOutlined />} loading={!!job} onClick={handleRun}>
              {job ? `后台计算中 (${job.pct}%)` : '运行全市场 Walk-Forward 回测'}
            </Button>
          </Form>

          <Alert
            type="info"
            showIcon
            className="text-[11px]"
            message="加速提示：首轮全库计算后自动缓存因子与样本外打分；后续调整仓位/滑点/止损/择时/共振开关时，关闭 3×3 热力图仅需约 3~6 秒即可出报告。"
          />
        </div>

        {/* Report & Charts */}
        <div className="xl:col-span-9 space-y-4">
          {loading ? (
            <div className="quant-card h-80 flex items-center justify-center"><Spin /></div>
          ) : !activeRun ? (
            <div className="quant-card p-10 text-center text-slate-400">
              尚未运行回测，请点击左侧「运行全市场 Walk-Forward 回测」基于 DuckDB 真实数据生成报告。
            </div>
          ) : (
            <>
              <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
                {[
                  { label: '年化收益', val: fmtPct(m.annualized_return), cls: aShareColor(m.annualized_return) },
                  { label: '相对中证1000超额', val: fmtPct(m.excess_return_csi1000), cls: aShareColor(m.excess_return_csi1000) },
                  { label: '夏普 / 卡玛比率', val: `${fmtNum(m.sharpe_ratio)} / ${fmtNum(m.calmar_ratio)}`, cls: 'text-sky-400' },
                  { label: '最大回撤 (修复)', val: `${fmtPct(m.max_drawdown)} (${m.mdd_recovery_days ?? '-'}日)`, cls: 'text-emerald-400' },
                  { label: '胜率 / 盈亏比 / 换手', val: `${((m.win_rate || 0) * 100).toFixed(0)}% / ${fmtNum(m.profit_loss_ratio, 1)} / ${fmtNum(m.annualized_turnover, 1)}x`, cls: 'text-amber-400' },
                ].map((k) => (
                  <div key={k.label} className="quant-card p-3">
                    <div className="text-[11px] text-slate-400">{k.label}</div>
                    <div className={`num text-base font-bold mt-1 ${k.cls}`}>{k.val}</div>
                  </div>
                ))}
              </div>

              {m.etf_parking_mode && m.etf_parking_mode !== 'off' && (
                <div className="quant-card px-4 py-2.5 border border-amber-500/35 bg-amber-950/15 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <Tag color="gold" className="m-0 font-semibold">
                      低换手 ETF 泊车已启用
                    </Tag>
                    <span className="text-slate-200 font-medium">{m.etf_parking_label || m.etf_parking_mode}</span>
                    {m.etf_parking_delta && (
                      <>
                        <span className="text-slate-400">
                          年化增厚{' '}
                          <b className={`num ${aShareColor(m.etf_parking_delta.delta_annualized_return)}`}>
                            {fmtPct(m.etf_parking_delta.delta_annualized_return)}
                          </b>
                        </span>
                        <span className="text-slate-400">
                          最大回撤收窄{' '}
                          <b className={`num ${m.etf_parking_delta.delta_max_drawdown >= 0 ? 'text-rose-400' : 'text-emerald-400'}`}>
                            {fmtPct(m.etf_parking_delta.delta_max_drawdown)}
                          </b>
                        </span>
                      </>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-3 text-slate-400">
                    <span>
                      均泊车仓位 <b className="num text-amber-300">{((m.etf_parking_avg_weight || 0) * 100).toFixed(1)}%</b>
                    </span>
                    <span>
                      调仓 <b className="num text-slate-200">{m.etf_parking_trade_days ?? 0}</b> 日
                    </span>
                    <span>
                      泊车费+滑 <b className="num text-slate-200">¥{fmtNum(m.etf_parking_cost)}</b>
                    </span>
                  </div>
                </div>
              )}

              <div className="quant-card p-4">
                <div className="flex flex-wrap justify-between items-center gap-2 mb-2 text-xs text-slate-400">
                  <span className="text-sm font-semibold text-slate-200">
                    样本外净值曲线 · <span className="text-sky-400">{activeRun.name}</span>
                  </span>
                  <span>
                    样本外 RankIC: <b className="num text-sky-400">{fmtNum(m.oos_rank_ic, 4)}</b> | 累计费+滑: <b className="num text-amber-400">¥{fmtNum(m.total_cost)}</b>
                    {m.total_cash_interest > 0 ? <> | 货币底薪: <b className="num text-emerald-400">+¥{fmtNum(m.total_cash_interest)}</b></> : null}
                    {m.elapsed_sec ? <> | 耗时: <b className="num text-slate-300">{m.elapsed_sec}s</b></> : null}
                  </span>
                </div>
                <EChartsBox option={equityOption} height={290} />
              </div>

              <div className="quant-card p-4">
                <div className="text-sm font-semibold text-slate-200 mb-2">水下回撤与相对中证1000超额曲线</div>
                <EChartsBox option={drawdownOption} height={210} />
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div className="quant-card p-4">
                  <div className="text-sm font-semibold text-slate-200 mb-2">Walk-Forward 参数敏感性热力图 (样本外夏普)</div>
                  {heatmapOption ? (
                    <EChartsBox option={heatmapOption} height={270} />
                  ) : (
                    <div className="text-slate-500 text-xs py-12 text-center">本次实验未勾选 3×3 参数热力图（可在左侧开启后重跑）</div>
                  )}
                </div>
                <div className="quant-card p-4">
                  <div className="text-sm font-semibold text-slate-200 mb-2">
                    {activeRun?.config?.model_mode === 'v5_hetero'
                      ? 'V5 异构集成特征重要性 (TreeSHAP & Linear SHAP Top 10)'
                      : 'LightGBM 特征重要性 (TreeSHAP & Gain Top 10)'}
                  </div>
                  <EChartsBox option={fiOption} height={270} />
                </div>
              </div>

              {/* Multi-Round Experiment Comparison Table */}
              <div className="quant-card p-4 overflow-hidden">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-sm font-semibold text-slate-200">多轮回测实验横向对比 ({doneRuns.length} 组已完成 · 点击任意行切换上方图表)</span>
                </div>
                <Table
                  rowKey="id"
                  size="small"
                  scroll={{ x: 'max-content' }}
                  pagination={{ pageSize: 6 }}
                  dataSource={runs}
                  onRow={(r) => ({
                    onClick: () => r.status === 'DONE' && selectRun(r.id),
                    className: r.id === activeRun?.id ? 'bg-sky-950/50 cursor-pointer' : r.status === 'DONE' ? 'cursor-pointer' : '',
                  })}
                  columns={[
                    {
                      title: '实验名称',
                      dataIndex: 'name',
                      render: (v: string, r: any) => (
                        <div className="flex items-center gap-1.5">
                          <span className="font-semibold text-slate-100">{v}</span>
                          {r.id === activeRun?.id && <Tag color="cyan" className="m-0">当前查看</Tag>}
                          {r.status === 'RUNNING' && <Tag color="processing" className="m-0">运行中</Tag>}
                          {r.status === 'FAILED' && <Tag color="error" className="m-0">失败</Tag>}
                        </div>
                      ),
                    },
                    {
                      title: '回测区间',
                      render: (_: any, r: any) => (
                        <span className="num text-[11px] text-slate-300">
                          {r.start_date || '-'} ~ {r.end_date || '-'}
                        </span>
                      ),
                    },
                    {
                      title: '模型 / 权重',
                      render: (_: any, r: any) => (
                        <span className="text-xs">
                          <Tag color={r.model_mode === 'v5_hetero' ? 'magenta' : 'purple'} className="m-0 mr-1">
                            {r.model_mode === 'v5_hetero' ? 'V5异构42f' : r.model_mode}
                          </Tag>
                          <Tag color="geekblue" className="m-0">
                            {r.weight_method === 'score_inv_vol'
                              ? 'Score×逆波'
                              : r.weight_method === 'risk_parity'
                                ? '风险平价'
                                : '等权'}
                          </Tag>
                        </span>
                      ),
                    },
                    {
                      title: '持有 / 参数摘要',
                      render: (_: any, r: any) => (
                        <span className="num text-[11px] text-slate-400">
                          {r.holding_mode === 'tranche' ? (
                            <Tag color="cyan" className="m-0 mr-1">
                              {r.n_tranches ?? 4}×{r.tranche_step_days ?? 5}日错峰
                              {r.max_vol_pct && r.max_vol_pct < 0.99 ? ` / 滤高波${Math.round((1 - r.max_vol_pct) * 100)}%` : ''}
                              {r.min_mcap_yi > 0 ? ` / ≥${r.min_mcap_yi}亿` : ''}
                            </Tag>
                          ) : r.holding_mode === 'dynamic' ? (
                            <Tag color="gold" className="m-0 mr-1">动态(锁{r.min_hold_days ?? 10}日/冷{r.stop_cooldown_days ?? 5}日)</Tag>
                          ) : (
                            <Tag color="default" className="m-0 mr-1">固定{r.rebalance_days}日</Tag>
                          )}
                          {r.target_holdings}股/滑点{r.slippage_bps}bp · 择时{r.enable_regime_timing ? '开' : '关'}
                          {r.etf_parking_mode && r.etf_parking_mode !== 'off' && (
                            <Tag color="gold" className="m-0 ml-1">
                              {r.etf_parking_mode === 'money_only'
                                ? '货基泊车'
                                : r.etf_parking_mode === 'domestic_bond_gold'
                                  ? '境内债金泊车'
                                  : '全球避险泊车'}
                            </Tag>
                          )}
                        </span>
                      ),
                    },
                    {
                      title: '均持',
                      dataIndex: 'avg_hold_days',
                      align: 'right' as const,
                      render: (v: number | null) => <span className="num text-xs text-slate-300">{v ? `${v}日` : '-'}</span>,
                    },
                    {
                      title: '年化收益',
                      dataIndex: 'annualized_return',
                      align: 'right' as const,
                      render: (v: number | null) => <span className={`num font-semibold ${aShareColor(v)}`}>{fmtPct(v)}</span>,
                    },
                    {
                      title: '中证1000超额',
                      dataIndex: 'excess_return_csi1000',
                      align: 'right' as const,
                      render: (v: number | null) => <span className={`num ${aShareColor(v)}`}>{fmtPct(v)}</span>,
                    },
                    {
                      title: '夏普',
                      dataIndex: 'sharpe_ratio',
                      align: 'right' as const,
                      sorter: (a: any, b: any) => (a.sharpe_ratio ?? -99) - (b.sharpe_ratio ?? -99),
                      render: (v: number | null) => <span className="num font-bold text-sky-400">{fmtNum(v)}</span>,
                    },
                    {
                      title: '最大回撤',
                      dataIndex: 'max_drawdown',
                      align: 'right' as const,
                      render: (v: number | null) => <span className="num text-emerald-400">{fmtPct(v)}</span>,
                    },
                    {
                      title: '换手',
                      dataIndex: 'annualized_turnover',
                      align: 'right' as const,
                      render: (v: number | null) => <span className="num text-amber-400">{v !== null && v !== undefined ? `${fmtNum(v, 1)}x` : '-'}</span>,
                    },
                    {
                      title: '耗时',
                      dataIndex: 'elapsed_sec',
                      align: 'right' as const,
                      render: (v: number | null) => <span className="num text-xs text-slate-400">{v ? `${v}s` : '-'}</span>,
                    },
                    {
                      title: '操作',
                      render: (_: any, r: any) => (
                        <Popconfirm
                          title="确认删除该实验记录？"
                          onConfirm={(e) => {
                            e?.stopPropagation();
                            handleDeleteRun(r.id);
                          }}
                          onCancel={(e) => e?.stopPropagation()}
                        >
                          <Button
                            type="text"
                            danger
                            size="small"
                            icon={<DeleteOutlined />}
                            onClick={(e) => e.stopPropagation()}
                          />
                        </Popconfirm>
                      ),
                    },
                  ]}
                />
              </div>

              <div className="quant-card p-4 overflow-hidden">
                <div className="text-sm font-semibold text-slate-200 mb-2">
                  回测成交流水 (最近 50 笔
                  {activeRun.total_trades_count ? ` / 共 ${activeRun.total_trades_count} 笔` : ''})
                </div>
                <Table
                  rowKey={(r) => `${r.trade_date}_${r.ts_code}_${r.side}_${r.qty}_${r.price}_${r.amount}`}
                  size="small"
                  scroll={{ x: 'max-content' }}
                  pagination={{ pageSize: 8 }}
                  dataSource={(activeRun.trades || []).slice(-50).reverse()}
                  columns={[
                    { title: '日期', dataIndex: 'trade_date', className: 'num' },
                    { title: '标的', render: (_: any, r: any) => <span className="num">{r.ts_code} {r.name}</span> },
                    { title: '方向', dataIndex: 'side', render: (v: string) => <Tag color={v === 'BUY' ? 'error' : 'success'}>{v}</Tag> },
                    { title: '股数', dataIndex: 'qty', align: 'right' as const, className: 'num' },
                    { title: '成交价', dataIndex: 'price', align: 'right' as const, render: (v: number) => <span className="num">¥{fmtNum(v)}</span> },
                    { title: '总成本(费+滑)', align: 'right' as const, render: (_: any, r: any) => <span className="num text-slate-400">¥{fmtNum((r.commission || 0) + (r.stamp_duty || 0) + (r.transfer_fee || 0) + (r.slippage || 0))}</span> },
                    { title: '已实现盈亏', dataIndex: 'realized_pnl', align: 'right' as const, render: (v: number | null) => v !== null ? <span className={`num ${aShareColor(v)}`}>{v >= 0 ? '+' : ''}{fmtNum(v)}</span> : '-' },
                    { title: '原因', dataIndex: 'reason' },
                  ]}
                />
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
