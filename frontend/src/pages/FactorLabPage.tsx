import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Alert, Button, Empty, Select, Spin, Table, Tag, message } from 'antd';
import { CalculatorOutlined } from '@ant-design/icons';
import { aShareColor, api, fmtPct } from '../services/api';
import { FactorSummaryItem } from '../types/quant';
import { EChartsBox } from '../components/charts/EChartsBox';
import { useAsyncTask } from '../hooks/useAsyncTask';
import { TaskProgressBanner } from '../components/common/TaskProgressBanner';

const DECAY_TAG: Record<string, { color: string; text: string }> = {
  STABLE: { color: 'cyan', text: '稳定有效' },
  DECAYING: { color: 'warning', text: '近20日衰减' },
  REVERSED: { color: 'error', text: 'IC反转预警' },
  NOT_COMPUTED: { color: 'processing', text: '待计算' },
  INSUFFICIENT: { color: 'default', text: '样本不足' },
};

const safeFixed = (v: number | null | undefined, digits: number): string =>
  typeof v === 'number' && Number.isFinite(v) ? v.toFixed(digits) : '-';

export const FactorLabPage: React.FC = () => {
  const [library, setLibrary] = useState<'v5_42' | 'v3_20'>('v5_42');
  const [horizon, setHorizon] = useState<number>(5);
  const [needsCompute, setNeedsCompute] = useState(false);
  const [factors, setFactors] = useState<FactorSummaryItem[]>([]);
  const [selected, setSelected] = useState<string>('amihud_20d');
  const selectedRef = useRef<string>('amihud_20d');
  selectedRef.current = selected;
  const [detail, setDetail] = useState<any>(null);
  const [corr, setCorr] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const loadSeqRef = useRef(0);

  const loadAll = async (h = horizon, lib = library) => {
    const seq = ++loadSeqRef.current;
    setLoading(true);
    try {
      const [sum, c] = await Promise.all([api.getFactorsSummary(h, lib), api.getFactorCorrelation(lib)]);
      if (seq !== loadSeqRef.current) return;
      const list: FactorSummaryItem[] = sum.factors || [];
      setFactors(list);
      setNeedsCompute(Boolean(sum.needs_compute));
      setCorr(c);
      if (list.length && !list.some((x) => x.factor_name === selectedRef.current)) {
        setSelected(list[0].factor_name);
      }
    } catch (e: any) {
      if (seq === loadSeqRef.current) {
        message.error(e?.response?.data?.detail || '因子数据加载失败');
      }
    } finally {
      if (seq === loadSeqRef.current) {
        setLoading(false);
      }
    }
  };

  const factorTask = useAsyncTask({
    kinds: ['factors_compute'],
    onDone: async () => {
      await loadAll(horizon, library);
      if (selectedRef.current) {
        try {
          const d = await api.getFactorDetail(selectedRef.current, horizon);
          setDetail(d);
        } catch {
          // ignore
        }
      }
      message.success(`已完成全库因子重算与全周期 (5/10/20/40日) 单因子检验`);
    },
    onError: (_task, errMsg) => {
      message.error(`因子重算失败: ${errMsg}`);
    },
  });

  useEffect(() => {
    loadAll(horizon, library);
  }, [horizon, library]);

  useEffect(() => {
    if (!selected) return;
    let cancelled = false;
    api
      .getFactorDetail(selected, horizon)
      .then((d) => {
        if (!cancelled) setDetail(d);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [selected, horizon]);

  const handleRecompute = async () => {
    try {
      await factorTask.startTask(() => api.recomputeFactorsAsync(horizon, true, true));
    } catch (e: any) {
      message.error(e?.response?.data?.detail || '启动因子重算失败');
    }
  };

  const quintileOption = useMemo(() => {
    const q = detail?.quintile_nav || [];
    const dates = q.map((r: any) => r.date);
    const colors = ['#10B981', '#34D399', '#94A3B8', '#FB7185', '#F43F5E', '#38BDF8'];
    const keys = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'LS'];
    return {
      tooltip: { trigger: 'axis' as const },
      legend: { top: 0, textStyle: { color: '#CBD5E1', fontSize: 11 }, data: keys },
      grid: { left: 46, right: 16, top: 32, bottom: 24 },
      xAxis: { type: 'category' as const, data: dates, axisLine: { lineStyle: { color: '#334155' } } },
      yAxis: { type: 'value' as const, scale: true, splitLine: { lineStyle: { color: '#1E293B' } } },
      series: keys.map((k, idx) => ({
        name: k,
        type: 'line' as const,
        showSymbol: false,
        lineStyle: { color: colors[idx], width: k === 'LS' || k === 'Q5' ? 2.2 : 1.4, type: k === 'LS' ? ('dashed' as const) : ('solid' as const) },
        data: q.map((r: any) => r[k]),
      })),
    };
  }, [detail]);

  const icOption = useMemo(() => {
    const s = detail?.ic_series || [];
    return {
      tooltip: { trigger: 'axis' as const },
      legend: { top: 0, textStyle: { color: '#CBD5E1', fontSize: 11 }, data: ['日RankIC', '累计RankIC', '20日滚动IC'] },
      grid: { left: 46, right: 46, top: 32, bottom: 24 },
      xAxis: { type: 'category' as const, data: s.map((x: any) => x.date), axisLine: { lineStyle: { color: '#334155' } } },
      yAxis: [
        { type: 'value' as const, splitLine: { lineStyle: { color: '#1E293B' } } },
        { type: 'value' as const, splitLine: { show: false } },
      ],
      series: [
        {
          name: '日RankIC',
          type: 'bar' as const,
          data: s.map((x: any) => ({
            value: x.rank_ic ?? 0,
            itemStyle: { color: (x.rank_ic ?? 0) >= 0 ? 'rgba(244,63,94,0.45)' : 'rgba(16,185,129,0.45)' },
          })),
        },
        {
          name: '20日滚动IC',
          type: 'line' as const,
          showSymbol: false,
          lineStyle: { color: '#F59E0B', width: 1.8 },
          data: s.map((x: any) => x.rolling_20d_ic),
        },
        {
          name: '累计RankIC',
          type: 'line' as const,
          yAxisIndex: 1,
          showSymbol: false,
          lineStyle: { color: '#38BDF8', width: 2.2 },
          data: s.map((x: any) => x.cum_rank_ic),
        },
      ],
    };
  }, [detail]);

  const heatmapOption = useMemo(() => {
    const labels: string[] = corr?.labels || [];
    const mat: number[][] = corr?.matrix || [];
    const pts: Array<[number, number, number]> = [];
    for (let i = 0; i < mat.length; i++) {
      for (let j = 0; j < mat[i].length; j++) {
        pts.push([j, i, Number((mat[i][j] ?? 0).toFixed(2))]);
      }
    }
    return {
      tooltip: {
        position: 'top' as const,
        formatter: (p: any) => `${labels[p.value[1]]} × ${labels[p.value[0]]}: <b>${p.value[2]}</b>`,
      },
      grid: { left: 120, right: 50, top: 16, bottom: 95 },
      xAxis: {
        type: 'category' as const,
        data: labels,
        axisLabel: { rotate: 45, fontSize: 10, color: '#94A3B8' },
      },
      yAxis: {
        type: 'category' as const,
        data: labels,
        axisLabel: { fontSize: 10, color: '#94A3B8' },
      },
      visualMap: {
        min: -1,
        max: 1,
        calculable: false,
        orient: 'vertical' as const,
        right: 4,
        top: 'center',
        inRange: { color: ['#10B981', '#0F172A', '#F43F5E'] },
        textStyle: { color: '#94A3B8', fontSize: 10 },
      },
      series: [
        {
          type: 'heatmap' as const,
          data: pts,
          label: { show: false },
        },
      ],
    };
  }, [corr]);

  const degradedList = factors.filter((f) => f.data_status !== 'OK');

  const columns = [
    {
      title: '因子名称',
      dataIndex: 'label',
      render: (_: any, r: FactorSummaryItem) => (
        <div>
          <div className="font-semibold text-slate-100">{r.label}</div>
          <div className="num text-[11px] text-slate-400">{r.factor_name}</div>
        </div>
      ),
    },
    {
      title: '维度',
      dataIndex: 'dimension',
      render: (v: string) => <Tag color="geekblue">{v}</Tag>,
    },
    {
      title: 'RankIC均值',
      dataIndex: 'rank_ic_mean',
      align: 'right' as const,
      sorter: (a: FactorSummaryItem, b: FactorSummaryItem) => (a.rank_ic_mean ?? 0) - (b.rank_ic_mean ?? 0),
      render: (v: number | null) => <span className={`num font-semibold ${aShareColor(v)}`}>{safeFixed(v, 4)}</span>,
    },
    {
      title: 'RankICIR',
      dataIndex: 'rank_icir',
      align: 'right' as const,
      sorter: (a: FactorSummaryItem, b: FactorSummaryItem) => Math.abs(a.rank_icir ?? 0) - Math.abs(b.rank_icir ?? 0),
      render: (v: number | null) => <span className={`num font-bold ${aShareColor(v)}`}>{safeFixed(v, 3)}</span>,
    },
    {
      title: 'IC胜率',
      dataIndex: 'ic_win_rate',
      align: 'right' as const,
      render: (v: number | null) => (
        <span className="num">{typeof v === 'number' && Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : '-'}</span>
      ),
    },
    {
      title: '多空年化',
      dataIndex: 'ls_annual_return',
      align: 'right' as const,
      render: (v: number | null) => <span className={`num ${aShareColor(v)}`}>{fmtPct(v)}</span>,
    },
    {
      title: '近20日IC',
      dataIndex: 'recent_rank_ic_20d',
      align: 'right' as const,
      render: (v: number | null) => <span className={`num ${aShareColor(v)}`}>{safeFixed(v, 4)}</span>,
    },
    {
      title: '衰退监控',
      dataIndex: 'decay_status',
      render: (v: string, r: FactorSummaryItem) => {
        const t = DECAY_TAG[v] || DECAY_TAG.INSUFFICIENT;
        return (
          <div className="flex items-center gap-1">
            <Tag color={t.color} className="m-0">{t.text}</Tag>
            {r.data_status !== 'OK' && <Tag color="orange" className="m-0">降级</Tag>}
          </div>
        );
      },
    },
  ];

  if (loading) {
    return (
      <div className="h-96 flex items-center justify-center">
        <Spin size="large" />
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-bold text-slate-100 m-0">
            因子实验室 · {library === 'v5_42' ? 'V5-P10+ 42 因子生产库' : 'V3 四维 20 基础因子'}单因子检验
          </h1>
          <div className="text-xs text-slate-400 mt-0.5">
            中位数填充 → MAD去极值 → 申万行业+对数市值OLS中性化 (+ V5 5维风格坐标) · 点击任意因子行查看 5 分层净值与 IC 时序
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Select
            size="small"
            value={library}
            onChange={(v) => setLibrary(v)}
            style={{ width: 185 }}
            options={[
              { value: 'v5_42', label: 'V5-P10+ 42因子库 (生产)' },
              { value: 'v3_20', label: 'V3 20基础因子 (对照)' },
            ]}
          />
          <Select
            size="small"
            value={horizon}
            onChange={(v) => setHorizon(v)}
            style={{ width: 120 }}
            options={[
              { value: 5, label: '未来 5 日 IC' },
              { value: 10, label: '未来 10 日 IC' },
              { value: 20, label: '未来 20 日 IC' },
              { value: 40, label: '未来 40 日 IC' },
            ]}
          />
          <Button type="primary" icon={<CalculatorOutlined />} loading={factorTask.isRunning} onClick={handleRecompute}>
            重算全周期因子
          </Button>
        </div>
      </div>

      <TaskProgressBanner task={factorTask.activeTask} />

      {needsCompute && (
        <Alert
          type="info"
          showIcon
          message={`当前因子库（${library === 'v5_42' ? 'V5 42因子' : 'V3 20因子'}）在未来 ${horizon} 日周期下尚有部分因子待预计算（标记为「待计算」，非底层数据缺失）`}
          description="已跳过阻塞计算以秒开页面；点击右上角「重算全周期因子」即可在后台一次补齐全部 42 因子在 5/10/20/40 日周期的 IC/ICIR、5 分层净值与截面相关性矩阵。"
        />
      )}

      {degradedList.length > 0 && (
        <Alert
          type="warning"
          showIcon
          message={
            degradedList.some((d) => d.data_status === 'DEGRADED_MISSING')
              ? `数据源优雅降级提示：${degradedList.map((d) => d.label).join('、')} 当前接口缺失，已打标 DEGRADED_MISSING 并以中性值安全处理（严禁使用随机数替代）`
              : `数据源部分覆盖提示：${degradedList.map((d) => d.label).join('、')} 近 60 日覆盖尚不完整（PARTIAL_DEGRADED），已有真实日期正常参与截面计算，历史缺失日期以中性值安全处理`
          }
        />
      )}

      {/* Table + Selected Factor Charts */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className="quant-card p-4 xl:col-span-7 overflow-hidden">
          <div className="text-sm font-semibold text-slate-200 mb-3">
            单因子 RankIC / ICIR 排行榜 ({factors.length} 因子 · 未来{horizon}日)
          </div>
          <Table
            rowKey="factor_name"
            size="small"
            pagination={{ pageSize: 20, showSizeChanger: false }}
            scroll={{ x: 'max-content' }}
            dataSource={factors}
            columns={columns}
            onRow={(record) => ({
              onClick: () => setSelected(record.factor_name),
              className: record.factor_name === selected ? 'bg-sky-950/50 cursor-pointer' : 'cursor-pointer',
            })}
          />
        </div>

        <div className="xl:col-span-5 space-y-4">
          <div className="quant-card p-4">
            <div className="flex items-center justify-between mb-2">
              <span className="text-sm font-semibold text-slate-200">
                5 分层净值曲线 (Q1~Q5 & 多空 LS) · <span className="text-sky-400">{detail?.meta?.label || selected}</span>
              </span>
            </div>
            {detail?.quintile_nav?.length ? (
              <EChartsBox option={quintileOption} height={240} />
            ) : (
              <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="该因子当前周期暂无分层净值，请点击重算" />
            )}
          </div>

          <div className="quant-card p-4">
            <div className="flex items-center justify-between mb-2">
              <span className="text-sm font-semibold text-slate-200">
                日度 RankIC、20日滚动与累计 IC · <span className="text-sky-400">{detail?.meta?.label || selected}</span>
              </span>
            </div>
            {detail?.ic_series?.length ? (
              <EChartsBox option={icOption} height={220} />
            ) : (
              <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="该因子当前周期暂无 IC 时序，请点击重算" />
            )}
          </div>
        </div>
      </div>

      {/* Correlation Heatmap */}
      <div className="quant-card p-4">
        <div className="text-sm font-semibold text-slate-200 mb-2">
          {factors.length}×{factors.length} 因子横截面 Spearman 相关性热力图
        </div>
        {corr?.matrix?.length ? (
          <EChartsBox option={heatmapOption} height={library === 'v5_42' ? 540 : 420} />
        ) : (
          <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无因子截面相关性矩阵，请点击重算因子" />
        )}
      </div>
    </div>
  );
};
