import React, { useEffect, useRef } from 'react';
import * as echarts from 'echarts/core';
import { LineChart, BarChart, HeatmapChart } from 'echarts/charts';
import {
  TooltipComponent,
  LegendComponent,
  GridComponent,
  VisualMapComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';

echarts.use([
  LineChart,
  BarChart,
  HeatmapChart,
  TooltipComponent,
  LegendComponent,
  GridComponent,
  VisualMapComponent,
  CanvasRenderer,
]);

interface Props {
  option: echarts.EChartsCoreOption | Record<string, any>;
  height?: number | string;
  className?: string;
}

export const EChartsBox: React.FC<Props> = ({ option, height = 300, className = '' }) => {
  const ref = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: 'canvas' });
    chartRef.current = chart;

    let rafId: number | null = null;
    const ro = new ResizeObserver(() => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      rafId = window.requestAnimationFrame(() => {
        rafId = null;
        if (el && el.clientWidth > 0 && !chart.isDisposed()) {
          chart.resize();
        }
      });
    });
    ro.observe(el);

    return () => {
      if (rafId !== null) window.cancelAnimationFrame(rafId);
      ro.disconnect();
      if (!chart.isDisposed()) {
        chart.dispose();
      }
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    const chart = chartRef.current;
    if (chart && !chart.isDisposed()) {
      chart.setOption(
        {
          backgroundColor: 'transparent',
          textStyle: { color: '#94A3B8', fontFamily: 'JetBrains Mono, Inter, sans-serif' },
          ...option,
        },
        true
      );
    }
  }, [option]);

  return <div ref={ref} style={{ height, width: '100%' }} className={className} />;
};
