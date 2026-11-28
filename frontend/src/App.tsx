import React, { Suspense, lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { ConfigProvider, Spin, theme } from 'antd';
import zhCN from 'antd/locale/zh_CN';
import { AppShell } from './components/layout/AppShell';
import { ErrorBoundary } from './components/common/ErrorBoundary';

const DashboardPage = lazy(() =>
  import('./pages/DashboardPage').then((m) => ({ default: m.DashboardPage }))
);
const FactorLabPage = lazy(() =>
  import('./pages/FactorLabPage').then((m) => ({ default: m.FactorLabPage }))
);
const BacktestCenterPage = lazy(() =>
  import('./pages/BacktestCenterPage').then((m) => ({ default: m.BacktestCenterPage }))
);
const SignalInspectorPage = lazy(() =>
  import('./pages/SignalInspectorPage').then((m) => ({ default: m.SignalInspectorPage }))
);
const PaperReviewPage = lazy(() =>
  import('./pages/PaperReviewPage').then((m) => ({ default: m.PaperReviewPage }))
);
const BrokerRiskPage = lazy(() =>
  import('./pages/BrokerRiskPage').then((m) => ({ default: m.BrokerRiskPage }))
);

const PageFallback = (
  <div className="h-96 flex flex-col items-center justify-center gap-3">
    <Spin size="large" />
    <div className="text-xs text-slate-400">正在加载页面模块...</div>
  </div>
);

const RoutedContent: React.FC = () => {
  const location = useLocation();
  return (
    <ErrorBoundary key={location.pathname}>
      <Suspense fallback={PageFallback}>
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/factors" element={<FactorLabPage />} />
          <Route path="/backtest" element={<BacktestCenterPage />} />
          <Route path="/signals" element={<SignalInspectorPage />} />
          <Route path="/paper" element={<PaperReviewPage />} />
          <Route path="/broker-risk" element={<BrokerRiskPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </Suspense>
    </ErrorBoundary>
  );
};

export const App: React.FC = () => {
  return (
    <ConfigProvider
      locale={zhCN}
      theme={{
        algorithm: theme.darkAlgorithm,
        token: {
          colorPrimary: '#38BDF8',
          colorBgBase: '#0B0F19',
          colorBgContainer: '#121826',
          colorBorder: '#1E293B',
          borderRadius: 8,
        },
      }}
    >
      <BrowserRouter>
        <AppShell>
          <RoutedContent />
        </AppShell>
      </BrowserRouter>
    </ConfigProvider>
  );
};

export default App;
