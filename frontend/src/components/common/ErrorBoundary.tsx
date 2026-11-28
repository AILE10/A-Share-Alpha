import React from 'react';
import { Button, Result } from 'antd';

interface State {
  hasError: boolean;
  errorMsg: string;
}

export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, errorMsg: '' };
  }

  static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      errorMsg: error?.message || '页面渲染发生未知异常',
    };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    // Log once for diagnostics without crashing the entire shell
    console.error('[ErrorBoundary]', error, info.componentStack);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="quant-card p-6 my-6">
          <Result
            status="error"
            title="页面渲染异常"
            subTitle={this.state.errorMsg}
            extra={[
              <Button
                key="retry"
                type="primary"
                onClick={() => this.setState({ hasError: false, errorMsg: '' })}
              >
                重试当前视图
              </Button>,
              <Button key="home" onClick={() => window.location.assign('/')}>
                返回策略总览
              </Button>,
            ]}
          />
        </div>
      );
    }
    return this.props.children;
  }
}
