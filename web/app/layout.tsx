import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "RepoPilot",
  description: "仓库级代码维护 Agent 控制台",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN">
      <body>
        <header className="topbar">
          <span className="brand">RepoPilot</span>
          <nav>
            <Link href="/">任务</Link>
            <Link href="/eval">评测</Link>
          </nav>
          <span className="spacer" />
          <span className="meta">四路召回 · Python/Java/Go/C · 四角色协作 · 沙箱验证</span>
        </header>
        <main className="shell">{children}</main>
      </body>
    </html>
  );
}
