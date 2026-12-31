import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "policy-rag-eval | Enterprise Regulatory Compliance Console",
  description:
    "Grounded South African regulatory compliance RAG console (POPIA Act 4 of 2013, BCEA Act 75 of 1997, Internal Security Policy) with SQL-enforced RBAC, pre-egress PII redaction, and live Ragas evaluation benchmarks.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html
      lang="en"
      className={`${inter.variable} ${jetbrainsMono.variable} h-full antialiased`}
    >
      <body className="min-h-full bg-[#f6f7f9] font-sans text-slate-900 selection:bg-[#0f3d5e]/15 selection:text-[#0f3d5e]">
        {children}
      </body>
    </html>
  );
}
