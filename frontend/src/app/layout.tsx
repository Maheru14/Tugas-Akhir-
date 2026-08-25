import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Sentimen Analisis — Naive Bayes, SVM & Soft Voting",
  description: "Aplikasi Analisis Sentimen menggunakan algoritma Naive Bayes, SVM, dan Soft Voting Ensemble.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="id">
      <body>{children}</body>
    </html>
  );
}
