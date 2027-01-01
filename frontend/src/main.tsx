import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { ErrorBoundary } from "./ErrorBoundary";
import "./styles.css";

const stored = localStorage.getItem("enzyme-x-theme");
if (stored === "dark" || stored === "light") {
  document.documentElement.dataset.theme = stored;
} else if (window.matchMedia("(prefers-color-scheme: dark)").matches) {
  document.documentElement.dataset.theme = "dark";
}

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <ErrorBoundary pane="The dashboard">
      <App />
    </ErrorBoundary>
  </React.StrictMode>,
);
