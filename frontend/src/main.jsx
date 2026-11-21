import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App.jsx";
import SetupGate from "./components/Setup/SetupGate";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <SetupGate>
      <App />
    </SetupGate>
  </React.StrictMode>
);
