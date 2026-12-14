// Builds chat messages: system text from a langfuse_eval/prompts file, user turn from vars.question.
// Fills the {{model_catalog}} slot the same way the agent does.
const fs = require("fs");
const path = require("path");

const PROMPTS = path.resolve(__dirname, "..", "langfuse_eval", "prompts");

function build(file) {
  return ({ vars }) => {
    const system = fs
      .readFileSync(path.join(PROMPTS, file), "utf8")
      .replace("{{model_catalog}}", vars.model_catalog || "");
    return [
      { role: "system", content: system },
      { role: "user", content: vars.question },
    ];
  };
}

module.exports = {
  tone: build("system-prompt-tone.md"),
  simple: build("system-prompt-simple.md"),
  short: build("system-prompt-short.md"),
};
