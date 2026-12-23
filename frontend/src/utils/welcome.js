// Empty-chat prompts, matched to the models that are there.

const BASIC = { text: "What models are available?", prompt: "What models are available?" };

// Questions for the sample models (backend/src/models/samples.py).
const SAMPLE_PROMPTS = {
  "palmer-penguins": {
    text: "Which species is this penguin, and why?",
    prompt:
      "Use the palmer-penguins model: which species is a female penguin from Biscoe island " +
      "with bill length 45.2 mm, bill depth 13.8 mm, flipper length 215 mm and body mass " +
      "4750 g? Explain why.",
  },
  banking77: {
    text: "Why does the bank model read a message this way?",
    prompt:
      'Use the banking77 model: what is the intent of "My card has not arrived yet, what ' +
      'can I do?" Explain which words matter.',
  },
};

export function welcomeSuggestions(models) {
  if (models.length === 0) return [BASIC];
  const samples = models.map((model) => SAMPLE_PROMPTS[model.name]).filter(Boolean);
  if (samples.length > 0) return [BASIC, ...samples];
  const { name } = models[0];
  return [
    BASIC,
    { text: "Show a model's performance", prompt: `Show the performance metrics of ${name}.` },
    { text: "What data was a model trained on?", prompt: `What data was ${name} trained on?` },
  ];
}
